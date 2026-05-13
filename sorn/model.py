"""
sorn.model — Core SORN dynamics and plasticity.
=================================================

Implements the exact equations from Lazar, Pipa & Triesch (2009).
The public API exposes three granularity levels:

    model.update(u)          # Eqs. 1–2: one time-step of dynamics
    model.plasticity_step()  # Eqs. 5–7 (+SP): one round of learning
    model.forward(u, ...)    # update + plasticity + pseudo-state

All matrices are dense NumPy arrays; the structural mask ``mask_EE``
keeps the sparsity pattern without branching inside the inner loop.
"""

from __future__ import annotations

import copy
import pickle
import numpy as np
from numpy.typing import NDArray
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from .config import SornParams, STDParams


class SORN:
    """Self-Organizing Recurrent Neural Network (2009 vanilla model).

    Parameters
    ----------
    params : SornParams
        All hyper-parameters in a single dataclass.
    """

    # ──────────────────────────────────────────────────────────
    #  Construction
    # ──────────────────────────────────────────────────────────

    def __init__(
        self,
        params: SornParams,
        channel_map: Optional[NDArray[np.int64]] = None,
    ) -> None:
        """Construct a SORN.

        Parameters
        ----------
        params : SornParams
            Hyper-parameters.
        channel_map : ndarray of int, shape (N_E,), optional
            Tonotopic assignment of excitatory neurons to channels (values
            in ``[0, n_channels)``; ``-1`` marks "hidden" / off-map units).
            Used by the dual-pool inhibitory architecture to wire the
            structured ``W_IE_local`` (Excitatory channel k → Inhibitory
            group k).  If omitted while ``enable_dual_pool`` is True a
            contiguous block assignment is generated automatically.
        """
        self.p = params
        self._rng = np.random.RandomState(params.seed)

        # Resolved sizes (from the dataclass post-init)
        self.N_E: int = params.n_excitatory
        self.N_I: int = params.n_inhibitory
        self.N_U: int = params.n_input
        self.H_IP: float = params.target_rate

        # ── Dual-pool inhibitory split ─────────────────────────────
        # When the architecture is off, N_I_global = N_I and
        # N_I_local = 0, so the legacy code paths reduce to the
        # original behaviour without any branching cost.
        if params.enable_dual_pool:
            n_glob = (params.n_inhibitory_global
                      if params.n_inhibitory_global is not None
                      else self.N_I // 2)
            n_glob = max(1, min(n_glob, self.N_I - 1))
        else:
            n_glob = self.N_I
        self.N_I_global: int = n_glob
        self.N_I_local:  int = self.N_I - n_glob

        # Resolve channel map
        self.channel_map: NDArray[np.int64] = self._resolve_channel_map(channel_map)

        # Weight matrices (legacy single-pool view)
        self.W_EE:    NDArray[np.float64] = np.empty(0)
        self.mask_EE: NDArray[np.float64] = np.empty(0)
        self.W_EI:    NDArray[np.float64] = np.empty(0)
        self.W_IE:    NDArray[np.float64] = np.empty(0)

        # Dual-pool weight matrices (only populated when enabled)
        self.W_EI_global: NDArray[np.float64] = np.empty(0)  # (N_E, N_I_global)
        self.W_IE_global: NDArray[np.float64] = np.empty(0)  # (N_I_global, N_E)
        self.W_EI_local:  NDArray[np.float64] = np.empty(0)  # (N_E, N_I_local)
        self.W_IE_local:  NDArray[np.float64] = np.empty(0)  # (N_I_local, N_E)
        self.inh_local_group: NDArray[np.int64] = np.empty(0, dtype=np.int64)

        # Thresholds
        self.T_E: NDArray[np.float64] = np.empty(0)
        self.T_I: NDArray[np.float64] = np.empty(0)

        # State vectors
        self.x: NDArray[np.float64] = np.empty(0)      # excitatory
        self.y: NDArray[np.float64] = np.empty(0)      # inhibitory (legacy concat)
        self.y_global: NDArray[np.float64] = np.empty(0)
        self.y_local:  NDArray[np.float64] = np.empty(0)
        self.x_prev: NDArray[np.float64] = np.empty(0)  # for binary STDP

        # LIF state (allocated regardless of mode; only evolved when LIF)
        self.V_E: NDArray[np.float64] = np.empty(0)    # excitatory membrane
        self.V_I: NDArray[np.float64] = np.empty(0)    # inhibitory membrane
        self.x_trace: NDArray[np.float64] = np.empty(0)  # legacy pair-STDP trace

        # Long-decay eligibility traces (dual-pool mode)
        self.x_trace_E: NDArray[np.float64] = np.empty(0)  # (N_E,)
        self.y_trace_I: NDArray[np.float64] = np.empty(0)  # (N_I_local,)

        # Slow inhibitory current onto E (GABA_B-like persistence)
        self.I_slow_E: NDArray[np.float64] = np.empty(0)

        # Pre-computed exponential decay factors (LIF inner loop)
        self.decay_E:     float = float(np.exp(-self.p.dt / self.p.tau_m_E))
        self.decay_I:     float = float(np.exp(-self.p.dt / self.p.tau_m_I))
        self.decay_trace: float = float(np.exp(-self.p.dt / self.p.tau_trace))
        # Dual-pool decays
        self.decay_trace_E: float = float(np.exp(-self.p.dt / self.p.tau_trace_E))
        self.decay_trace_I: float = float(np.exp(-self.p.dt / self.p.tau_trace_I))
        self.decay_I_slow:  float = float(np.exp(-self.p.dt / self.p.tau_m_I_slow))

        # Simulation clock
        self.t: int = 0

        # Build everything
        self._init_weights()
        self._init_thresholds()
        self._init_state()

        # --- Multi-timescale STD (HMS-SORN inspired) ---
        # Allocated only when enabled; otherwise no extra memory footprint.
        self._std_D: Optional[NDArray[np.float64]] = None
        self._std_x_avail: NDArray[np.float64] = np.ones(self.N_E, dtype=np.float64)
        if self.p.enable_std:
            self._init_std()

    # ──────────────────────────────────────────────────────────
    #  Initialisation (Paper §"Network definition")
    # ──────────────────────────────────────────────────────────

    def _resolve_channel_map(
        self,
        channel_map: Optional[NDArray[np.int64]],
    ) -> NDArray[np.int64]:
        """Return a length-N_E int array of channel indices, or -1 for hidden.

        If the caller did not supply one and the dual-pool architecture
        is enabled, fall back to a contiguous block assignment that
        covers as much of the population as the channel count allows.
        """
        if channel_map is not None:
            cm = np.asarray(channel_map, dtype=np.int64)
            if cm.shape != (self.N_E,):
                raise ValueError(
                    f"channel_map shape {cm.shape} != (N_E={self.N_E},)")
            return cm

        cm = np.full(self.N_E, -1, dtype=np.int64)
        if not self.p.enable_dual_pool:
            return cm

        n_ch = max(1, self.p.n_channels)
        per = self.N_E // n_ch
        for k in range(n_ch):
            cm[k * per:(k + 1) * per] = k
        # Any remainder stays as -1 (hidden / unmapped)
        return cm

    def _init_weights(self) -> None:
        """Initialise W^{EE} and the inhibitory weight matrices.

        Paper (single-pool): "The weight strengths are drawn from [0, 1]
        and subsequently normalised such that the incoming connections
        to a neuron sum up to a constant value."

        Dual-pool extension (Schulz 2021 / Vogels 2011):
            • Global pool — dense W_EI_global / W_IE_global, both
              row-normalised and held STATIC throughout learning.
            • Local pool  — W_IE_local is topographic: inhibitory group
              g receives input only from excitatory neurons in channel
              g (strong, focal driver).  W_EI_local is small at init
              and is the only matrix updated by iSTDP.
        """
        N_E, N_I, rng = self.N_E, self.N_I, self._rng

        # --- W^{EE}: sparse Erdős–Rényi, no self-connections ---
        p_ee = self.p.lambda_W / N_E
        mask = (rng.rand(N_E, N_E) < p_ee).astype(np.float64)
        np.fill_diagonal(mask, 0.0)

        W = rng.rand(N_E, N_E) * mask
        row_sums = np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        target = getattr(self.p, 'sn_target', 1.0)
        self.W_EE = W * target / row_sums
        self.mask_EE = (self.W_EE > 0).astype(np.float64)

        if self.p.enable_dual_pool:
            self._init_weights_dual_pool()
        else:
            # --- W^{EI}: inhibitory → excitatory, all-to-all (N_E × N_I) ---
            W = rng.rand(N_E, N_I)
            self.W_EI = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

            # --- W^{IE}: excitatory → inhibitory, all-to-all (N_I × N_E) ---
            W = rng.rand(N_I, N_E)
            self.W_IE = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

    def _init_weights_dual_pool(self) -> None:
        """Build the four (W_EI_global, W_IE_global, W_EI_local, W_IE_local)
        matrices required by the dual-pool inhibitory architecture.

        Layout convention: the legacy ``self.W_EI`` and ``self.W_IE``
        views are kept as horizontal/vertical concatenations of
        ``[global | local]`` so that diagnostic code that inspects the
        single-pool weights (e.g. ``sorn.W_EI *= gain``) keeps working
        — though only ``W_EI_local`` is plastic in this mode.
        """
        N_E, rng = self.N_E, self._rng
        N_g, N_l = self.N_I_global, self.N_I_local
        n_ch = max(1, self.p.n_channels)

        # ── Global pool (DENSE, STATIC) ───────────────────────────
        W = rng.rand(N_E, N_g)
        self.W_EI_global = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        W = rng.rand(N_g, N_E)
        self.W_IE_global = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

        # ── Local pool ────────────────────────────────────────────
        # Group assignment: round-robin so all channels are represented
        # even when N_l is not a multiple of n_channels.
        if N_l > 0:
            self.inh_local_group = (np.arange(N_l) % n_ch).astype(np.int64)

            # W_IE_local: inhibitory group g is driven ONLY by excitatory
            # neurons assigned to channel g.  Strength is uniform across
            # contributing presynaptic neurons (row-sum = w_ie_local_strength).
            W_IE_loc = np.zeros((N_l, N_E), dtype=np.float64)
            for ki in range(N_l):
                g = int(self.inh_local_group[ki])
                src = np.flatnonzero(self.channel_map == g)
                if src.size == 0:
                    continue
                W_IE_loc[ki, src] = rng.rand(src.size)
            row_sums = np.maximum(W_IE_loc.sum(axis=1, keepdims=True), 1e-12)
            self.W_IE_local = W_IE_loc * self.p.w_ie_local_strength / row_sums

            # W_EI_local: small positive init, will be shaped by iSTDP.
            self.W_EI_local = (rng.rand(N_E, N_l)
                               * self.p.w_ei_local_init).astype(np.float64)
            np.clip(self.W_EI_local, 0.0, self.p.w_ei_max,
                    out=self.W_EI_local)
        else:
            self.inh_local_group = np.empty(0, dtype=np.int64)
            self.W_IE_local = np.zeros((0, N_E))
            self.W_EI_local = np.zeros((N_E, 0))

        # Legacy concatenated views (read-only — do not mutate in place
        # in dual-pool mode; use the *_global / *_local matrices instead).
        self.W_EI = np.concatenate([self.W_EI_global, self.W_EI_local], axis=1)
        self.W_IE = np.concatenate([self.W_IE_global, self.W_IE_local], axis=0)

    def _init_thresholds(self) -> None:
        """Paper: T drawn from U[0, T_max]."""
        self.T_E = self._rng.rand(self.N_E) * self.p.T_E_max
        self.T_I = self._rng.rand(self.N_I) * self.p.T_I_max

    def _init_state(self) -> None:
        self.x = np.zeros(self.N_E, dtype=np.float64)
        self.y = np.zeros(self.N_I, dtype=np.float64)
        self.y_global = np.zeros(self.N_I_global, dtype=np.float64)
        self.y_local  = np.zeros(self.N_I_local,  dtype=np.float64)
        self.x_prev = np.zeros(self.N_E, dtype=np.float64)
        # Continuous membrane potentials (used only in LIF mode, but
        # always allocated so state_dict / compute_potential are safe).
        self.V_E = np.full(self.N_E, self.p.v_rest, dtype=np.float64)
        self.V_I = np.full(self.N_I, self.p.v_rest, dtype=np.float64)
        # Spike trace for pair-based STDP in LIF mode
        self.x_trace = np.zeros(self.N_E, dtype=np.float64)
        # Long-decay eligibility traces & slow inhibitory current
        # (only meaningfully evolved when enable_dual_pool is True).
        self.x_trace_E = np.zeros(self.N_E, dtype=np.float64)
        self.y_trace_I = np.zeros(self.N_I_local, dtype=np.float64)
        self.I_slow_E  = np.zeros(self.N_E, dtype=np.float64)

    def _init_std(self) -> None:
        """Initialise multi-timescale short-term depression state.

        Creates the depression state matrix D of shape (K, N_E) — one row
        per temporal scale — and pre-computes the per-step exponential
        decay factors to avoid repeated exp() calls in the inner loop.

        The three time-scales capture:
          • Fast   (τ ≈ 50 ms):   transient depletion, recovers quickly
          • Medium (τ ≈ 500 ms):  intermediate adaptation
          • Slow   (τ ≈ 5000 ms): sustained, history-dependent fatigue
        """
        std_p: STDParams = self.p.std_params or STDParams()
        n_scales = len(std_p.tau)

        # Depression state: D[k, i] tracks depletion at scale k for neuron i
        self._std_D = np.zeros((n_scales, self.N_E), dtype=np.float64)

        # Pre-compute decay factors: exp(-dt / τ_k) for each scale
        self._std_decay = np.exp(
            -std_p.dt / np.array(std_p.tau, dtype=np.float64)
        )  # shape (K,)

        # Mixing weights and utilisation fraction
        self._std_weights = np.array(std_p.weights, dtype=np.float64)  # shape (K,)
        self._std_U = std_p.U

        # Effective resource availability (initialised to 1 = fully available)
        self._std_x_avail = np.ones(self.N_E, dtype=np.float64)

    # ──────────────────────────────────────────────────────────
    #  Dynamics — Eqs. (1)–(4)
    # ──────────────────────────────────────────────────────────

    def update(self, u: NDArray[np.float64],
               ffi_boost: float = 0.0) -> Tuple[NDArray, NDArray]:
        """Advance one discrete time-step (Eqs. 1–2) with feedforward inhibition.

        Parameters
        ----------
        u : ndarray, shape (N_E,)
            External input drive vector (binary/sparse).
        ffi_boost : float
            Feedforward inhibition: global threshold boost proportional to
            input magnitude.  Models thalamocortical FFI where strong inputs
            simultaneously drive inhibitory interneurons, creating a narrow
            window of opportunity for precisely timed spikes.

            T_E_eff = T_E + ffi_boost

            Pouille & Scanziani (2001) Science; Wehr & Zador (2003) Nature.

        Returns
        -------
        x, y : ndarray
            Updated excitatory and inhibitory activity vectors.

        Notes
        -----
        Eq (1): x_i(t+1) = Θ(Σ_j W^{EE}_{ij} x_j − Σ_k W^{EI}_{ik} y_k
                            + u_i − T^E_i − ffi_boost)
        Eq (2): y_k(t+1) = Θ(Σ_j W^{IE}_{kj} x_j − T^I_k)

        **y(t+1) depends on x(t), not x(t+1)** — the inhibitory update
        uses the *pre-update* excitatory state, consistent with the paper.
        """
        self.x_prev = self.x.copy()

        # --- Multi-timescale STD: modulate presynaptic E→E efficacy ---
        if self.p.enable_std:
            self._update_std()
            exc_recurrent = self.W_EE @ (self.x * self._std_x_avail)
        else:
            exc_recurrent = self.W_EE @ self.x

        # ── Inhibitory drive onto E ───────────────────────────────
        # Dual-pool: fast global blanket + slow local (GABA_B-like)
        # current that decays with tau_m_I_slow so suppression
        # persists across silent gaps between non-overlapping tones.
        if self.p.enable_dual_pool:
            inh_fast = self.W_EI_global @ self.y_global
            self.I_slow_E *= self.decay_I_slow
            if self.N_I_local > 0:
                self.I_slow_E += self.W_EI_local @ self.y_local
            inh_drive = inh_fast + self.I_slow_E
        else:
            inh_drive = self.W_EI @ self.y

        # Common synaptic drive onto the excitatory population.  In
        # binary mode this is a pre-threshold potential; in LIF mode it
        # is the per-step current injected into the membrane.
        drive_E = exc_recurrent - inh_drive + u - ffi_boost

        # Biological stochasticity: independent Gaussian noise on each
        # neuron's membrane every time-step.  Breaks deterministic
        # "barcode" responses while preserving structural similarity.
        if self.p.noise_std > 0:
            drive_E = drive_E + self._rng.randn(self.N_E) * self.p.noise_std

        if self.p.neuron_type == "lif":
            # ── Leaky integrate-and-fire dynamics ─────────────────
            # V_E(t) = V_E(t-1) * decay_E + drive_E
            # spike  = (V_E > T_E);  hard reset to v_reset on spike
            self.V_E *= self.decay_E
            self.V_E += drive_E
            x_new = (self.V_E > self.T_E).astype(np.float64)
            # Hard reset (fully vectorised boolean mask assignment)
            spiked_E = x_new > 0
            if spiked_E.any():
                self.V_E[spiked_E] = self.p.v_reset

            # Inhibitory LIF (uses pre-update x, per Eq. 2)
            drive_I = self.W_IE @ self.x + ffi_boost * 0.5
            self.V_I *= self.decay_I
            self.V_I += drive_I
            y_new = (self.V_I > self.T_I).astype(np.float64)
            spiked_I = y_new > 0
            if spiked_I.any():
                self.V_I[spiked_I] = self.p.v_reset
        else:
            # ── Binary McCulloch-Pitts (2009 paper) ───────────────
            potential_E = drive_E - self.T_E
            x_new = (potential_E > 0).astype(np.float64)

            # Inhibitory potential (uses x(t), NOT x(t+1))
            potential_I = self.W_IE @ self.x - self.T_I + ffi_boost * 0.5
            y_new = (potential_I > 0).astype(np.float64)

        self.x = x_new
        self.y = y_new

        # ── Split inhibitory output into the two pools (dual-pool) ──
        if self.p.enable_dual_pool:
            self.y_global = self.y[:self.N_I_global]
            self.y_local  = self.y[self.N_I_global:]

            # Long-decay eligibility traces.  Decay first, then add the
            # spikes that just fired — same convention as the legacy
            # x_trace path.  These traces drive both STDP and iSTDP and
            # are what lets learning bridge the inter-tone silent gap.
            self.x_trace_E *= self.decay_trace_E
            self.x_trace_E += self.x
            if self.N_I_local > 0:
                self.y_trace_I *= self.decay_trace_I
                self.y_trace_I += self.y_local

        self.t += 1
        return self.x, self.y

    def pseudo_state(self) -> NDArray[np.float64]:
        """Compute the pseudo-state x′(t) (Eqs. 3–4).

        x′_i = Θ(R_i) where R_i = Σ W^{EE} x − Σ W^{EI} y − T^E
        (recurrent drive only, *no* input drive).

        When STD is enabled the recurrent term uses the modulated spike
        vector x · x_avail, consistent with the forward dynamics.
        """
        if self.p.enable_std:
            exc = self.W_EE @ (self.x * self._std_x_avail)
        else:
            exc = self.W_EE @ self.x

        if self.p.enable_dual_pool:
            inh = self.W_EI_global @ self.y_global + self.I_slow_E
        else:
            inh = self.W_EI @ self.y

        R = exc - inh - self.T_E
        return (R > 0).astype(np.float64)

    # ──────────────────────────────────────────────────────────
    #  Multi-timescale STD dynamics
    # ──────────────────────────────────────────────────────────

    def _update_std(self) -> None:
        """Advance the multi-timescale depression state by one time-step.

        For each temporal scale k ∈ {0, …, K−1}:

            D_k(t) = D_k(t−1) · exp(−dt / τ_k)  +  U · S_E(t−1)

        The exponential term lets existing depression decay towards zero
        (recovery), while each spike consumes a fraction U of resources,
        pushing D upward (depletion).  The combined depression is:

            D_total(t) = Σ_k  w_k · D_k(t)

        and the effective presynaptic resource availability is:

            x_avail(t) = clamp(1 − D_total(t),  0, ∞)

        Notes
        -----
        • self.x still holds S_E(t−1) at this point (before the threshold
          step overwrites it), so the depletion correctly targets the
          *previous* spike vector.
        • The decay factors are pre-computed in _init_std() to keep this
          inner-loop method allocation-free.
        """
        # Decay each scale and add spike-driven depletion (vectorised)
        #   _std_decay  : (K,)
        #   _std_D      : (K, N_E)
        #   self.x      : (N_E,)     — S_E(t−1)
        self._std_D *= self._std_decay[:, np.newaxis]
        self._std_D += self._std_U * self.x[np.newaxis, :]

        # Weighted combination across scales → D_total  (N_E,)
        D_total = self._std_weights @ self._std_D

        # Resource availability (clamped to non-negative)
        np.subtract(1.0, D_total, out=self._std_x_avail)
        np.maximum(self._std_x_avail, 0.0, out=self._std_x_avail)

    # ──────────────────────────────────────────────────────────
    #  Plasticity — Eqs. (5)–(7) + optional SP
    # ──────────────────────────────────────────────────────────

    def apply_stdp(self) -> None:
        """STDP on W^{EE}.

        Two variants are supported:

        * ``binary`` — the original 2009 rule (Eq. 5):

              ΔW_{ij} = η · (x_i(t)·x_j(t−1) − x_i(t−1)·x_j(t))

          This is a coincidence detector built from adjacent time-steps
          and is appropriate for dense McCulloch-Pitts firing.

        * ``lif``    — pair-based trace STDP.  Each neuron carries an
          exponentially-decaying spike trace with time-constant
          ``tau_trace``; the weight update is

              ΔW_{ij} = η · (x_i(t) · x_trace_j − x_trace_i · x_j(t))

          The trace is decayed *before* the update, then incremented
          with the current spike after the update.  This is the
          standard pre/post trace rule and behaves well under the
          sparse, irregular spiking produced by LIF dynamics.

        Weights are clipped to [0, ∞) after either update.
        """
        if self.p.eta_stdp == 0.0:
            return

        if self.p.enable_dual_pool:
            # Trace-based asymmetric STDP using the long-decay
            # eligibility trace (tau_trace_E ≈ 200 ms).  The trace was
            # already advanced inside `update`, so it currently holds
            # the post-spike value at time t.  Using a slow trace lets
            # potentiation/depression bridge the inter-tone silent gap.
            tr = self.x_trace_E
            dW = self.p.eta_stdp * (
                np.outer(self.x, tr) - np.outer(tr, self.x)
            )
            self.W_EE += dW * self.mask_EE
            np.maximum(self.W_EE, 0.0, out=self.W_EE)
        elif self.p.neuron_type == "lif":
            # Decay the pair trace one step (dt has already elapsed)
            self.x_trace *= self.decay_trace
            dW = self.p.eta_stdp * (
                np.outer(self.x, self.x_trace)
                - np.outer(self.x_trace, self.x)
            )
            self.W_EE += dW * self.mask_EE
            np.maximum(self.W_EE, 0.0, out=self.W_EE)
            # Increment trace with the spikes that just occurred
            self.x_trace += self.x
        else:
            dW = self.p.eta_stdp * (
                np.outer(self.x, self.x_prev) - np.outer(self.x_prev, self.x)
            )
            self.W_EE += dW * self.mask_EE
            np.maximum(self.W_EE, 0.0, out=self.W_EE)

    def apply_istdp(self) -> None:
        """Symmetric inhibitory STDP on W^{EI}_local (Vogels et al. 2011).

        Update rule (matrix form, vectorised):

            ΔW_{EI,local}[i, k] =  η_iSTDP · y_local[k] · (x_trace_E[i] − α)
                                 + η_iSTDP · x[i]      ·  y_trace_I[k]

        The first term is the canonical Vogels rule: whenever an
        inhibitory neuron k fires, every excitatory partner i it
        targets has its inhibitory weight pushed up if i was recently
        active above the target rate (x_trace_E[i] > α) and pulled
        down otherwise — driving each E neuron's mean trace toward α
        (firing-rate homeostasis without IP).

        The second term is the symmetric, "post-then-pre" partner that
        rewards inhibition that arrived just before an excitatory
        spike, completing the symmetric pair the rule is named for.

        Both terms operate on the LONG-decay eligibility traces, so
        learning persists across the silent gap between non-overlapping
        tones — exactly the regime motivating the refactor.

        W_EI_local is clipped to ``[0, w_ei_max]`` after the update.
        """
        if not self.p.enable_dual_pool:
            return
        if not self.p.enable_istdp:
            return
        if self.N_I_local == 0 or self.p.eta_istdp == 0.0:
            return

        eta   = self.p.eta_istdp
        alpha = self.p.alpha_istdp

        # Term 1: post-synaptic (E) trace gates the inhibitory spike.
        #   shape (N_E, 1) · (1, N_I_local) → (N_E, N_I_local)
        dW = eta * np.outer(self.x_trace_E - alpha, self.y_local)
        # Term 2: symmetric partner.
        dW += eta * np.outer(self.x, self.y_trace_I)

        self.W_EI_local += dW
        np.clip(self.W_EI_local, 0.0, self.p.w_ei_max, out=self.W_EI_local)

        # Refresh the legacy concatenated view so external diagnostics
        # see the up-to-date matrix (same backing data, cheap rebuild).
        self.W_EI = np.concatenate(
            [self.W_EI_global, self.W_EI_local], axis=1)

    def apply_sn(self) -> None:
        """Synaptic normalisation on W^{EE} — Eq. (6).

        W_{ij} ← sn_target × W_{ij} / Σ_j W_{ij}

        With sn_target=1 this is the original paper rule (incoming sum → 1).
        Larger values scale up the absolute recurrent drive, which is
        necessary when the network must support cross-population
        predictive co-activation through learned recurrent pathways.
        """
        target = getattr(self.p, 'sn_target', 1.0)
        row_sums = np.maximum(self.W_EE.sum(axis=1, keepdims=True), 1e-12)
        self.W_EE *= target / row_sums

    def apply_ip(self) -> None:
        """Intrinsic plasticity on T^E — Eq. (7).

        T_i(t+1) = T_i(t) + η_IP · (x_i(t) − H_IP)

        Thresholds are clipped to a mode-specific floor:

        * ``binary`` — floor at 0.05 to prevent runaway reverberation
          (binary units have no reset, so T_E ≤ 0 would let any
          recurrent activity self-excite).
        * ``lif``    — floor at 0.0.  After a spike V_E is hard-reset
          to v_reset, so there is no runaway risk, and the binary
          floor would cap IP below the homeostatic target whenever
          the network is legitimately sparse.
        """
        self.T_E += self.p.eta_ip * (self.x - self.H_IP)
        floor = 0.0 if self.p.neuron_type == "lif" else 0.05
        np.maximum(self.T_E, floor, out=self.T_E)

    def apply_sp(self) -> None:
        """Structural plasticity (optional; not in the 2009 paper).

        Prunes synapses whose weight has decayed below a threshold,
        then re-grows random new ones to maintain the total synapse count.
        """
        if not self.p.sp_enable:
            return
        if self.t % self.p.sp_interval != 0:
            return

        target_synapses = self.mask_EE.sum()

        # ── Prune ──
        prune = (self.W_EE < self.p.sp_prune_threshold) & (self.mask_EE > 0)
        self.W_EE[prune] = 0.0
        self.mask_EE[prune] = 0.0
        np.fill_diagonal(self.mask_EE, 0.0)
        np.fill_diagonal(self.W_EE, 0.0)

        # ── Grow ──
        deficit = int(target_synapses - self.mask_EE.sum())
        if deficit <= 0:
            return

        candidates = np.argwhere(self.mask_EE == 0)
        candidates = candidates[candidates[:, 0] != candidates[:, 1]]
        if len(candidates) == 0:
            return

        n_grow = min(deficit, len(candidates))
        chosen = self._rng.choice(len(candidates), n_grow, replace=False)
        for idx in chosen:
            i, j = candidates[idx]
            self.mask_EE[i, j] = 1.0
            self.W_EE[i, j] = 1e-3

    def plasticity_step(self) -> None:
        """Apply all plasticity rules in the canonical order.

        Order: STDP → iSTDP → SN → IP → SP

        iSTDP is interleaved between excitatory STDP and synaptic
        normalisation so the two Hebbian rules see the same network
        snapshot.  When ``enable_dual_pool`` / ``enable_istdp`` is off
        ``apply_istdp`` is a no-op, preserving the original 2009 order.
        """
        self.apply_stdp()
        self.apply_istdp()
        self.apply_sn()
        self.apply_ip()
        self.apply_sp()

    # ──────────────────────────────────────────────────────────
    #  High-level API
    # ──────────────────────────────────────────────────────────

    def forward(
        self,
        u: NDArray[np.float64],
        plastic: bool = True,
        ffi_boost: float = 0.0,
    ) -> NDArray[np.float64]:
        """One complete simulation tick: dynamics → plasticity → readout.

        Parameters
        ----------
        u : ndarray, shape (N_E,)
            Input drive for this time-step.
        plastic : bool
            If *True*, apply plasticity after the dynamics update.
        ffi_boost : float
            Feedforward inhibition threshold boost (0 = no FFI).

        Returns
        -------
        ndarray, shape (N_E,)
            Pseudo-state x′(t) (the internal representation the readout sees).
        """
        self.update(u, ffi_boost=ffi_boost)
        if plastic:
            self.plasticity_step()
        return self.pseudo_state()

    # ──────────────────────────────────────────────────────────
    #  Diagnostics (cheap, stateless queries)
    # ──────────────────────────────────────────────────────────

    @property
    def excitatory_rate(self) -> float:
        """Fraction of excitatory neurons currently active."""
        return float(self.x.mean())

    @property
    def inhibitory_rate(self) -> float:
        """Fraction of inhibitory neurons currently active."""
        return float(self.y.mean())

    def weight_stats(self) -> Dict[str, float]:
        """Summary statistics of the active W^{EE} synapses."""
        active = self.W_EE[self.mask_EE > 0]
        if len(active) == 0:
            return {"mean": 0.0, "std": 0.0, "sparsity": 1.0, "n_synapses": 0.0}
        return {
            "mean": float(active.mean()),
            "std": float(active.std()),
            "sparsity": 1.0 - float(self.mask_EE.mean()),
            "n_synapses": float(self.mask_EE.sum()),
        }

    # ──────────────────────────────────────────────────────────
    #  Checkpointing — save / load / copy
    # ──────────────────────────────────────────────────────────

    def state_dict(self) -> Dict[str, object]:
        """Return a serialisable snapshot of the full network state.

        The dict contains all weight matrices, thresholds, activity
        vectors, the simulation clock, and the SornParams used to
        construct the model.  It is designed to be saved with
        :func:`numpy.savez` or :mod:`pickle`.
        """
        d = {
            "W_EE": self.W_EE.copy(),
            "mask_EE": self.mask_EE.copy(),
            "W_EI": self.W_EI.copy(),
            "W_IE": self.W_IE.copy(),
            "T_E": self.T_E.copy(),
            "T_I": self.T_I.copy(),
            "x": self.x.copy(),
            "y": self.y.copy(),
            "x_prev": self.x_prev.copy(),
            "V_E": self.V_E.copy(),
            "V_I": self.V_I.copy(),
            "x_trace": self.x_trace.copy(),
            "t": self.t,
            "params": self.p,
        }
        # Persist STD state for faithful checkpoint restoration
        if self.p.enable_std and self._std_D is not None:
            d["std_D"] = self._std_D.copy()
            d["std_x_avail"] = self._std_x_avail.copy()
        # Persist dual-pool state
        if self.p.enable_dual_pool:
            d["W_EI_global"] = self.W_EI_global.copy()
            d["W_IE_global"] = self.W_IE_global.copy()
            d["W_EI_local"]  = self.W_EI_local.copy()
            d["W_IE_local"]  = self.W_IE_local.copy()
            d["inh_local_group"] = self.inh_local_group.copy()
            d["channel_map"] = self.channel_map.copy()
            d["x_trace_E"]   = self.x_trace_E.copy()
            d["y_trace_I"]   = self.y_trace_I.copy()
            d["I_slow_E"]    = self.I_slow_E.copy()
            d["y_global"]    = self.y_global.copy()
            d["y_local"]     = self.y_local.copy()
        return d

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """Restore network state from a dict produced by :meth:`state_dict`."""
        self.W_EE = state["W_EE"].copy()
        self.mask_EE = state["mask_EE"].copy()
        self.W_EI = state["W_EI"].copy()
        self.W_IE = state["W_IE"].copy()
        self.T_E = state["T_E"].copy()
        self.T_I = state["T_I"].copy()
        self.x = state["x"].copy()
        self.y = state["y"].copy()
        self.x_prev = state["x_prev"].copy()
        self.t = state["t"]
        # LIF state (present in checkpoints written after this version)
        if "V_E" in state:
            self.V_E = state["V_E"].copy()
        if "V_I" in state:
            self.V_I = state["V_I"].copy()
        if "x_trace" in state:
            self.x_trace = state["x_trace"].copy()
        # Restore STD state if present in checkpoint
        if self.p.enable_std and "std_D" in state:
            self._std_D = state["std_D"].copy()
            self._std_x_avail = state["std_x_avail"].copy()
        # Restore dual-pool state if present
        if self.p.enable_dual_pool and "W_EI_local" in state:
            self.W_EI_global = state["W_EI_global"].copy()
            self.W_IE_global = state["W_IE_global"].copy()
            self.W_EI_local  = state["W_EI_local"].copy()
            self.W_IE_local  = state["W_IE_local"].copy()
            self.inh_local_group = state["inh_local_group"].copy()
            self.channel_map = state["channel_map"].copy()
            self.x_trace_E   = state["x_trace_E"].copy()
            self.y_trace_I   = state["y_trace_I"].copy()
            self.I_slow_E    = state["I_slow_E"].copy()
            self.y_global    = state["y_global"].copy()
            self.y_local     = state["y_local"].copy()

    def save_checkpoint(self, path: Union[str, Path]) -> Path:
        """Persist the full network state to disk as a ``.pkl`` file.

        Parameters
        ----------
        path : str or Path
            Destination file.  Parent directories are created automatically.

        Returns
        -------
        Path
            Resolved path to the written file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.state_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)
        size_kb = path.stat().st_size / 1024
        print(f"  [Checkpoint] Saved → {path}  ({size_kb:.0f} KB)")
        return path.resolve()

    @classmethod
    def from_checkpoint(cls, path: Union[str, Path]) -> "SORN":
        """Reconstruct a SORN instance from a saved checkpoint.

        Parameters
        ----------
        path : str or Path
            File previously created by :meth:`save_checkpoint`.

        Returns
        -------
        SORN
            Fully restored network (weights, thresholds, state, clock).
        """
        path = Path(path)
        with open(path, "rb") as f:
            state = pickle.load(f)
        sorn = cls(state["params"])
        sorn.load_state_dict(state)
        print(f"  [Checkpoint] Loaded ← {path}  (t = {sorn.t})")
        return sorn

    def clone(self) -> "SORN":
        """Return a deep copy of this network (independent state)."""
        return copy.deepcopy(self)