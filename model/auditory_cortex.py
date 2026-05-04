"""
model.auditory_cortex — Hierarchical auditory cortex with A1 and PEG.
======================================================================

Implements a two-area spiking network model of the auditory cortex with
tonotopic input organisation, inspired by predictive coding theory.

Architecture
------------
                 ┌──────────────────────────────────┐
                 │   Tonotopic input layer           │
                 │   N_tones × 40 neurons/tone       │
                 │   (frequency-specific channels)    │
                 └────────────┬─────────────────────┘
                              │  sparse thalamocortical
                              ▼  (W_input, density ~0.15)
                 ┌──────────────────────────────────┐
                 │   A1 — Primary Auditory Cortex    │
                 │   200 E  ←→  100 I                │
                 │   STDP + SN + IP + SP (+ STD)     │
                 │                                    │
                 │   Error neurons: excitatory units  │
                 │   whose residual drive (after      │
                 │   subtracting top-down prediction)  │
                 │   is forwarded to PEG              │
                 └──────┬─────────────┬──────────────┘
                forward │             ↑ backward
            (1-to-1,    │             │ (sparse, learned,
             pred error) │             │  prediction signal)
                        ▼             │
                 ┌──────────────────────────────────┐
                 │   PEG — Posterior Ectosylvian     │
                 │   200 E  ←→  40 I                 │
                 │   STDP + SN + IP + SP (+ STD)     │
                 │                                    │
                 │   Learns temporal regularities;    │
                 │   sends predictions back to A1     │
                 └──────────────────────────────────┘

Forward path : one-to-one A1_E[i] → PEG_E[i], carrying prediction errors.
Backward path: sparse PEG_E → A1_E, carrying learned predictions.

Each area is a complete SORN with its own recurrent connectivity and
plasticity rules.  The inter-area connections introduce a hierarchical
coupling that implements the core loop of predictive coding:

    prediction error  =  bottom-up drive  −  top-down prediction
    prediction        =  PEG recurrent state projected back to A1

References
----------
Lazar, Pipa & Triesch (2009). SORN. Front Comput Neurosci.
Rao & Ballard (1999). Predictive coding in visual cortex. Nat Neurosci.
Friston (2005). A theory of cortical responses. Phil Trans R Soc B.
"""

from __future__ import annotations

import copy
import pickle
import numpy as np
from numpy.typing import NDArray
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from .hierarchical_config import HierarchicalConfig, AreaParams


# ══════════════════════════════════════════════════════════════════
#  TONOTOPIC INPUT LAYER
# ══════════════════════════════════════════════════════════════════

class TonotopicInput:
    """Frequency-organised thalamocortical input layer.

    Each tone is represented by a dedicated subpopulation of neurons
    arranged tonotopically — adjacent tones occupy adjacent neural
    territory, mimicking the cochleotopic gradient observed in the
    auditory thalamus (MGBv) and layer IV of A1.

    Parameters
    ----------
    tones : tuple of str
        Ordered tone labels (e.g. ("A", "B", "C", "D", "E")).
    neurons_per_tone : int
        Size of each frequency-specific subpopulation.
    N_E_target : int
        Number of excitatory neurons in the target area (A1).
    projection_density : float
        Connection probability for each input neuron → target E neuron.
    rng : numpy.random.RandomState
        Seeded RNG for reproducibility.
    """

    def __init__(
        self,
        tones: Tuple[str, ...],
        neurons_per_tone: int,
        N_E_target: int,
        projection_density: float,
        rng: np.random.RandomState,
    ) -> None:
        self.tones = tones
        self.neurons_per_tone = neurons_per_tone
        self.n_total = len(tones) * neurons_per_tone
        self.N_E_target = N_E_target

        # Tonotopic assignment: tone i occupies neurons [i*npt, (i+1)*npt)
        self.tone_indices: Dict[str, NDArray[np.intp]] = {}
        for i, tone in enumerate(tones):
            start = i * neurons_per_tone
            end = start + neurons_per_tone
            self.tone_indices[tone] = np.arange(start, end)

        # Thalamocortical projection W_input: (n_total, N_E_target)
        # Sparse random connectivity with tonotopic bias:
        # neurons near the tone's frequency band project more densely
        # to a corresponding region of A1, creating a rough tonotopic
        # gradient in the cortical target.
        self.W_input = np.zeros((self.n_total, N_E_target), dtype=np.float64)
        n_tones = len(tones)
        for i in range(n_tones):
            inp_start = i * neurons_per_tone
            inp_end = inp_start + neurons_per_tone
            # Each input neuron connects to target E neurons with the
            # given density, but with a mild tonotopic bias: the
            # corresponding 'region' of target neurons gets 2× density.
            region_start = int(i * N_E_target / n_tones)
            region_end = int((i + 1) * N_E_target / n_tones)
            for inp_j in range(inp_start, inp_end):
                # Baseline connectivity
                mask = rng.random(N_E_target) < projection_density
                # Boost for tonotopic region
                boost_mask = rng.random(region_end - region_start) < projection_density
                mask[region_start:region_end] |= boost_mask
                self.W_input[inp_j, :] = mask.astype(np.float64)

        # Normalise so each target neuron receives comparable total drive
        col_sums = np.maximum(self.W_input.sum(axis=0, keepdims=True), 1e-12)
        self.W_input /= col_sums

        # Pre-compute cortical activation patterns
        self._patterns: Dict[str, NDArray[np.float64]] = {}
        for tone in tones:
            u_inp = np.zeros(self.n_total, dtype=np.float64)
            u_inp[self.tone_indices[tone]] = 1.0
            # Project through thalamocortical weights
            self._patterns[tone] = u_inp @ self.W_input

    def encode(self, tone: str) -> NDArray[np.float64]:
        """Return the cortical drive vector for a given tone.

        Parameters
        ----------
        tone : str
            Tone label, or "silence" for zero input.

        Returns
        -------
        ndarray, shape (N_E_target,)
            Drive to A1 excitatory neurons.
        """
        if tone == "silence":
            return np.zeros(self.N_E_target, dtype=np.float64)
        return self._patterns[tone].copy()

    def encode_multi(self, tones_active: Tuple[str, ...]) -> NDArray[np.float64]:
        """Encode multiple simultaneous tones (superposition)."""
        u = np.zeros(self.N_E_target, dtype=np.float64)
        for tone in tones_active:
            if tone != "silence":
                u += self._patterns[tone]
        return u


# ══════════════════════════════════════════════════════════════════
#  CORTICAL AREA — SORN with all plasticity mechanisms
# ══════════════════════════════════════════════════════════════════

class CorticalArea:
    """A single cortical area implemented as a SORN.

    This is a self-contained SORN with excitatory and inhibitory
    populations, full plasticity (STDP, SN, IP, optional SP and STD),
    and the ability to receive external drive from upstream areas.

    Parameters
    ----------
    params : AreaParams
        Area-specific hyperparameters.
    name : str
        Human-readable label (e.g. "A1", "PEG").
    rng : numpy.random.RandomState
        Seeded RNG for reproducibility.
    """

    def __init__(self, params: AreaParams, name: str,
                 rng: np.random.RandomState) -> None:
        self.p = params
        self.name = name
        self._rng = rng

        self.N_E = params.N_E
        self.N_I = params.N_I

        # Resolve target firing rate
        self.H_IP = params.H_IP if params.H_IP is not None else 0.1

        # ── Weight matrices ──
        self.W_EE, self.mask_EE = self._init_W_EE()
        self.W_EI = self._init_dense(self.N_E, self.N_I)   # I → E
        self.W_IE = self._init_dense(self.N_I, self.N_E)   # E → I

        # ── Thresholds ──
        self.T_E = rng.rand(self.N_E) * params.T_E_max
        self.T_I = rng.rand(self.N_I) * params.T_I_max

        # ── State ──
        self.x = np.zeros(self.N_E, dtype=np.float64)
        self.y = np.zeros(self.N_I, dtype=np.float64)
        self.x_prev = np.zeros(self.N_E, dtype=np.float64)
        self.t: int = 0

        # ── STD (optional) ──
        self._std_D: Optional[NDArray] = None
        self._std_x_avail = np.ones(self.N_E, dtype=np.float64)
        if params.enable_std:
            self._init_std()

    # ── Initialisation helpers ──────────────────────────────────

    def _init_W_EE(self) -> Tuple[NDArray, NDArray]:
        """Sparse Erdős–Rényi E→E with row-sum normalisation."""
        N = self.N_E
        p_ee = self.p.lambda_W / N
        mask = (self._rng.rand(N, N) < p_ee).astype(np.float64)
        np.fill_diagonal(mask, 0.0)
        W = self._rng.rand(N, N) * mask
        row_sums = np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        W /= row_sums
        mask = (W > 0).astype(np.float64)
        return W, mask

    def _init_dense(self, n_rows: int, n_cols: int) -> NDArray:
        """Dense weight matrix with row-sum normalisation."""
        W = self._rng.rand(n_rows, n_cols)
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        return W

    def _init_std(self) -> None:
        """Initialise multi-timescale short-term depression."""
        p = self.p
        n_scales = len(p.std_tau)
        self._std_D = np.zeros((n_scales, self.N_E), dtype=np.float64)
        self._std_decay = np.exp(
            -p.std_dt / np.array(p.std_tau, dtype=np.float64))
        self._std_weights = np.array(p.std_weights, dtype=np.float64)
        self._std_U = p.std_U
        self._std_x_avail = np.ones(self.N_E, dtype=np.float64)

    # ── Dynamics ────────────────────────────────────────────────

    def update(self, u: NDArray[np.float64],
               ffi_boost: float = 0.0) -> Tuple[NDArray, NDArray]:
        """Advance one time-step.

        Parameters
        ----------
        u : ndarray, shape (N_E,)
            Total external drive (bottom-up input + top-down prediction
            for A1, or feedforward prediction error for PEG).
        ffi_boost : float
            Feedforward inhibition threshold boost.

        Returns
        -------
        x, y : ndarray
            Updated excitatory and inhibitory activity.
        """
        self.x_prev = self.x.copy()

        # Recurrent E→E, optionally modulated by STD
        if self.p.enable_std:
            self._update_std()
            exc_rec = self.W_EE @ (self.x * self._std_x_avail)
        else:
            exc_rec = self.W_EE @ self.x

        # Excitatory potential
        potential_E = exc_rec - self.W_EI @ self.y + u - self.T_E - ffi_boost
        x_new = (potential_E > 0).astype(np.float64)

        # Inhibitory potential (uses x(t), not x(t+1))
        potential_I = self.W_IE @ self.x - self.T_I + ffi_boost * 0.5
        y_new = (potential_I > 0).astype(np.float64)

        self.x = x_new
        self.y = y_new
        self.t += 1
        return self.x, self.y

    def _update_std(self) -> None:
        """Advance multi-timescale depression by one step."""
        self._std_D *= self._std_decay[:, np.newaxis]
        self._std_D += self._std_U * self.x[np.newaxis, :]
        D_total = self._std_weights @ self._std_D
        np.subtract(1.0, D_total, out=self._std_x_avail)
        np.maximum(self._std_x_avail, 0.0, out=self._std_x_avail)

    def pseudo_state(self) -> NDArray[np.float64]:
        """Recurrent-only state (no input drive) — the readout vector."""
        if self.p.enable_std:
            R = (self.W_EE @ (self.x * self._std_x_avail)
                 - self.W_EI @ self.y - self.T_E)
        else:
            R = self.W_EE @ self.x - self.W_EI @ self.y - self.T_E
        return (R > 0).astype(np.float64)

    # ── Plasticity ──────────────────────────────────────────────

    def apply_stdp(self) -> None:
        """STDP on W^{EE} (Eq. 5)."""
        dW = self.p.eta_stdp * (
            np.outer(self.x, self.x_prev) - np.outer(self.x_prev, self.x))
        self.W_EE += dW * self.mask_EE
        np.maximum(self.W_EE, 0.0, out=self.W_EE)

    def apply_sn(self) -> None:
        """Synaptic normalisation on W^{EE} (Eq. 6)."""
        row_sums = np.maximum(self.W_EE.sum(axis=1, keepdims=True), 1e-12)
        self.W_EE /= row_sums

    def apply_ip(self) -> None:
        """Intrinsic plasticity on T^E (Eq. 7)."""
        self.T_E += self.p.eta_ip * (self.x - self.H_IP)
        np.maximum(self.T_E, 0.05, out=self.T_E)

    def apply_sp(self) -> None:
        """Structural plasticity (prune + regrow)."""
        if not self.p.sp_enable or self.t % self.p.sp_interval != 0:
            return
        target = self.mask_EE.sum()
        prune = (self.W_EE < self.p.sp_prune_threshold) & (self.mask_EE > 0)
        self.W_EE[prune] = 0.0
        self.mask_EE[prune] = 0.0
        np.fill_diagonal(self.mask_EE, 0.0)
        np.fill_diagonal(self.W_EE, 0.0)
        deficit = int(target - self.mask_EE.sum())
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
        """Apply all plasticity rules: STDP → SN → IP → SP."""
        self.apply_stdp()
        self.apply_sn()
        self.apply_ip()
        self.apply_sp()

    # ── Diagnostics ─────────────────────────────────────────────

    @property
    def excitatory_rate(self) -> float:
        return float(self.x.mean())

    @property
    def inhibitory_rate(self) -> float:
        return float(self.y.mean())

    def weight_stats(self) -> Dict[str, float]:
        active = self.W_EE[self.mask_EE > 0]
        if len(active) == 0:
            return {"mean": 0.0, "std": 0.0, "sparsity": 1.0}
        return {
            "mean": float(active.mean()),
            "std": float(active.std()),
            "sparsity": 1.0 - float(self.mask_EE.mean()),
        }

    # ── Serialisation ───────────────────────────────────────────

    def state_dict(self) -> Dict[str, object]:
        d = {
            "W_EE": self.W_EE.copy(), "mask_EE": self.mask_EE.copy(),
            "W_EI": self.W_EI.copy(), "W_IE": self.W_IE.copy(),
            "T_E": self.T_E.copy(), "T_I": self.T_I.copy(),
            "x": self.x.copy(), "y": self.y.copy(),
            "x_prev": self.x_prev.copy(), "t": self.t,
            "name": self.name, "params": self.p,
        }
        if self.p.enable_std and self._std_D is not None:
            d["std_D"] = self._std_D.copy()
            d["std_x_avail"] = self._std_x_avail.copy()
        return d

    def load_state_dict(self, state: Dict[str, object]) -> None:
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
        if self.p.enable_std and "std_D" in state:
            self._std_D = state["std_D"].copy()
            self._std_x_avail = state["std_x_avail"].copy()


# ══════════════════════════════════════════════════════════════════
#  HIERARCHICAL AUDITORY CORTEX
# ══════════════════════════════════════════════════════════════════

class AuditoryCortex:
    """Two-area hierarchical auditory cortex model.

    Combines a tonotopic input layer, primary auditory cortex (A1),
    and posterior ectosylvian gyrus (PEG) into a predictive coding
    hierarchy.  A1 computes prediction errors (bottom-up minus
    top-down prediction) and sends them forward to PEG via one-to-one
    connections.  PEG learns temporal regularities through its
    recurrent dynamics and projects predictions back to A1 via sparse
    learned connections.

    Parameters
    ----------
    cfg : HierarchicalConfig
        Complete model configuration.

    Attributes
    ----------
    input_layer : TonotopicInput
        Frequency-organised thalamocortical input.
    a1 : CorticalArea
        Primary auditory cortex.
    peg : CorticalArea
        Posterior ectosylvian gyrus (secondary area).
    W_forward : ndarray, shape (A1.N_E, PEG.N_E)
        One-to-one feedforward weights (prediction error path).
    W_backward : ndarray, shape (PEG.N_E, A1.N_E)
        Sparse feedback weights (prediction path).
    """

    def __init__(self, cfg: HierarchicalConfig) -> None:
        self.cfg = cfg
        self._rng = np.random.RandomState(cfg.seed)

        # ── Tonotopic input ──
        self.input_layer = TonotopicInput(
            tones=cfg.tones,
            neurons_per_tone=cfg.neurons_per_tone,
            N_E_target=cfg.a1.N_E,
            projection_density=cfg.input_projection_density,
            rng=np.random.RandomState(self._rng.randint(2**31)),
        )

        # ── Cortical areas ──
        self.a1 = CorticalArea(
            cfg.a1, name="A1",
            rng=np.random.RandomState(self._rng.randint(2**31)))
        self.peg = CorticalArea(
            cfg.peg, name="PEG",
            rng=np.random.RandomState(self._rng.randint(2**31)))

        # ── Inter-area connections ──
        self._init_forward()
        self._init_backward()

        # Simulation clock (global, spanning both areas)
        self.t: int = 0

    # ── Inter-area connection initialisation ────────────────────

    def _init_forward(self) -> None:
        """One-to-one A1 → PEG feedforward connections.

        Each A1 excitatory neuron i maps to exactly PEG neuron i,
        carrying the prediction error signal.  The weight matrix is
        diagonal: W_forward[i, i] = w_init, all off-diagonal = 0.

        This one-to-one mapping preserves the tonotopic organisation
        established in A1 through to the secondary area.
        """
        assert self.cfg.a1.N_E == self.cfg.peg.N_E, (
            f"One-to-one forward requires A1.N_E == PEG.N_E, "
            f"got {self.cfg.a1.N_E} vs {self.cfg.peg.N_E}")
        N = self.cfg.a1.N_E
        self.W_forward = np.eye(N, dtype=np.float64) * self.cfg.forward_weight_init
        self.mask_forward = np.eye(N, dtype=np.float64)

    def _init_backward(self) -> None:
        """Sparse PEG → A1 feedback connections (predictions).

        Unlike the forward path, the backward path is many-to-many and
        sparse, reflecting the broader receptive fields and contextual
        integration observed in higher auditory areas.  These weights
        are learned via inter-area STDP.
        """
        N_peg = self.cfg.peg.N_E
        N_a1 = self.cfg.a1.N_E
        mask = (self._rng.random((N_peg, N_a1))
                < self.cfg.backward_density).astype(np.float64)
        W = self._rng.rand(N_peg, N_a1) * mask * self.cfg.backward_weight_init
        # Row-normalise so each PEG neuron's total prediction is bounded
        row_sums = np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        self.W_backward = W / row_sums * self.cfg.backward_weight_init
        self.mask_backward = mask

    # ── Forward pass ────────────────────────────────────────────

    def forward(
        self,
        tone: str,
        plastic: bool = True,
        ffi_boost: Optional[float] = None,
    ) -> Dict[str, NDArray[np.float64]]:
        """One complete simulation tick through the full hierarchy.

        Processing order:
            1. Encode tone → thalamocortical drive to A1
            2. Compute top-down prediction from PEG(t-1) → A1
            3. A1 update: input drive − prediction → prediction error
            4. Compute feedforward prediction error → PEG drive
            5. PEG update with prediction error as input
            6. Apply within-area plasticity (both areas)
            7. Apply inter-area STDP on backward connections

        Parameters
        ----------
        tone : str
            Current tone label (or "silence").
        plastic : bool
            If True, apply all plasticity rules.
        ffi_boost : float or None
            Override for feedforward inhibition (None → use config).

        Returns
        -------
        dict
            "a1_x": A1 excitatory state,
            "a1_pseudo": A1 pseudo-state (readout),
            "peg_x": PEG excitatory state,
            "peg_pseudo": PEG pseudo-state (readout),
            "prediction_error": feedforward signal A1→PEG,
            "prediction": feedback signal PEG→A1.
        """
        boost = ffi_boost if ffi_boost is not None else self.cfg.ffi_boost

        # 1. Thalamocortical drive
        u_thalamic = self.input_layer.encode(tone)

        # 2. Top-down prediction from PEG → A1
        #    PEG excitatory state projected through backward weights
        prediction = self.W_backward.T @ self.peg.x  # (N_a1,)

        # 3. A1 drive = bottom-up input − top-down prediction
        #    Prediction suppresses expected input; residual = prediction error
        u_a1 = u_thalamic - prediction
        # Ensure non-negative drive (prediction can only suppress, not excite)
        np.maximum(u_a1, 0.0, out=u_a1)

        # 4. A1 update
        self.a1.update(u_a1, ffi_boost=boost)

        # 5. Feedforward prediction error: A1 → PEG (one-to-one)
        pred_error = self.W_forward @ self.a1.x  # (N_peg,)

        # 6. PEG update with prediction error as drive
        self.peg.update(pred_error, ffi_boost=boost * 0.5)

        # 7. Plasticity
        if plastic:
            self.a1.plasticity_step()
            self.peg.plasticity_step()
            self._apply_inter_area_stdp()

        self.t += 1

        return {
            "a1_x": self.a1.x.copy(),
            "a1_pseudo": self.a1.pseudo_state(),
            "peg_x": self.peg.x.copy(),
            "peg_pseudo": self.peg.pseudo_state(),
            "prediction_error": pred_error.copy(),
            "prediction": prediction.copy(),
        }

    def forward_silent(self, plastic: bool = True) -> Dict[str, NDArray]:
        """Convenience: one tick with no auditory input."""
        return self.forward("silence", plastic=plastic)

    # ── Inter-area STDP ─────────────────────────────────────────

    def _apply_inter_area_stdp(self) -> None:
        """Hebbian learning on PEG→A1 backward connections.

        The backward weights learn to predict A1 activity from PEG
        activity, implementing the 'prediction' arm of predictive coding.

        Rule:  ΔW_{ij} = η · (peg_x_i(t) · a1_x_j(t)
                             − peg_x_prev_i · a1_x_prev_j)

        This correlational rule strengthens connections from PEG neurons
        that are active *before* A1 neurons fire (predictive), and
        weakens those that fire *after* (retrodictive/error-like).
        """
        eta = self.cfg.backward_eta_stdp

        # Potentiation: PEG(t) predicts A1(t)
        dW = eta * (
            np.outer(self.peg.x, self.a1.x)
            - np.outer(self.peg.x_prev, self.a1.x_prev)
        )
        self.W_backward += dW * self.mask_backward
        np.maximum(self.W_backward, 0.0, out=self.W_backward)

        # Row-normalise backward weights (keep total prediction bounded)
        row_sums = np.maximum(
            self.W_backward.sum(axis=1, keepdims=True), 1e-12)
        self.W_backward /= row_sums
        # Rescale to maintain approximate magnitude
        self.W_backward *= self.cfg.backward_weight_init

    # ── Forward weight modulation (optional) ────────────────────

    def modulate_forward_weights(self, gain: float = 1.0) -> None:
        """Scale the forward (A1→PEG) weights by a gain factor.

        Useful for ablation studies: gain=0 disconnects forward path,
        gain>1 amplifies prediction errors, gain<1 attenuates them.
        """
        self.W_forward = self.mask_forward * (
            self.cfg.forward_weight_init * gain)

    def ablate_backward(self) -> None:
        """Zero out all PEG→A1 backward connections.

        Removes top-down predictions, turning A1 into a purely
        bottom-up processor.  For studying the contribution of
        predictive feedback to adaptation and deviance detection.
        """
        self.W_backward[:] = 0.0

    def ablate_a1_inhibition(self) -> None:
        """Remove inhibition within A1."""
        self.a1.W_EI[:] = 0.0
        self.a1.W_IE[:] = 0.0

    def ablate_peg_inhibition(self) -> None:
        """Remove inhibition within PEG."""
        self.peg.W_EI[:] = 0.0
        self.peg.W_IE[:] = 0.0

    # ── Diagnostics ─────────────────────────────────────────────

    def summary(self) -> str:
        """Human-readable model summary."""
        lines = [
            f"AuditoryCortex — {self.cfg.name}",
            f"  Input:  {self.cfg.n_tones} tones × "
            f"{self.cfg.neurons_per_tone} neurons = "
            f"{self.cfg.n_input} total",
            f"  A1:     {self.a1.N_E} E + {self.a1.N_I} I"
            f"  (STD={'on' if self.a1.p.enable_std else 'off'})",
            f"  PEG:    {self.peg.N_E} E + {self.peg.N_I} I"
            f"  (STD={'on' if self.peg.p.enable_std else 'off'})",
            f"  Forward:  one-to-one A1→PEG "
            f"(w={self.cfg.forward_weight_init:.2f})",
            f"  Backward: sparse PEG→A1 "
            f"(density={self.cfg.backward_density:.2f}, "
            f"η={self.cfg.backward_eta_stdp:.4f})",
            f"  Total E neurons: {self.a1.N_E + self.peg.N_E}",
            f"  Total I neurons: {self.a1.N_I + self.peg.N_I}",
            f"  Total parameters: ~{self._count_params():,}",
        ]
        return "\n".join(lines)

    def _count_params(self) -> int:
        """Approximate parameter count (weights + thresholds)."""
        n = 0
        for area in (self.a1, self.peg):
            n += area.mask_EE.sum()        # W_EE active synapses
            n += area.N_E * area.N_I       # W_EI
            n += area.N_I * area.N_E       # W_IE
            n += area.N_E + area.N_I       # thresholds
        n += self.mask_forward.sum()       # forward connections
        n += self.mask_backward.sum()      # backward connections
        n += self.input_layer.W_input.sum() > 0  # input weights
        return int(n)

    def rates(self) -> Dict[str, float]:
        """Current firing rates in both areas."""
        return {
            "a1_exc": self.a1.excitatory_rate,
            "a1_inh": self.a1.inhibitory_rate,
            "peg_exc": self.peg.excitatory_rate,
            "peg_inh": self.peg.inhibitory_rate,
        }

    # ── Serialisation ───────────────────────────────────────────

    def state_dict(self) -> Dict[str, object]:
        """Full serialisable snapshot of the hierarchical model."""
        return {
            "cfg": self.cfg,
            "a1": self.a1.state_dict(),
            "peg": self.peg.state_dict(),
            "W_forward": self.W_forward.copy(),
            "mask_forward": self.mask_forward.copy(),
            "W_backward": self.W_backward.copy(),
            "mask_backward": self.mask_backward.copy(),
            "W_input": self.input_layer.W_input.copy(),
            "tone_indices": dict(self.input_layer.tone_indices),
            "t": self.t,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """Restore from a state dict."""
        self.a1.load_state_dict(state["a1"])
        self.peg.load_state_dict(state["peg"])
        self.W_forward = state["W_forward"].copy()
        self.mask_forward = state["mask_forward"].copy()
        self.W_backward = state["W_backward"].copy()
        self.mask_backward = state["mask_backward"].copy()
        self.input_layer.W_input = state["W_input"].copy()
        self.t = state["t"]

    def save_checkpoint(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.state_dict(), f,
                        protocol=pickle.HIGHEST_PROTOCOL)
        size_kb = path.stat().st_size / 1024
        print(f"  [Checkpoint] {self.cfg.name} → {path}  ({size_kb:.0f} KB)")
        return path.resolve()

    @classmethod
    def from_checkpoint(cls, path: Union[str, Path]) -> "AuditoryCortex":
        path = Path(path)
        with open(path, "rb") as f:
            state = pickle.load(f)
        model = cls(state["cfg"])
        model.load_state_dict(state)
        print(f"  [Checkpoint] Loaded ← {path}  (t = {model.t})")
        return model

    def clone(self) -> "AuditoryCortex":
        return copy.deepcopy(self)
