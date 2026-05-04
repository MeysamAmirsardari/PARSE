"""
task/roving/config.py
=====================
Preset configurations for the Roving Oddball experiment.

Paradigm
--------
Blocks of 15 consecutive repetitions of a 3-tone sequence.
Tone duration 180 ms, no inter-tone gap, 1 s inter-sequence gap.
Plasticity remains ON throughout (the network is always learning).

The deviant tone can be placed at position 1, 2, or 3 in the sequence.
  deviant_tone_pos=3 → ABC, ABD, ABE  (default — classical)
  deviant_tone_pos=2 → ACB, ADB, AEB
  deviant_tone_pos=1 → CAB, DAB, EAB

Shared tones are always A and B.  Variable (deviant) tones are C, D, E.

STD calibration
---------------
U = 0.05 (mild utilisation) preserves recurrent reverberation while
enabling repetition suppression across the three task-relevant time
scales: fast (~50 ms, within-tone), medium (~500 ms, within-sequence),
slow (~5000 ms, across-sequence history).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


# ==================================================================
#  WORD GENERATION FROM DEVIANT POSITION
# ==================================================================

# Fixed tones occupy the 2 non-deviant positions; variable tones
# occupy the deviant position (one per word).
SHARED_TONES = ("A", "B")     # always present in every word
VARIABLE_TONES = ("C", "D", "E")  # one of these fills the deviant slot


def _make_words(deviant_tone_pos: int) -> Tuple[str, ...]:
    """Generate the 3 word types given the deviant tone position.

    The deviant position is filled with C, D, or E.
    The two non-deviant positions are filled with A and B (in order).

    Examples
    --------
    >>> _make_words(3)
    ('ABC', 'ABD', 'ABE')
    >>> _make_words(2)
    ('ACB', 'ADB', 'AEB')
    >>> _make_words(1)
    ('CAB', 'DAB', 'EAB')
    """
    if deviant_tone_pos not in (1, 2, 3):
        raise ValueError(f"deviant_tone_pos must be 1, 2, or 3, got {deviant_tone_pos}")

    words = []
    shared_iter_positions = [p for p in (1, 2, 3) if p != deviant_tone_pos]
    for var_tone in VARIABLE_TONES:
        slots = [""] * 3
        slots[deviant_tone_pos - 1] = var_tone   # 1-indexed → 0-indexed
        si = 0
        for p in shared_iter_positions:
            slots[p - 1] = SHARED_TONES[si]
            si += 1
        words.append("".join(slots))
    return tuple(words)


# ==================================================================
#  CONFIGURATION DATACLASS
# ==================================================================

@dataclass(frozen=True)
class RovingConfig:
    """Complete, immutable configuration for one roving oddball run."""

    # --- Identity ---
    name: str = "default"

    # --- Network ---
    N_E: int = 200
    N_U: int = 20
    lambda_W: int = 10
    sp_enable: bool = True
    sp_interval: int = 2000
    sp_prune_threshold: float = 1e-4

    # --- Plasticity ---
    eta_stdp: float = 0.001
    eta_ip: float = 0.001
    warmup_eta_ip: float = 0.001    # IP rate during warmup (can be faster)
    warmup_eta_stdp: Optional[float] = None  # STDP rate during warmup; None → eta_stdp
    H_IP: Optional[float] = None  # IP target rate; None → 2·N_U/N_E (paper)

    # --- Short-Term Depression ---
    # sustained_std = STDParams(
    #     tau=(100.0, 800.0, 5000.0),
    #     weights=(0.1, 0.7, 0.2),
    #     U=0.06,
    #     dt=1.0
    # )
    enable_std: bool = False
    std_tau: Tuple[float, ...] = (50.0, 500.0, 5000.0)
    std_weights: Tuple[float, ...] = (0.5, 0.3, 0.2)
    std_U: float = 0.05
    std_dt: float = 1.0

    # --- Input encoding ---
    channels_per_tone: int = 4
    projection_density: float = 0.08   # only used for W_EU
    input_coverage: float = 0.60       # max fraction of N_E driven by inputs

    # --- Thalamocortical (TC) input dynamics ---
    # The thalamic drive to each sensory neuron is now modelled as a
    # depressed Poisson process rather than a constant square wave:
    #   raw spike   S_raw ~ Bernoulli(thalamic_prob)
    #   actual u    u(t) = S_raw * R_TC(t)
    #   recovery    R_TC(t+1) = R_TC(t) + (1 - R_TC(t))/tc_tau
    #                            - tc_U * R_TC(t) * S_raw
    # This breaks the saturation at 1.0 firing rate so recurrent dynamics
    # (W_EE, IP, STDP, MMN) become measurable on top of the thalamic drive.
    thalamic_prob: float = 1.0  # base Poisson firing probability per ms
    tc_tau: float = 200.0        # TC recovery time constant (ms)
    tc_U: float = 0.015            # TC utilisation/depletion per spike

    # --- Synaptic normalisation ---
    sn_target: float = 1.0  # row-sum target for W_EE (paper = 1.0)

    # --- Neuron model (binary | lif) ---
    # LIF is the new default: leaky integrate-and-fire membrane
    # integration with pair-based spike-trace STDP.  Pass
    # ``neuron_type="binary"`` (or use ``decoding_binary`` preset) to
    # restore the original 2009 McCulloch-Pitts dynamics.
    neuron_type: str = "lif"
    tau_m_E: float = 20.0     # Excitatory membrane time constant (ms)
    tau_m_I: float = 10.0     # Inhibitory membrane time constant (ms)
    v_rest: float = 0.0       # Resting potential
    v_reset: float = 0.0      # Hard-reset potential after a spike
    tau_trace: float = 15.0   # LIF pair-STDP trace time constant (ms)

    # --- Timing (dt = 1 ms) ---
    tone_dur: int = 180        # ms per tone
    tone_gap: int = 0          # ms silence between tones within sequence
    seq_gap: int = 1000        # ms silence between sequences
    pre_stim_ms: int = 200     # ms to record before first tone onset
    post_stim_ms: int = 300    # ms to record after last tone offset

    # --- Protocol ---
    n_tones_per_seq: int = 3
    deviant_tone_pos: int = 3  # which position (1/2/3) carries the deviant
    tones: Tuple[str, ...] = ("A", "B", "C", "D", "E")
    # If non-None, replaces the auto-generated word set.  Useful for the
    # `predictive` preset where we want pure single-word ABC training
    # (no roving competition) to demonstrate the predictive mechanism.
    words_override: Optional[Tuple[str, ...]] = None
    n_blocks_per_word: int = 40       # 10 blocks x 3 words = 30 blocks
    n_reps_per_block: int = 15
    warmup_steps: int = 50_000

    # --- Stochasticity ---
    noise_std: float = 0.0          # Gaussian membrane noise (0 = deterministic)

    # --- Ablation ---
    ablate_inhibition: bool = False

    # --- Reproducibility & I/O ---
    seed: int = 42
    output_dir: str = "results/roving"
    plot_dir: str = "plots/roving"

    # == Derived properties ========================================

    @property
    def words(self) -> Tuple[str, ...]:
        """Word types.  By default auto-generated from deviant_tone_pos;
        can be overridden via `words_override` (e.g. for single-word
        predictive training)."""
        if self.words_override is not None:
            return tuple(self.words_override)
        return _make_words(self.deviant_tone_pos)

    @property
    def shared_tones(self) -> Tuple[str, ...]:
        """Tones shared across all words (A, B)."""
        return SHARED_TONES

    @property
    def variable_tones(self) -> Tuple[str, ...]:
        """Tones that vary across words (C, D, E)."""
        return VARIABLE_TONES

    @property
    def deviant_tone_index(self) -> int:
        """0-based index of the deviant tone within the sequence."""
        return self.deviant_tone_pos - 1

    @property
    def tone_slot(self) -> int:
        """Steps per tone position (tone + gap)."""
        return self.tone_dur + self.tone_gap

    @property
    def stim_steps(self) -> int:
        """Steps of stimulus only (e.g. 3x180 + 2x0 = 540)."""
        n = self.n_tones_per_seq
        return n * self.tone_dur + max(0, n - 1) * self.tone_gap

    @property
    def seq_steps(self) -> int:
        """Total recorded steps per sequence (pre + stim + post)."""
        return self.pre_stim_ms + self.stim_steps + self.post_stim_ms

    @property
    def tone_onsets(self) -> Tuple[int, ...]:
        """Step indices of tone onsets within the recorded window.

        Offset by pre_stim_ms so tone 1 starts at index pre_stim_ms.
        """
        return tuple(
            self.pre_stim_ms + i * self.tone_slot
            for i in range(self.n_tones_per_seq)
        )

    @property
    def deviant_window_ms(self) -> Tuple[int, int]:
        """(start, end) of the deviant tone window relative to stim onset."""
        idx = self.deviant_tone_index
        start = idx * self.tone_slot
        end = start + self.tone_dur
        return (start, end)

    @property
    def stim_onset(self) -> int:
        """Index where stimulus begins in the recorded window."""
        return self.pre_stim_ms

    @property
    def stim_offset(self) -> int:
        """Index where stimulus ends in the recorded window."""
        return self.pre_stim_ms + self.stim_steps

    @property
    def n_blocks(self) -> int:
        return len(self.words) * self.n_blocks_per_word

    @property
    def n_total_seqs(self) -> int:
        return self.n_blocks * self.n_reps_per_block

    @property
    def tag(self) -> str:
        parts = [f"NE{self.N_E}"]
        parts.append("std" if self.enable_std else "nostd")
        if self.ablate_inhibition:
            parts.append("noinh")
        parts.append(f"dev{self.deviant_tone_pos}")
        return "_".join(parts)

    @property
    def word_tones_map(self) -> Dict[str, Tuple[str, ...]]:
        """Map each word type to its constituent tones."""
        return {w: tuple(w) for w in self.words}

    def replace(self, **kw) -> "RovingConfig":
        return dataclasses.replace(self, **kw)


# ==================================================================
#  PRESETS
# ==================================================================

def _make(defaults: dict, **overrides) -> RovingConfig:
    """Merge preset defaults with caller overrides (overrides win)."""
    merged = {**defaults, **overrides}
    return RovingConfig(**merged)


def small(**kw) -> RovingConfig:
    """100 excitatory neurons, no STD.  Fast (~2 min)."""
    return _make(dict(
        name="small", N_E=100, N_U=10,
        channels_per_tone=2, projection_density=0.10,
    ), **kw)


def default(**kw) -> RovingConfig:
    """200 excitatory neurons, no STD.  Canonical (~8 min)."""
    return _make(dict(name="default"), **kw)


def large(**kw) -> RovingConfig:
    """800 excitatory neurons, no STD.  Heavy (~40 min)."""
    return _make(dict(
        name="large", N_E=800, N_U=40,
        channels_per_tone=8, projection_density=0.05,
    ), **kw)


def small_std(**kw) -> RovingConfig:
    """100 neurons + multi-timescale STD."""
    return _make(dict(
        name="small_std", N_E=100, N_U=10,
        channels_per_tone=2, projection_density=0.10,
        enable_std=True, eta_stdp=0.001, eta_ip=0.0001,
    ), **kw)


def default_std(**kw) -> RovingConfig:
    """200 neurons + multi-timescale STD."""
    return _make(dict(
        name="default_std",
        enable_std=True, eta_stdp=0.001, eta_ip=0.0001,
    ), **kw)


def large_std(**kw) -> RovingConfig:
    """800 neurons + multi-timescale STD."""
    return _make(dict(
        name="large_std", N_E=800, N_U=40,
        channels_per_tone=8, projection_density=0.05,
        enable_std=True, eta_stdp=0.001, eta_ip=0.0001,
    ), **kw)


def default_noinh(**kw) -> RovingConfig:
    """200 neurons, inhibition ablated at training time."""
    return _make(dict(name="default_noinh", ablate_inhibition=True), **kw)


def default_std_noinh(**kw) -> RovingConfig:
    """200 neurons + STD, inhibition ablated at training time."""
    return _make(dict(
        name="default_std_noinh",
        enable_std=True, eta_stdp=0.001, eta_ip=0.0001,
        ablate_inhibition=True,
    ), **kw)


def decoding_binary(**kw) -> RovingConfig:
    """Legacy binary McCulloch-Pitts decoding preset.

    The original ``decoding`` preset from before LIF was introduced.
    Kept available for backward compatibility and side-by-side
    comparisons with the new LIF default.
    """
    return _make(dict(
        name="decoding_binary",
        neuron_type="binary",
        N_E=200, N_U=20,
        thalamic_prob=1.0,
        tc_tau=200.0,
        tc_U=0.015,
        enable_std=True,
        eta_stdp=0.01,
        projection_density=0.80,
        eta_ip=0.0003,
        warmup_eta_ip=0.001,
        std_U=0.0085,
        lambda_W=30,
        sp_prune_threshold=1e-5,
        noise_std=0.05,
        input_coverage=0.60,
        warmup_steps=50_000,
        n_blocks_per_word=10,
        n_reps_per_block=15,
        deviant_tone_pos=3,
    ), **kw)


def decoding(**kw) -> RovingConfig:
    """Default decoding preset — **LIF** neuron model.

    Optimised for time-resolved MVPA decoding (Rep 1 vs Rep 15) in a
    biologically-plausible leaky integrate-and-fire network with
    pair-based spike-trace STDP.

    Key choices
    -----------
    - ``neuron_type="lif"`` + τ_m_E=20ms / τ_m_I=10ms / τ_trace=15ms.
    - ``H_IP=0.06`` sparse IP target: LIF neurons fire less often
      than binary units at the same drive; without this override
      IP would pin T_E at its floor while chasing an unreachable
      target and destroy adaptation dynamics.
    - ``tone_gap=10`` ms so the membrane memory between tones can be
      observed (0 ms would make successive tones inseparable).
    - ``thalamic_prob=0.6`` + ``tc_U=0.02`` — sustained but depleting
      Poisson thalamic drive that does not saturate the membrane.
    - ``noise_std=0.10`` keeps sparse neurons jittering at baseline.
    - STD ON with mild ``std_U=0.0085``; the slow time-scale drives
      the repetition-suppression signal that produces MMN.

    The binary legacy preset is still available under the name
    ``decoding_binary``.
    """
    return _make(dict(
        name="decoding",
        N_E=120, N_U=20,
        # ---- LIF neuron model ----
        neuron_type="lif",
        tau_m_E=20.0, tau_m_I=10.0,
        v_rest=0.0, v_reset=0.0,
        tau_trace=15.0, #15
        # Sparse IP target matched to what LIF can naturally sustain.
        # Binary default would be 2·N_U/N_E = 0.20, which LIF cannot
        # reach without runaway input — leading to T_E floor clipping
        # and loss of rep-adaptation signal.
        H_IP=0.06,  #0.06
        # ---- Thalamic Poisson + TC depression ----
        thalamic_prob=0.8, #0.6
        tc_tau=80.0,
        tc_U=0.003, #0.0001
        # ---- Plasticity + STD ----
        std_tau = (50.0, 500.0, 5000.0),
        std_weights = (0.1, 0.4, 0.5),

        enable_std=True,
        eta_stdp=0.005,  #0.005
        eta_ip=0.0003, #0.0003
        warmup_eta_ip=0.001,
        std_U=0.0085,  # 0.0085
        lambda_W=20, #30
        sp_prune_threshold=1e-5,
        projection_density=0.80,
        noise_std=0.05,
        input_coverage=0.80,
        # ---- Timing: small gap between tones ----
        tone_dur=180,
        tone_gap=15,
        # ---- Protocol ----
        warmup_steps=50_000,
        n_blocks_per_word=10,
        n_reps_per_block=15,
        deviant_tone_pos=3,
    ), **kw)


def decoding_lif(**kw) -> RovingConfig:
    """Alias of ``decoding`` (LIF is now the default)."""
    return decoding(**kw).replace(name="decoding_lif")


def predictive(**kw) -> RovingConfig:
    """Predictive Pre-Activation -> Suppression via Depression (LIF).

    Reproduces the hand-wired toy 3-population rate model where, after
    learning the ABC sequence, presenting tone A starts to *pre-activate*
    pop B (because A->B is 100% probable), and presenting tone B
    pre-activates pop C — the firing rate of B during the tone-A window
    becomes a measurable, learning-dependent quantity, and similarly for
    pop C during the tone-B window.

    Why single-word ABC (`words_override=("ABC",)`)
    -----------------------------------------------
    The roving paradigm (ABC / ABD / ABE) actively *destroys* the B->C
    synaptic pathway: in ABD/ABE blocks pop C never receives thalamic
    drive, so its only path to firing is recurrent input from B; if any
    such firing happens, the symmetric pair-STDP rule then applies LTD
    to W_EE[C, B] every step that B continues firing.  Compounded over
    thousands of ms across two-thirds of all blocks, this collapses
    W_EE[C, B] to ~zero and the predictive transition vanishes.  For a
    *predictive co-activation* demo we therefore train on a fixed ABC
    word — the roving competition belongs to the oddball/MMN demos.

    Mechanistic recipe
    ------------------
    1. **Long pair-STDP trace** (``tau_trace=300 ms``).  The within-tone
       gap is 0 ms but tone B starts ~180 ms after tone A onset; with
       τ_trace=300 ms the residual trace from tone-A spikes is still
       ~exp(-180/300)=0.55 by the time pop B fires, which is what lets
       the LTP term ``η · x[B] · x_trace[A]`` build W_EE[B, A].

    2. **Modest, asymmetric STDP rate**.  ``eta_stdp=0.01`` is large
       enough to consolidate the A->B->C couplings within a few hundred
       reps, but small enough that the LTD term doesn't shred the
       transitions during long stretches of activity.  Warmup uses an
       even smaller ``warmup_eta_stdp=0.0005`` so that random tone
       sequences during warmup do not drive W_EE to a pathological state.

    3. **Dense recurrence** (``lambda_W=50``).  Each excitatory neuron
       has ~50 incoming E->E edges, so the per-spike contribution from
       a single presynaptic neuron is small (~1/50) and many converging
       presynaptic spikes are needed to drive a postsynaptic spike.
       This produces a clean, linear "co-activation" relationship
       between pop A's instantaneous firing rate and the recurrent
       drive on pop B.

    4. **Higher firing target** (``H_IP=0.10``).  At H_IP=0.05 only ~1
       neuron per ms fires in a 24-neuron pop — too sparse to push the
       postsynaptic LIF membrane above threshold via recurrent drive
       alone.  H_IP=0.10 doubles the per-ms drive density and is what
       makes the predictive co-activation actually visible.

    5. **Slower inhibition** (``tau_m_I=15 ms``).  The inhibitory pool is
       all-to-all and otherwise overwhelms any recurrent E->E predictive
       drive within ~5 ms.  Slowing it down lets predictive activity
       have a brief window before being shut down.

    6. **Mild STD** (``std_U=0.03``).  Strong enough to give a visible
       repetition-suppression curve across the 15 within-block reps, but
       not so strong that it silences any pop.

    7. **Small input coverage** (``input_coverage=0.45``) leaves enough
       "free" neurons for recurrent computation without crowding the
       sensory partitions.

    8. **Scaled SN target** (``sn_target=6.0``).  The original paper
       normalises W_EE rows to sum=1, which means the total recurrent
       drive from ALL active neurons is ≤ 1 × (fraction active) ≈ 0.10.
       This is far too weak for cross-population co-activation to
       overcome the LIF threshold.  sn_target=6 scales up row-sums so
       that the *concentrated* A->B pathway (which STDP grows to 50-60%
       of the row) delivers enough excitation to generate visible onset
       bursts in pop B during tone A.

    The predictive co-activation manifests as a **transient onset burst**
    in the first ~20 ms of each tone window.  Pop C fires at ~0.07 in
    the first 20 ms of tone B (compared to ~0.85 on-tone), and this
    burst approximately doubles from early to late blocks (×2 growth).
    Inhibition rapidly quenches the recurrent burst after ~20 ms.

    Verify with the debug & plotting scripts::

        python -m task.roving.debug_coactivation results/.../<NPZ>
        python -m task.roving.plot_predictive results/.../<NPZ>
    """
    return _make(dict(
        name="predictive",
        N_E=200, N_U=20,
        channels_per_tone=4,
        # ---- LIF ----
        neuron_type="lif",
        tau_m_E=20.0, tau_m_I=15.0,
        v_rest=0.0, v_reset=0.0,
        tau_trace=300.0,
        H_IP=0.10,
        # ---- Thalamus: strong, mildly depressing ----
        thalamic_prob=0.85,
        tc_tau=400.0,
        tc_U=0.010,
        # ---- Plasticity ----
        eta_stdp=0.010,
        warmup_eta_stdp=0.0005,
        eta_ip=0.0001,
        warmup_eta_ip=0.002,
        # ---- STD: mild ----
        enable_std=True,
        std_tau=(150.0, 1000.0),
        std_weights=(0.6, 0.4),
        std_U=0.03,
        # ---- Network ----
        lambda_W=50,
        sn_target=6.0,    # scale up recurrent drive so predictive
                          # co-activation can cross the LIF threshold
        sp_enable=True,
        sp_interval=2000,
        sp_prune_threshold=1e-5,
        projection_density=0.80,
        noise_std=0.015,
        input_coverage=0.45,
        # ---- Timing ----
        tone_dur=180,
        tone_gap=10,
        # ---- Protocol: PURE SINGLE-WORD ABC TRAINING ----
        # The roving paradigm destroys B->C via cross-block LTD; for a
        # predictive *co-activation* demo we train on a single fixed
        # word, with many blocks of 15 reps each.
        words_override=("ABC",),
        warmup_steps=15_000,
        n_blocks_per_word=30,
        n_reps_per_block=15,
        deviant_tone_pos=3,
    ), **kw)


def decoding_sustained(**kw) -> RovingConfig:
    """Optimised for sustained reverberation of the prediction error.

    Increases recurrent capacity and reduces synaptic fatigue to stretch
    the transient 'needle' decoding peak into a sustained 'plateau'.

    Key changes from 'decoding':
    - lambda_W = 30: Allows much stronger recurrent loops.
    - std_U = 0.015: Slower synaptic depletion (less fatigue).
    - sp_prune_threshold = 1e-5: Denser network, more delay lines.
    """
    return _make(dict(
        name="decoding_sustained",
        N_E=200, N_U=20,
        enable_std=True,
        eta_stdp=0.001,
        eta_ip=0.0001,  # 10x slower: prevents baseline drift
        warmup_eta_ip=0.001,  # fast IP during warmup
        std_U=0.015,  # Mild fatigue -> sustained firing
        lambda_W=30,  # Stronger maximum recurrent weights
        sp_prune_threshold=1e-5,  # Less pruning -> denser connectivity
        noise_std=0.0,  # deterministic; noise added post-hoc
        input_coverage=0.60,  # 60% covered, 40% free neurons
        warmup_steps=50_000,
        n_blocks_per_word=10,  # 30 blocks x 15 reps = 450 sequences
        n_reps_per_block=15,
        deviant_tone_pos=3,  # deviant at position 3
    ), **kw)

# == Registry =====================================================

PRESETS: Dict[str, callable] = {
    "small":             small,
    "default":           default,
    "large":             large,
    "small_std":         small_std,
    "default_std":       default_std,
    "large_std":         large_std,
    "default_noinh":     default_noinh,
    "default_std_noinh": default_std_noinh,
    "decoding":          decoding,
    "decoding_lif":      decoding_lif,
    "decoding_binary":   decoding_binary,
    "predictive":        predictive,
}


def get_preset(name: str, **overrides) -> RovingConfig:
    """Look up a preset by name, with optional parameter overrides."""
    if name not in PRESETS:
        avail = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{name}'.  Available: {avail}")
    return PRESETS[name](**overrides)


def list_presets() -> None:
    """Print a summary table of all registered presets."""
    print(f"\n  {'Preset':<22} {'N_E':>5} {'STD':>4} {'Inh':>4} "
          f"{'DevPos':>6} {'Words':<16} {'Blocks':>6} {'Reps':>5}")
    print("  " + "\u2500" * 70)
    for name, fn in PRESETS.items():
        c = fn()
        print(f"  {name:<22} {c.N_E:>5} "
              f"{'yes' if c.enable_std else 'no':>4} "
              f"{'no' if c.ablate_inhibition else 'yes':>4} "
              f"{c.deviant_tone_pos:>6} "
              f"{'/'.join(c.words):<16} "
              f"{c.n_blocks:>6} {c.n_reps_per_block:>5}")
    print()
