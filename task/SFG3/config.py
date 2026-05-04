"""
task/SFG3/config.py
===================
Configuration for the Baphy-faithful Stochastic Figure-Ground (SFG)
experiment.

Paradigm (Lu et al., 2025, iScience)
------------------------------------
37 log-spaced frequency channels covering 3 octaves around 1600 Hz
(800 → 6400 Hz at 12 semitones / octave; k = -12..+24).

Each pip is a 50-ms ON state in one channel.

Tone cloud (per channel, independently)
    • mean rate = 4 Hz
    • placement: in each non-overlapping 2-s window, draw 8 onsets
      from the 50-ms slot grid (40 slots) without replacement → guarantees
      ≥ 50-ms inter-onset spacing
    • jitter ± 25 ms uniform
    • 6 s generated, first 5 s kept (border-overlapping pips dropped)

Figure (synchronous chord, frozen channels)
    • numFigTones ∈ {4, 6, 8, 10} channels (frozen across session)
    • shared chord onsets at mean 4 Hz with min-50-ms spacing and ±25-ms
      jitter, FORCED to include t=0 ms and t=4950 ms
    • cloud pips co-located within ±50 ms of any figure onset are dropped
      (to keep the per-time stimulus envelope flat)

Trial structure (16 s total)
    [ 0.5 s silence ]
    [ 5.0 s pure cloud  (pre)    ]
    [ 5.0 s cloud + figure       ]
    [ 5.0 s pure cloud  (post)   ]
    [ 0.5 s silence ]
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# ==================================================================
#  CONSTANTS (Baphy / paper-faithful — should not be edited casually)
# ==================================================================

# Frequency grid
N_CHANNELS_DEFAULT  = 37
CENTER_FREQ_HZ      = 1600.0
OCTAVE_LO           = -1
OCTAVE_HI           = +2
STEPS_PER_OCT       = 12        # 12 semitones per octave

# Tone primitives
TONE_DUR_MS         = 50
TONE_RATE_HZ        = 4.0       # mean pips/s per channel
MIN_ONSET_GAP_MS    = 50        # min spacing within a channel (pre-jitter)
ONSET_JITTER_MS     = 25        # ± uniform jitter
CLOUD_WINDOW_MS     = 2000      # placement window for slot sampling
CLOUD_GEN_DUR_MS    = 6000      # generate 6 s, keep first 5 s

# Trial structure (16 s)
PRE_SILENCE_MS      = 500
PRE_CLOUD_MS        = 5000
FIGURE_MS           = 5000
POST_CLOUD_MS       = 5000
POST_SILENCE_MS     = 500
TRIAL_MS            = (PRE_SILENCE_MS + PRE_CLOUD_MS + FIGURE_MS
                       + POST_CLOUD_MS + POST_SILENCE_MS)  # 16000

# Figure (Baphy-frozen channel indices, 0-indexed; from Tar_figTones - 1)
# Original Baphy 1-indexed: [17 36 24 10 28 3 22 5 33 14]
FIG_CHANNELS_10_DEFAULT     = (16, 35, 23, 9, 27, 2, 21, 4, 32, 13)
FIGURE_FORCE_FIRST_ONSET_MS = 0
FIGURE_FORCE_LAST_ONSET_MS  = 4950

N_FIG_TONES_OPTS_DEFAULT    = (4, 6, 8, 10)


# ==================================================================
#  CONFIGURATION DATACLASS
# ==================================================================

@dataclass(frozen=True)
class SFGConfig:
    """Complete, immutable configuration for one SFG3 session."""

    # ── Identity ──
    name: str = "default"

    # ── Network ──
    N_E: int = 1000
    N_U: int = 74                       # 37 channels x 2 input neurons each
    lambda_W: int = 20
    sp_enable: bool = True
    sp_interval: int = 2000
    sp_prune_threshold: float = 1e-5

    # ── Plasticity ──
    eta_stdp: float = 1e-5
    eta_ip:   float = 0.0               # disabled during experiment by default
    warmup_eta_ip:   float = 0.001
    warmup_eta_stdp: Optional[float] = None
    H_IP: Optional[float] = None        # None → 2*N_U/N_E

    # ── Short-Term Depression ──
    enable_std: bool = True
    std_tau:     Tuple[float, ...] = (50.0, 500.0, 5000.0)
    std_weights: Tuple[float, ...] = (0.2, 0.6, 0.2)
    std_U:    float = 0.001
    std_dt:   float = 1.0

    # ── Input encoding (cortical sub-populations) ──
    n_channels:         int   = N_CHANNELS_DEFAULT       # 37
    channels_per_tone:  int   = 2                        # input neurons / channel
    projection_density: float = 0.50
    input_coverage:     float = 0.80                     # frac of N_E in tonotopic map
    neighbor_overlap:   float = 0.0                      # 0 = strict tonotopy

    # ── Thalamocortical input dynamics ──
    thalamic_prob: float = 0.50
    tc_tau:        float = 50.0
    tc_U:          float = 0.03

    # ── Synaptic normalisation ──
    sn_target: float = 1.0

    # ── Inhibition strength ──
    # Multiplicative gain applied to W_EI after SORN initialisation.
    # >1.0 → stronger inhibition (E neurons more strongly silenced by I).
    # <1.0 → weaker inhibition.  1.0 = paper default.
    inhibition_gain: float = 1.0

    # ── Neuron model ──
    neuron_type: str = "lif"
    tau_m_E: float = 20.0
    tau_m_I: float = 10.0
    v_rest:  float = 0.0
    v_reset: float = 0.0
    tau_trace: float = 15.0

    # ── Stimulus (Baphy-faithful) ──
    fig_channels_10: Tuple[int, ...] = FIG_CHANNELS_10_DEFAULT
    n_fig_tones_opts: Tuple[int, ...] = N_FIG_TONES_OPTS_DEFAULT
    # Mode for selecting numFigTones across trials:
    #   "interleave" → cycle through n_fig_tones_opts (default)
    #   "fixed"      → use only the first entry of n_fig_tones_opts
    fig_size_mode: str = "interleave"

    # ── Protocol ──
    n_trials: int = 16                  # number of 16-s trials
    warmup_steps: int = 50_000

    # ── Stochasticity ──
    noise_std: float = 0.05

    # ── Reproducibility & I/O ──
    seed: int = 42
    output_dir: str = "results/SFG3"

    # == Derived properties ============================================

    @property
    def channel_names(self) -> Tuple[str, ...]:
        """ch1, ch2, …, ch37."""
        return tuple(f"ch{i+1}" for i in range(self.n_channels))

    @property
    def trial_ms(self) -> int:
        return TRIAL_MS

    @property
    def total_ms(self) -> int:
        return self.n_trials * TRIAL_MS

    @property
    def tag(self) -> str:
        return f"NE{self.N_E}_C{self.n_channels}_T{self.n_trials}"

    def replace(self, **kw) -> "SFGConfig":
        return dataclasses.replace(self, **kw)

    def __post_init__(self):
        if self.n_channels < max(self.fig_channels_10) + 1:
            raise ValueError(
                f"fig_channels_10 max index {max(self.fig_channels_10)} "
                f"≥ n_channels {self.n_channels}.")
        if self.fig_size_mode not in {"interleave", "fixed"}:
            raise ValueError(
                f"fig_size_mode must be 'interleave' or 'fixed', "
                f"got {self.fig_size_mode!r}.")
        if self.N_U < self.n_channels * self.channels_per_tone:
            raise ValueError(
                f"N_U={self.N_U} < n_channels*channels_per_tone="
                f"{self.n_channels * self.channels_per_tone}.")


# ==================================================================
#  PRESETS
# ==================================================================

def _make(defaults: dict, **overrides) -> SFGConfig:
    return SFGConfig(**{**defaults, **overrides})


def default(**kw) -> SFGConfig:
    """Default Baphy-faithful 37-channel SFG."""
    return _make(dict(name="default"), **kw)


def short(**kw) -> SFGConfig:
    """Quick 4-trial debug session."""
    return _make(dict(name="short", n_trials=4, warmup_steps=20_000), **kw)


def long(**kw) -> SFGConfig:
    """Longer 32-trial session (reproducible group structure)."""
    return _make(dict(name="long", n_trials=32), **kw)


# Simplified figure-channel set for the 15-channel preset.
# Frozen 0-indexed channels, well-spread across the 15-channel grid.
FIG_CHANNELS_SIMPLE = (12, 7, 2, 9, 4, 14, 0, 11, 6, 13)


def simple(**kw) -> SFGConfig:
    """Simplified 15-channel SFG with a *fixed* 4-tone figure chord.

    Designed for clean, interpretable plots AND enough trials for the
    network to actually learn the figure structure:
      • 15 channels (instead of 37) — fewer rows in the heatmap
      • fixed numFigTones = 4 — only one trial type (single column)
      • 32 trials × 16 s ≈ 8.5-min session — gives plasticity time to act
      • smaller network (N_E=500) — faster warmup + plot
    """
    overrides = dict(
        name="simple",
        n_channels=15,
        N_U=30,                                 # 15 × 2
        N_E=500,
        fig_channels_10=FIG_CHANNELS_SIMPLE,
        n_fig_tones_opts=(4,),
        fig_size_mode="fixed",
        n_trials=32,
        warmup_steps=30_000,
    )
    overrides.update(kw)
    return _make(overrides)


PRESETS: Dict[str, callable] = {
    "default": default,
    "short":   short,
    "long":    long,
    "simple":  simple,
}


def get_preset(name: str, **overrides) -> SFGConfig:
    if name not in PRESETS:
        avail = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset {name!r}.  Available: {avail}")
    return PRESETS[name](**overrides)
