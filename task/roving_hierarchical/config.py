"""
task/roving_hierarchical/config.py
===================================
Preset configurations for the Roving Oddball experiment using the
hierarchical auditory cortex model (A1 + PEG).

Paradigm
--------
Identical to the single-area roving oddball:
  Blocks of 15 consecutive repetitions of a 3-tone sequence (ABC, ABD, ABE).
  Tone duration 180 ms, no inter-tone gap, 1 s inter-sequence gap.
  Plasticity remains ON throughout (both areas are always learning).

The key difference is that neural activity is now recorded from *two*
cortical areas (A1 and PEG), enabling analysis of how prediction error
and prediction signals evolve across repetitions in a hierarchical
predictive coding framework.

Preset matrix
-------------
  +---------------+------------------+------------------+
  |               | no STD           | with STD         |
  +---------------+------------------+------------------+
  | standard      | default          | default_std      |
  | small (fast)  | small            | small_std        |
  | large         | large            | large_std        |
  | no backward   | default_noback   | --               |
  | no A1 inh     | default_noinh_a1 | --               |
  +---------------+------------------+------------------+
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from model.hierarchical_config import AreaParams, HierarchicalConfig


# ══════════════════════════════════════════════════════════════════
#  CONFIGURATION DATACLASS
# ══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class RovingHierarchicalConfig:
    """Complete, immutable configuration for one hierarchical roving run."""

    # --- Identity ---
    name: str = "default"

    # --- Model architecture ---
    model_cfg: HierarchicalConfig = HierarchicalConfig()

    # --- Timing (dt = 1 ms) ---
    tone_dur: int = 180        # ms per tone
    tone_gap: int = 0          # ms silence between tones within sequence
    seq_gap: int = 1000        # ms silence between sequences
    pre_stim_ms: int = 200     # ms to record before first tone onset
    post_stim_ms: int = 300    # ms to record after last tone offset

    # --- Protocol ---
    n_tones_per_seq: int = 3
    words: Tuple[str, ...] = ("ABC", "ABD", "ABE")
    tones: Tuple[str, ...] = ("A", "B", "C", "D", "E")
    n_blocks_per_word: int = 10       # 10 blocks × 3 words = 30 blocks
    n_reps_per_block: int = 15
    warmup_steps: int = 50_000

    # --- Ablation ---
    ablate_backward: bool = False
    ablate_a1_inhibition: bool = False
    ablate_peg_inhibition: bool = False

    # --- Reproducibility & I/O ---
    seed: int = 42
    output_dir: str = "results/roving_hierarchical"
    plot_dir: str = "plots/roving_hierarchical"

    # ── Derived properties ────────────────────────────────────

    @property
    def tone_slot(self) -> int:
        return self.tone_dur + self.tone_gap

    @property
    def stim_steps(self) -> int:
        n = self.n_tones_per_seq
        return n * self.tone_dur + max(0, n - 1) * self.tone_gap

    @property
    def seq_steps(self) -> int:
        return self.pre_stim_ms + self.stim_steps + self.post_stim_ms

    @property
    def tone_onsets(self) -> Tuple[int, ...]:
        return tuple(
            self.pre_stim_ms + i * self.tone_slot
            for i in range(self.n_tones_per_seq)
        )

    @property
    def stim_onset(self) -> int:
        return self.pre_stim_ms

    @property
    def stim_offset(self) -> int:
        return self.pre_stim_ms + self.stim_steps

    @property
    def n_blocks(self) -> int:
        return len(self.words) * self.n_blocks_per_word

    @property
    def n_total_seqs(self) -> int:
        return self.n_blocks * self.n_reps_per_block

    @property
    def tag(self) -> str:
        a1 = self.model_cfg.a1
        parts = [f"A1_{a1.N_E}E{a1.N_I}I"]
        parts.append("std" if a1.enable_std else "nostd")
        if self.ablate_backward:
            parts.append("noback")
        if self.ablate_a1_inhibition:
            parts.append("noinh_a1")
        if self.ablate_peg_inhibition:
            parts.append("noinh_peg")
        return "_".join(parts)

    @property
    def word_tones_map(self) -> Dict[str, Tuple[str, ...]]:
        return {w: tuple(w) for w in self.words}

    def replace(self, **kw) -> "RovingHierarchicalConfig":
        return dataclasses.replace(self, **kw)


# ══════════════════════════════════════════════════════════════════
#  PRESETS
# ══════════════════════════════════════════════════════════════════

def _make(defaults: dict, **overrides) -> RovingHierarchicalConfig:
    merged = {**defaults, **overrides}
    return RovingHierarchicalConfig(**merged)


def default(**kw) -> RovingHierarchicalConfig:
    """A1 (200E+100I) → PEG (200E+40I), no STD.  Canonical."""
    mcfg = HierarchicalConfig(name="default")
    return _make(dict(name="default", model_cfg=mcfg), **kw)


def default_std(**kw) -> RovingHierarchicalConfig:
    """A1 (200E+100I) → PEG (200E+40I), with multi-timescale STD."""
    a1 = AreaParams(N_E=200, N_I=100, enable_std=True,
                    eta_stdp=0.0008, eta_ip=0.0015)
    peg = AreaParams(N_E=200, N_I=40, enable_std=True,
                     eta_stdp=0.0008, eta_ip=0.0015)
    mcfg = HierarchicalConfig(name="default_std", a1=a1, peg=peg)
    return _make(dict(name="default_std", model_cfg=mcfg), **kw)


def small(**kw) -> RovingHierarchicalConfig:
    """Small model for fast prototyping.  ~3 min."""
    a1 = AreaParams(N_E=100, N_I=50, lambda_W=8)
    peg = AreaParams(N_E=100, N_I=20, lambda_W=8)
    mcfg = HierarchicalConfig(name="small", a1=a1, peg=peg,
                              neurons_per_tone=20)
    return _make(dict(name="small", model_cfg=mcfg), **kw)


def small_std(**kw) -> RovingHierarchicalConfig:
    """Small model with STD."""
    a1 = AreaParams(N_E=100, N_I=50, lambda_W=8, enable_std=True,
                    eta_stdp=0.0008, eta_ip=0.0015)
    peg = AreaParams(N_E=100, N_I=20, lambda_W=8, enable_std=True,
                     eta_stdp=0.0008, eta_ip=0.0015)
    mcfg = HierarchicalConfig(name="small_std", a1=a1, peg=peg,
                              neurons_per_tone=20)
    return _make(dict(name="small_std", model_cfg=mcfg), **kw)


def large(**kw) -> RovingHierarchicalConfig:
    """Large model: A1 (400E+200I) → PEG (400E+80I).  Heavy."""
    a1 = AreaParams(N_E=400, N_I=200, lambda_W=12)
    peg = AreaParams(N_E=400, N_I=80, lambda_W=12)
    mcfg = HierarchicalConfig(name="large", a1=a1, peg=peg,
                              neurons_per_tone=60)
    return _make(dict(name="large", model_cfg=mcfg), **kw)


def large_std(**kw) -> RovingHierarchicalConfig:
    """Large model with STD."""
    a1 = AreaParams(N_E=400, N_I=200, lambda_W=12, enable_std=True,
                    eta_stdp=0.0008, eta_ip=0.0015)
    peg = AreaParams(N_E=400, N_I=80, lambda_W=12, enable_std=True,
                     eta_stdp=0.0008, eta_ip=0.0015)
    mcfg = HierarchicalConfig(name="large_std", a1=a1, peg=peg,
                              neurons_per_tone=60)
    return _make(dict(name="large_std", model_cfg=mcfg), **kw)


def default_noback(**kw) -> RovingHierarchicalConfig:
    """Default model with PEG→A1 backward connections ablated."""
    mcfg = HierarchicalConfig(name="default_noback")
    return _make(dict(name="default_noback", model_cfg=mcfg,
                      ablate_backward=True), **kw)


def default_noinh_a1(**kw) -> RovingHierarchicalConfig:
    """Default model with A1 inhibition ablated."""
    mcfg = HierarchicalConfig(name="default_noinh_a1")
    return _make(dict(name="default_noinh_a1", model_cfg=mcfg,
                      ablate_a1_inhibition=True), **kw)


# ── Registry ─────────────────────────────────────────────────

PRESETS: Dict[str, callable] = {
    "default":           default,
    "default_std":       default_std,
    "small":             small,
    "small_std":         small_std,
    "large":             large,
    "large_std":         large_std,
    "default_noback":    default_noback,
    "default_noinh_a1":  default_noinh_a1,
}


def get_preset(name: str, **overrides) -> RovingHierarchicalConfig:
    if name not in PRESETS:
        avail = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{name}'.  Available: {avail}")
    return PRESETS[name](**overrides)


def list_presets() -> None:
    print(f"\n  {'Preset':<22} {'A1':>10} {'PEG':>10} {'STD':>4} "
          f"{'Back':>5} {'Blocks':>6} {'Reps':>5} {'SeqLen':>6}")
    print("  " + "\u2500" * 70)
    for name, fn in PRESETS.items():
        c = fn()
        a1 = c.model_cfg.a1
        peg = c.model_cfg.peg
        print(f"  {name:<22} "
              f"{a1.N_E}E+{a1.N_I}I{' ':>{6-len(str(a1.N_E))-len(str(a1.N_I))}} "
              f"{peg.N_E}E+{peg.N_I}I{' ':>{6-len(str(peg.N_E))-len(str(peg.N_I))}} "
              f"{'yes' if a1.enable_std else 'no':>4} "
              f"{'no' if c.ablate_backward else 'yes':>5} "
              f"{c.n_blocks:>6} {c.n_reps_per_block:>5} "
              f"{c.seq_steps:>6}")
    print()
