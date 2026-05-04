"""
task/local_global/config.py
============================
Preset configurations for the Local-Global Oddball experiment.

Each preset is a frozen snapshot of *every* parameter the experiment and
analysis pipelines need.  The task runner and analysis script accept a
single ``--preset`` flag; all downstream code reads from the resolved
``LocalGlobalConfig`` instance.

Preset matrix
-------------
  +---------------+--------+--------+--------+
  |               | N_E=100| N_E=200| N_E=800|
  +---------------+--------+--------+--------+
  | no STD        | small  | default| large  |
  | with STD      | small  | default| large  |
  |               | _std   | _std   | _std   |
  | no inhibition | --     | default| --     |
  |               |        | _noinh |        |
  | STD + no inh  | --     | default| --     |
  |               |        |_std_   |        |
  |               |        | noinh  |        |
  +---------------+--------+--------+--------+

STD calibration philosophy
--------------------------
We use *mild* utilisation (U = 0.05) so that short-term depression
introduces history-dependent gain modulation without quenching the
network.  The three time-scales (fast ≈ tone, medium ≈ sequence,
slow ≈ inter-sequence) tile the relevant temporal hierarchy of the
task.  Learning rates are nudged to compensate for the reduced
effective drive: eta_ip is slightly raised (faster threshold
adaptation) while eta_stdp is slightly lowered (avoid runaway
potentiation under reduced recurrent drive).

No-inhibition presets
---------------------
The ``ablate_inhibition`` flag zeros W_EI and W_IE *after* network
construction (SornParams still requires N_I >= 1).  This lets the
network train entirely without lateral inhibition, testing the
hypothesis that inhibitory shaping is necessary for local-global
context encoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# ══════════════════════════════════════════════════════════════════
#  CONFIGURATION DATACLASS
# ══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class LocalGlobalConfig:
    """Complete configuration for one local-global oddball run."""

    # --- Identity ---
    name: str = "default"

    # --- Network ---
    N_E: int = 200
    N_U: int = 20
    lambda_W: int = 10
    sp_enable: bool = True
    sp_interval: int = 2000

    # --- Plasticity ---
    eta_stdp: float = 0.001
    eta_ip: float = 0.001

    # --- Short-Term Depression ---
    enable_std: bool = False
    std_tau: Tuple[float, ...] = (50.0, 500.0, 5000.0)
    std_weights: Tuple[float, ...] = (0.5, 0.3, 0.2)
    std_U: float = 0.05
    std_dt: float = 1.0

    # --- Input encoding ---
    channels_per_tone: int = 3
    projection_density: float = 0.05

    # --- Timing (ms, 1 step = 1 ms) ---
    tone_dur: int = 50
    tone_gap: int = 100
    seq_gap: int = 2850
    n_tones: int = 5

    # --- Protocol ---
    n_hab: int = 20
    n_test: int = 250
    frac_std: float = 0.80
    warmup_steps: int = 50_000

    # --- Inhibition ablation (train-time) ---
    ablate_inhibition: bool = False

    # --- Learning dynamics recording ---
    record_dynamics: bool = True
    dynamics_interval: int = 5000

    # --- Reproducibility ---
    seed: int = 42

    # --- Output ---
    output_dir: str = "results/local_global"
    plot_dir: str = "plots/local_global"

    # ── derived (computed, not settable) ──────────────────────

    @property
    def tone_slot(self) -> int:
        """Duration of one tone + following gap (steps)."""
        return self.tone_dur + self.tone_gap  # 150

    @property
    def seq_steps(self) -> int:
        """Total duration of one 5-tone sequence (steps)."""
        return (self.n_tones * self.tone_dur
                + (self.n_tones - 1) * self.tone_gap)  # 650

    @property
    def tone_onsets(self) -> list[int]:
        """Step indices of each tone onset within a sequence."""
        return [i * self.tone_slot for i in range(self.n_tones)]

    @property
    def tag(self) -> str:
        """Short string for file naming."""
        parts = [f"NE{self.N_E}"]
        parts.append("std" if self.enable_std else "nostd")
        if self.ablate_inhibition:
            parts.append("noinh")
        return "_".join(parts)


# ══════════════════════════════════════════════════════════════════
#  PRESETS
# ══════════════════════════════════════════════════════════════════

def _base_std_overrides(N_E: int) -> dict:
    """
    STD-specific parameter adjustments.

    Rationale
    ---------
    * U = 0.05  — mild utilisation keeps the network near the edge of
      chaos.  At U = 0.1 (the sorn default) repeated identical tones
      can push population activity below the IP target, collapsing
      dynamics.  U = 0.05 still produces robust repetition suppression
      at the 5th tone while preserving recurrent reverberation.

    * tau = (50, 500, 5000) ms — the three scales tile the temporal
      hierarchy:  fast (within-tone transient), medium (within-sequence
      adaptation), slow (across-sequence history / global context).

    * eta_ip  +50 %  — compensates for the reduced effective excitatory
      drive so that thresholds track the lower mean input.
    * eta_stdp  ×0.8  — slightly lower to prevent runaway potentiation
      under the weaker recurrent drive.
    """
    return dict(
        enable_std=True,
        std_tau=(50.0, 500.0, 5000.0),
        std_weights=(0.5, 0.3, 0.2),
        std_U=0.05,
        std_dt=1.0,
        eta_stdp=0.0008,
        eta_ip=0.0015,
    )


def _nu_for(N_E: int) -> int:
    """Input-population size: ~10 % of N_E, lower-bounded at 10."""
    return max(10, int(0.10 * N_E))


# ── No-STD presets ────────────────────────────────────────────────

def small() -> LocalGlobalConfig:
    """100 excitatory neurons, no STD.  Fast sanity check (~1 min)."""
    return LocalGlobalConfig(
        name="small",
        N_E=100,
        N_U=_nu_for(100),
        warmup_steps=30_000,
    )


def default() -> LocalGlobalConfig:
    """200 excitatory neurons, no STD.  Balanced default (~5 min)."""
    return LocalGlobalConfig(
        name="default",
        N_E=200,
        N_U=_nu_for(200),
    )


def large() -> LocalGlobalConfig:
    """800 excitatory neurons, no STD.  Publication-grade (~30 min)."""
    return LocalGlobalConfig(
        name="large",
        N_E=800,
        N_U=_nu_for(800),
        warmup_steps=80_000,
    )


# ── With-STD presets ──────────────────────────────────────────────

def small_std() -> LocalGlobalConfig:
    """100 excitatory neurons, with STD.  Fast check (~1.5 min)."""
    return LocalGlobalConfig(
        name="small_std",
        N_E=100,
        N_U=_nu_for(100),
        warmup_steps=30_000,
        **_base_std_overrides(100),
    )


def default_std() -> LocalGlobalConfig:
    """200 excitatory neurons, with STD.  Balanced default (~7 min)."""
    return LocalGlobalConfig(
        name="default_std",
        N_E=200,
        N_U=_nu_for(200),
        **_base_std_overrides(200),
    )


def large_std() -> LocalGlobalConfig:
    """800 excitatory neurons, with STD.  Publication-grade (~40 min)."""
    return LocalGlobalConfig(
        name="large_std",
        N_E=800,
        N_U=_nu_for(800),
        warmup_steps=80_000,
        **_base_std_overrides(800),
    )


# ── No-inhibition presets (train from scratch without I→E shunt) ──

def default_noinh() -> LocalGlobalConfig:
    """200 neurons, no STD, inhibition ablated from the start."""
    return LocalGlobalConfig(
        name="default_noinh",
        N_E=200,
        N_U=_nu_for(200),
        ablate_inhibition=True,
    )


def default_std_noinh() -> LocalGlobalConfig:
    """200 neurons, with STD, inhibition ablated from the start."""
    return LocalGlobalConfig(
        name="default_std_noinh",
        N_E=200,
        N_U=_nu_for(200),
        ablate_inhibition=True,
        **_base_std_overrides(200),
    )


# ══════════════════════════════════════════════════════════════════
#  REGISTRY
# ══════════════════════════════════════════════════════════════════

PRESETS: Dict[str, callable] = {
    "small":             small,
    "default":           default,
    "large":             large,
    "small_std":         small_std,
    "default_std":       default_std,
    "large_std":         large_std,
    "default_noinh":     default_noinh,
    "default_std_noinh": default_std_noinh,
}


def get_preset(name: str) -> LocalGlobalConfig:
    """Look up a preset by name.  Raises KeyError on miss."""
    if name not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise KeyError(f"Unknown preset '{name}'.  Choose from: {valid}")
    return PRESETS[name]()


def list_presets() -> None:
    """Print all available presets with a one-line summary."""
    print("\nAvailable presets:")
    print(f"  {'Name':<20} {'N_E':>5} {'STD':>5} {'Inh':>5} {'eta_stdp':>10} "
          f"{'eta_ip':>10} {'std_U':>8} {'warmup':>10}")
    print(f"  {'-'*80}")
    for name, fn in sorted(PRESETS.items()):
        c = fn()
        std_str = "ON" if c.enable_std else "---"
        inh_str = "OFF" if c.ablate_inhibition else "ON"
        u_str = f"{c.std_U:.3f}" if c.enable_std else "---"
        print(f"  {name:<20} {c.N_E:>5} {std_str:>5} {inh_str:>5} "
              f"{c.eta_stdp:>10.4f} {c.eta_ip:>10.4f} {u_str:>8} "
              f"{c.warmup_steps:>10,}")
    print()
