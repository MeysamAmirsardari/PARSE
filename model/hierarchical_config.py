"""
model.hierarchical_config — Configuration for hierarchical auditory cortex.
============================================================================

Defines the parameter space for a two-area tonotopic auditory cortex model
consisting of primary auditory cortex (A1) and posterior ectosylvian gyrus
(PEG), connected via feedforward prediction-error and feedback prediction
pathways.

Architecture overview
---------------------
  Thalamic input (tonotopic, 40 neurons/tone)
       │
       ▼
  ┌─────────────────────────────┐
  │  A1 (primary auditory)      │
  │  200 E  +  100 I  + input   │
  │  Full SORN plasticity       │
  └─────────┬───────────────────┘
            │  forward (1-to-1, prediction error)
            ▼
  ┌─────────────────────────────┐
  │  PEG (secondary)            │
  │  200 E  +  40 I             │
  │  SORN plasticity            │
  └─────────┬───────────────────┘
            │  backward (learned, prediction)
            ▼
       back to A1

References
----------
Predictive coding: Rao & Ballard (1999), Friston (2005).
SORN: Lazar, Pipa & Triesch (2009).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class AreaParams:
    """Parameters for a single cortical area (A1 or PEG)."""

    N_E: int = 200
    N_I: int = 100
    lambda_W: int = 10
    T_E_max: float = 0.5
    T_I_max: float = 1.0

    # Plasticity rates
    eta_stdp: float = 0.001
    eta_ip: float = 0.001
    H_IP: Optional[float] = None   # None → 2 * N_input / N_E

    # Structural plasticity
    sp_enable: bool = True
    sp_interval: int = 2000
    sp_prune_threshold: float = 1e-4

    # Short-term depression
    enable_std: bool = False
    std_tau: Tuple[float, ...] = (50.0, 500.0, 5000.0)
    std_weights: Tuple[float, ...] = (0.5, 0.3, 0.2)
    std_U: float = 0.05
    std_dt: float = 1.0


@dataclass(frozen=True)
class HierarchicalConfig:
    """Complete configuration for the hierarchical auditory cortex model.

    Attributes
    ----------
    name : str
        Identifier for this configuration.
    tones : tuple of str
        Tone labels used in the experiment (e.g. A–E for roving oddball).
    neurons_per_tone : int
        Number of tonotopic input neurons dedicated to each tone.
        Total input layer size = len(tones) * neurons_per_tone.
    input_projection_density : float
        Connection probability from each input neuron to A1 excitatory
        neurons.  Controls the sparsity of thalamocortical projections.
    a1 : AreaParams
        Parameters for primary auditory cortex (A1).
    peg : AreaParams
        Parameters for posterior ectosylvian gyrus (PEG).
    forward_weight_init : float
        Initial weight for the one-to-one A1→PEG feedforward connections.
        These carry prediction errors from A1 to PEG.
    backward_density : float
        Connection probability for PEG→A1 feedback projections.
        These carry top-down predictions from PEG back to A1.
    backward_weight_init : float
        Initial weight for PEG→A1 feedback connections.
    backward_eta_stdp : float
        STDP learning rate for the backward (PEG→A1) connections.
        Separate from within-area STDP to allow independent tuning
        of hierarchical learning dynamics.
    ffi_boost : float
        Feedforward inhibition strength applied during input drive.
    seed : int
        Master random seed for reproducibility.
    output_dir : str
        Directory for saving results.
    plot_dir : str
        Directory for saving figures.
    """

    name: str = "default"

    # --- Tonotopic input layer ---
    tones: Tuple[str, ...] = ("A", "B", "C", "D", "E")
    neurons_per_tone: int = 40
    input_projection_density: float = 0.15

    # --- Cortical areas ---
    a1: AreaParams = AreaParams(N_E=200, N_I=100)
    peg: AreaParams = AreaParams(N_E=200, N_I=40)

    # --- Inter-area connections ---
    forward_weight_init: float = 0.3
    backward_density: float = 0.1
    backward_weight_init: float = 0.1
    backward_eta_stdp: float = 0.0005

    # --- Dynamics ---
    ffi_boost: float = 0.0

    # --- Reproducibility & I/O ---
    seed: int = 42
    output_dir: str = "results/hierarchical"
    plot_dir: str = "plots/hierarchical"

    # ── Derived properties ────────────────────────────────────

    @property
    def n_tones(self) -> int:
        return len(self.tones)

    @property
    def n_input(self) -> int:
        """Total number of tonotopic input neurons."""
        return self.n_tones * self.neurons_per_tone

    @property
    def tag(self) -> str:
        parts = [f"A1_{self.a1.N_E}E{self.a1.N_I}I",
                 f"PEG_{self.peg.N_E}E{self.peg.N_I}I",
                 f"inp{self.neurons_per_tone}x{self.n_tones}"]
        if self.a1.enable_std:
            parts.append("std")
        return "_".join(parts)

    def replace(self, **kw) -> "HierarchicalConfig":
        return dataclasses.replace(self, **kw)


# ══════════════════════════════════════════════════════════════════
#  PRESETS
# ══════════════════════════════════════════════════════════════════

def default(**kw) -> HierarchicalConfig:
    """Standard two-area model: A1 (200E+100I) → PEG (200E+40I)."""
    return HierarchicalConfig(**kw)


def default_std(**kw) -> HierarchicalConfig:
    """Standard model with multi-timescale STD in both areas."""
    a1 = AreaParams(N_E=200, N_I=100, enable_std=True,
                    eta_stdp=0.0008, eta_ip=0.0015)
    peg = AreaParams(N_E=200, N_I=40, enable_std=True,
                     eta_stdp=0.0008, eta_ip=0.0015)
    return HierarchicalConfig(name="default_std", a1=a1, peg=peg, **kw)


def small(**kw) -> HierarchicalConfig:
    """Smaller model for fast prototyping: A1 (100E+50I) → PEG (100E+20I)."""
    a1 = AreaParams(N_E=100, N_I=50, lambda_W=8)
    peg = AreaParams(N_E=100, N_I=20, lambda_W=8)
    return HierarchicalConfig(
        name="small", a1=a1, peg=peg,
        neurons_per_tone=20, **kw)


def large(**kw) -> HierarchicalConfig:
    """Large model: A1 (400E+200I) → PEG (400E+80I)."""
    a1 = AreaParams(N_E=400, N_I=200, lambda_W=12)
    peg = AreaParams(N_E=400, N_I=80, lambda_W=12)
    return HierarchicalConfig(
        name="large", a1=a1, peg=peg,
        neurons_per_tone=60, **kw)


PRESETS: Dict[str, callable] = {
    "default":     default,
    "default_std": default_std,
    "small":       small,
    "large":       large,
}


def get_preset(name: str, **overrides) -> HierarchicalConfig:
    if name not in PRESETS:
        avail = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{name}'.  Available: {avail}")
    return PRESETS[name](**overrides)
