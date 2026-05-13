"""
sorn.config — Hyperparameter and experiment configuration.
============================================================

All magic numbers from the 2009 paper live here.  The dataclasses are
intentionally *not* frozen so that downstream code can override fields
before passing them to the model constructor, but ``__post_init__``
validates invariants and derives dependent quantities.

Reference
---------
Lazar, Pipa & Triesch (2009), "SORN: a self-organizing recurrent
neural network", *Frontiers in Computational Neuroscience*, 3, 23.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────
#  Multi-timescale Short-Term Depression (HMS-SORN inspired)
# ──────────────────────────────────────────────────────────────────────

@dataclass
class STDParams:
    """Parameters for multi-timescale short-term synaptic depression.

    Implements a presynaptic depression profile with three distinct
    temporal filters, inspired by the HMS-SORN model.  Each excitatory
    neuron's resource availability is governed by a weighted sum of
    depression variables that recover on fast, medium, and slow
    time-scales.

    Attributes
    ----------
    tau : tuple of float
        Recovery time constants (in ms) for each depression scale.
        Shorter τ → faster recovery; longer τ → sustained depression.
    weights : tuple of float
        Mixing weights for each scale.  Must sum to 1.0.
    U : float
        Utilisation fraction — the fraction of available resources
        consumed by each presynaptic spike (0 < U < 1).
    dt : float
        Simulation time-step duration (ms).
    """

    tau: Tuple[float, ...] = (50.0, 500.0, 5000.0)
    weights: Tuple[float, ...] = (0.5, 0.3, 0.2)
    U: float = 0.1
    dt: float = 1.0


# ──────────────────────────────────────────────────────────────────────
#  Network hyper-parameters
# ──────────────────────────────────────────────────────────────────────

@dataclass
class SornParams:
    """Every tuneable knob of the SORN model in one place.

    Attributes
    ----------
    N_E : int
        Number of excitatory neurons (Paper default: 200).
    N_I : int | None
        Number of inhibitory neurons.  ``None`` → ``0.2 × N_E``.
    N_U : int | None
        Input neurons per symbol.  ``None`` → ``0.05 × N_E``.
    lambda_W : int
        Mean number of incoming E→E connections per neuron.
    T_E_max : float
        Upper bound of the initial uniform threshold distribution for E.
    T_I_max : float
        Upper bound of the initial uniform threshold distribution for I.
    eta_stdp : float
        STDP learning rate  (Eq. 5, η_STDP = 0.001).
    eta_ip : float
        Intrinsic-plasticity learning rate  (Eq. 7, η_IP = 0.001).
    H_IP : float | None
        Target excitatory firing rate for IP.
        ``None`` → ``2 × N_U / N_E`` (paper setting).
    sp_enable : bool
        Enable structural plasticity (not in 2009 paper).
    sp_interval : int
        Apply SP every *sp_interval* time-steps.
    sp_prune_threshold : float
        Weights below this are pruned.
    enable_std : bool
        Enable multi-timescale short-term depression (HMS-SORN inspired).
        Default is False for full backward compatibility.
    std_params : STDParams | None
        Configuration sub-object for STD.  ``None`` → use STDParams defaults
        when ``enable_std`` is True.
    seed : int | None
        Random seed for reproducibility.
    """

    # --- Population sizes ---
    N_E: int = 200
    N_I: Optional[int] = None
    N_U: Optional[int] = None

    # --- Connectivity ---
    lambda_W: int = 10

    # --- Initial threshold ranges ---
    T_E_max: float = 0.5
    T_I_max: float = 1.0

    # --- Plasticity rates ---
    eta_stdp: float = 0.001
    eta_ip: float = 0.001
    H_IP: Optional[float] = None

    # --- Structural plasticity (optional) ---
    sp_enable: bool = False
    sp_interval: int = 1_000
    sp_prune_threshold: float = 1e-4

    # --- Short-Term Depression (optional, HMS-SORN inspired) ---
    enable_std: bool = False
    std_params: Optional[STDParams] = None

    # --- Dual-Pool Inhibitory Architecture (Schulz 2021 / Vogels 2011) ---
    # When enabled, the inhibitory population is split into two functional
    # pools:
    #   • Global pool : dense + static W_EI/W_IE   (blanket inhibition)
    #   • Local pool  : channel-structured W_IE,
    #                   plastic W_EI updated by symmetric iSTDP
    # In this mode the iSTDP rule replaces IP for firing-rate homeostasis,
    # so eta_ip is typically set to 0.
    enable_dual_pool: bool = False
    n_channels: int = 1                       # number of topographic groups
    n_inhibitory_global: Optional[int] = None  # default → N_I // 2
    w_ie_local_strength: float = 1.0          # row-sum target for W_IE_local

    # Long-decay eligibility traces (used by both STDP and iSTDP when
    # the dual-pool architecture is on). Bridges the silent gap between
    # non-overlapping tones.
    tau_trace_E: float = 200.0                # ms; excitatory eligibility
    tau_trace_I: float = 200.0                # ms; inhibitory eligibility

    # Slow inhibition (GABA_B-like) — local-pool I→E current decays
    # gradually, so suppression persists across the inter-tone gap.
    tau_m_I_slow: float = 150.0               # ms

    # Symmetric iSTDP (Vogels et al. 2011)
    enable_istdp: bool = False
    eta_istdp: float = 1e-4
    alpha_istdp: float = 0.1                  # target excitatory trace level
    w_ei_max: float = 5.0                     # clip ceiling for W_EI_local
    w_ei_local_init: float = 0.01             # initial mean W_EI_local entry

    # --- Synaptic normalisation ---
    sn_target: float = 1.0   # Target row-sum for W_EE (paper = 1.0)

    # --- Biological stochasticity ---
    noise_std: float = 0.0   # Gaussian membrane noise σ (0 = deterministic)

    # --- Neuron model -------------------------------------------------
    # "binary" → original McCulloch-Pitts threshold unit (2009 paper).
    # "lif"    → leaky integrate-and-fire with continuous membrane
    #            potential, hard reset to v_reset on spike, and
    #            trace-based (pair) STDP.
    neuron_type: str = "binary"
    tau_m_E: float = 20.0    # Excitatory membrane time constant (ms)
    tau_m_I: float = 10.0    # Inhibitory membrane time constant (ms)
    v_rest: float = 0.0      # Resting potential
    v_reset: float = 0.0     # Post-spike reset potential
    tau_trace: float = 15.0  # Spike-trace time constant for LIF STDP (ms)
    dt: float = 1.0          # Simulation time-step (ms)

    # --- Reproducibility ---
    seed: Optional[int] = None

    # ----- derived (set in __post_init__) -----
    _resolved_N_I: int = field(init=False, repr=False)
    _resolved_N_U: int = field(init=False, repr=False)
    _resolved_H_IP: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Paper: N_I = 0.2 × N_E
        self._resolved_N_I = self.N_I if self.N_I is not None else int(0.2 * self.N_E)
        # Paper: N_U = 5 % of N_E
        self._resolved_N_U = self.N_U if self.N_U is not None else max(1, int(0.05 * self.N_E))
        # Paper: H_IP = 2 × N_U / N_E
        self._resolved_H_IP = (
            self.H_IP if self.H_IP is not None
            else 2.0 * self._resolved_N_U / self.N_E
        )
        # --- LIF auto-scaling of initial thresholds -------------------
        # In LIF mode the membrane potential integrates input over
        # ~τ_m steps, so its natural range is ~±0.25·τ_m·drive, i.e.
        # much larger than in binary mode.  Auto-scale T_{E,I}_max
        # only when the user left them at their binary defaults, so
        # the network isn't born already saturated.  H_IP is NOT auto-
        # scaled here — LIF presets should set an explicit sparse
        # target (see task/roving/config.py decoding preset).
        if self.neuron_type == "lif":
            if self.T_E_max == 0.5:
                self.T_E_max = 0.25 * self.tau_m_E / self.dt
            if self.T_I_max == 1.0:
                self.T_I_max = 0.5 * self.tau_m_I / self.dt
        self._validate()

    def _validate(self) -> None:
        if self.N_E < 10:
            raise ValueError(f"N_E must be ≥ 10, got {self.N_E}")
        if self._resolved_N_I < 1:
            raise ValueError(f"Resolved N_I must be ≥ 1, got {self._resolved_N_I}")
        if not (0 <= self.eta_stdp < 1):
            raise ValueError(f"eta_stdp must be in [0, 1), got {self.eta_stdp}")
        if not (0 <= self.eta_ip < 1):
            raise ValueError(f"eta_ip must be in [0, 1), got {self.eta_ip}")
        if self.enable_dual_pool:
            if self.n_channels < 1:
                raise ValueError(
                    f"n_channels must be ≥ 1 when dual-pool is enabled, "
                    f"got {self.n_channels}")
            if self.tau_trace_E <= 0 or self.tau_trace_I <= 0:
                raise ValueError("tau_trace_E/I must be > 0")
            if self.tau_m_I_slow <= 0:
                raise ValueError("tau_m_I_slow must be > 0")
            if self.w_ei_max <= 0:
                raise ValueError("w_ei_max must be > 0")
            if self.enable_istdp and not (0 <= self.eta_istdp < 1):
                raise ValueError(
                    f"eta_istdp must be in [0, 1), got {self.eta_istdp}")
        if self.neuron_type not in ("binary", "lif"):
            raise ValueError(
                f"neuron_type must be 'binary' or 'lif', got {self.neuron_type!r}"
            )
        if self.neuron_type == "lif":
            if self.tau_m_E <= 0 or self.tau_m_I <= 0:
                raise ValueError("LIF tau_m_E/tau_m_I must be > 0")
            if self.tau_trace <= 0:
                raise ValueError("LIF tau_trace must be > 0")
            if self.dt <= 0:
                raise ValueError("dt must be > 0")

        # --- STD validation ---
        if self.enable_std:
            sp = self.std_params or STDParams()
            if len(sp.tau) != len(sp.weights):
                raise ValueError(
                    f"STD tau and weights must have same length, "
                    f"got {len(sp.tau)} vs {len(sp.weights)}"
                )
            if any(t <= 0 for t in sp.tau):
                raise ValueError(f"All STD tau values must be > 0, got {sp.tau}")
            if not (0 < sp.U < 1):
                raise ValueError(f"STD utilisation U must be in (0, 1), got {sp.U}")
            w_sum = sum(sp.weights)
            if abs(w_sum - 1.0) > 1e-6:
                raise ValueError(f"STD weights must sum to 1.0, got {w_sum}")

    # --- Convenience accessors (resolve Optional → concrete) ---

    @property
    def n_excitatory(self) -> int:
        return self.N_E

    @property
    def n_inhibitory(self) -> int:
        return self._resolved_N_I

    @property
    def n_input(self) -> int:
        return self._resolved_N_U

    @property
    def target_rate(self) -> float:
        return self._resolved_H_IP


# ──────────────────────────────────────────────────────────────────────
#  Experiment-level configuration
# ──────────────────────────────────────────────────────────────────────

@dataclass
class ExperimentConfig:
    """Protocol hyper-parameters for the three-phase experiment.

    Attributes
    ----------
    plasticity_steps : int
        Duration of the self-organisation (plasticity) phase.
    train_steps : int
        Steps used to collect (pseudo-state, label) pairs for the readout.
    test_steps : int
        Steps used for evaluation with a fresh input sequence.
    readout_alpha : float
        Ridge-regression regularisation coefficient for the readout.
    run_static_control : bool
        Whether to also run a static (no-plasticity) reservoir for comparison.
    verbose : bool
        Print progress to stdout.
    monitor_interval : int
        Record population-level statistics every *n* time-steps during the
        plasticity phase (0 = disable monitoring).
    seed : int
        Master seed; sub-seeds for each phase are derived deterministically.
    backup_dir : Path | None
        If set, save a ``.pkl`` checkpoint of the SORN after the plasticity
        phase completes.  ``None`` → no checkpoint is saved.
    output_dir : Path | None
        Base directory for all output files (plots, CSVs).
        ``None`` → ``./results``.
    """

    plasticity_steps: int = 50_000
    train_steps: int = 5_000
    test_steps: int = 5_000
    readout_alpha: float = 1e-4
    run_static_control: bool = True
    verbose: bool = True
    monitor_interval: int = 100
    seed: int = 42
    backup_dir: Optional[Path] = None
    output_dir: Optional[Path] = None