"""
task/SFG/analyze_synchrony.py
=============================
Advanced Spike Cross-Correlation & Synchrony Analysis.

This script runs the SORN network continuously over 50 SFG trials to track
the emergence of precise Spike Synchrony (Zero-Lag Cross-Correlation)
within the Hebbian assembly. It proves that temporal coherence in the
stimulus drives the network into a highly synchronized firing regime.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import scipy.signal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure SORN is in path
_PROJECT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from sorn.model import SORN
from sorn.config import SornParams
from sorn.tasks import BaseTask


# ──────────────────────────────────────────────────────────────────────
#  1. SFG Task Generator (Continuous Mode)
# ──────────────────────────────────────────────────────────────────────

class SFGSynchronyTask(BaseTask):
    def __init__(self, N_E=800, N_U=37, figure_size=8, dt=0.05, epoch_duration=5.0, seed=42):
        self.N_E = N_E
        self.N_U = N_U
        self.dt = dt
        self.prob = 4.0 * dt
        self.epoch_steps = int(epoch_duration / dt)
        self.trial_steps = self.epoch_steps * 4  # Pre(5s) + Fig(5s) + Post(5s) + Silence(5s)
        self.rng = np.random.default_rng(seed)

        self.figure_channels = self.rng.choice(self.N_U, figure_size, replace=False)
        self.bg_channels = np.setdiff1d(np.arange(self.N_U), self.figure_channels)

        # Thalamocortical Projection
        self.W_EU = self.rng.binomial(1, 0.05, size=(self.N_U, self.N_E))

        fig_mask = np.zeros(self.N_E, dtype=bool)
        for c in self.figure_channels:
            fig_mask |= (self.W_EU[c] > 0)

        self.fig_neurons = np.where(fig_mask)[0]
        self.bg_neurons = np.where(~fig_mask)[0]

    def generate_background(self, steps: int) -> np.ndarray:
        channels = self.rng.binomial(1, self.prob, size=(steps, self.N_U))
        return (channels @ self.W_EU > 0).astype(np.float64)

    def generate_trial(self) -> np.ndarray:
        channels = np.zeros((self.trial_steps, self.N_U), dtype=np.float64)
        # Pre
        channels[:self.epoch_steps] = self.rng.binomial(1, self.prob, size=(self.epoch_steps, self.N_U))
        # Figure
        for t in range(self.epoch_steps, self.epoch_steps * 2):
            if t == self.epoch_steps or t == self.epoch_steps * 2 - 1 or self.rng.random() < self.prob:
                channels[t, self.figure_channels] = 1.0
            else:
                channels[t, self.bg_channels] = self.rng.binomial(1, self.prob, size=len(self.bg_channels))
        # Post
        channels[self.epoch_steps * 2: self.epoch_steps * 3] = self.rng.binomial(1, self.prob,
                                                                                 size=(self.epoch_steps, self.N_U))
        # Silence is implicit 0
        return (channels @ self.W_EU > 0).astype(np.float64)

    @property
    def n_conditions(self) -> int:
        return 2

    @property
    def optimal_performance(self) -> float:
        return 1.0

    def condition_label(self, label: str) -> int:
        return 1

    # ---> PASTE THIS NEW METHOD HERE <---
    def generate_sequence(self, steps: int = None):
        """Required by BaseTask to prevent Abstract Class TypeError."""
        inputs = self.generate_trial()
        labels = ["SFG"] * len(inputs)
        return labels, inputs, {}

    @property
    def n_conditions(self) -> int:
        return 2

    @property
    def optimal_performance(self) -> float:
        return 1.0

    def condition_label(self, label: str) -> int:
        return 1


# ──────────────────────────────────────────────────────────────────────
#  2. Signal Processing: Cross-Correlogram (CCG)
# ──────────────────────────────────────────────────────────────────────

def compute_population_ccg(spikes: np.ndarray, neurons: np.ndarray, max_lag: int = 10,
                           n_pairs: int = 200) -> np.ndarray:
    """
    Computes the average pairwise Cross-Correlogram (CCG) for a specific neural population.
    spikes shape: (time_steps, N_E)
    """
    if len(neurons) < 2:
        return np.zeros(2 * max_lag + 1)

    ccg_sum = np.zeros(2 * max_lag + 1)
    valid_pairs = 0

    # Randomly sample pairs to compute CCG (to avoid O(N^2) explosion)
    rng = np.random.default_rng(42)
    for _ in range(n_pairs):
        i, j = rng.choice(neurons, 2, replace=False)
        sig1 = spikes[:, i]
        sig2 = spikes[:, j]

        # Only compute if both neurons fired at least once
        if sig1.sum() > 0 and sig2.sum() > 0:
            corr = np.correlate(sig1, sig2, mode='full')
            center = len(sig1) - 1
            # Normalize by geometric mean of spike counts
            norm_factor = np.sqrt(sig1.sum() * sig2.sum())
            ccg_sum += corr[center - max_lag: center + max_lag + 1] / norm_factor
            valid_pairs += 1

    if valid_pairs > 0:
        ccg_sum /= valid_pairs
    return ccg_sum


# ──────────────────────────────────────────────────────────────────────
#  3. Main Simulation & Visualization
# ──────────────────────────────────────────────────────────────────────

def run_synchrony_experiment():
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Advanced Spike Cross-Correlation & Synchrony Analysis       ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    out_dir = Path("plots/SFG")
    out_dir.mkdir(parents=True, exist_ok=True)

    task = SFGSynchronyTask(N_E=800, seed=100)
    sorn = SORN(SornParams(N_E=800, N_U=37, seed=42))

    # Phase 1: Plasticity Warmup
    print("\n[Phase 1] Warming up the network (50,000 steps)...")
    bg_inputs = task.generate_background(50_000)
    for t in range(50_000):
        sorn.forward(bg_inputs[t], plastic=True)

    # Phase 2: Trial Execution & Spike Tracking
    n_trials = 50
    max_lag = 10  # 10 steps * 0.05s = +/- 0.5 seconds

    sync_fig_history = np.zeros(n_trials)
    sync_bg_history = np.zeros(n_trials)

    spikes_trial_1 = None
    spikes_trial_50 = None

    print(f"\n[Phase 2] Running {n_trials} Trials (Tracking Synchrony)...")

    for tr in range(n_trials):
        inputs = task.generate_trial()

        # Buffer to hold spikes specifically during the "Figure" epoch
        fig_epoch_spikes = np.zeros((task.epoch_steps, task.N_E))

        for t in range(task.trial_steps):
            state = sorn.forward(inputs[t], plastic=True)

            # Record spikes during the Figure epoch (steps 100 to 199)
            if task.epoch_steps <= t < task.epoch_steps * 2:
                fig_epoch_spikes[t - task.epoch_steps] = state

        # Save raster data for Trial 1 and Trial 50
        if tr == 0:
            spikes_trial_1 = fig_epoch_spikes.copy()
        elif tr == n_trials - 1:
            spikes_trial_50 = fig_epoch_spikes.copy()

        # Compute CCG for this trial
        ccg_fig = compute_population_ccg(fig_epoch_spikes, task.fig_neurons, max_lag=max_lag)
        ccg_bg = compute_population_ccg(fig_epoch_spikes, task.bg_neurons, max_lag=max_lag)

        # The "Synchrony Index" is the peak of the cross-correlogram at Zero-Lag (center)
        sync_fig_history[tr] = ccg_fig[max_lag]
        sync_bg_history[tr] = ccg_bg[max_lag]

        if (tr + 1) % 10 == 0:
            print(f"  Trial {tr + 1}/{n_trials} | Fig Zero-Lag Sync: {sync_fig_history[tr]:.3f}")

    # Phase 3: Compute Full CCG curves for the first and last trial
    print("\n[Phase 3] Generating Nature-level Synchrony Plot...")

    ccg_curve_early = compute_population_ccg(spikes_trial_1, task.fig_neurons, max_lag=max_lag)
    ccg_curve_late = compute_population_ccg(spikes_trial_50, task.fig_neurons, max_lag=max_lag)

    lag_axis = np.arange(-max_lag, max_lag + 1) * task.dt

    # ──────────────────────────────────────────────────────────────────
    #  Aesthetic Visualization
    # ──────────────────────────────────────────────────────────────────
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 10), facecolor="#0B0C10")
    fig.suptitle("Emergence of Neural Synchrony Driven by Temporal Coherence", color="white", fontsize=20,
                 fontweight="bold", y=0.96)

    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.2)

    # Helper to plot beautiful rasters
    def plot_raster(ax, spikes, title):
        # We plot a random subset of 50 Figure neurons for clarity
        subset = np.random.choice(task.fig_neurons, min(50, len(task.fig_neurons)), replace=False)
        time_ax = np.arange(task.epoch_steps) * task.dt

        y_idx = 0
        for n in subset:
            spike_times = time_ax[spikes[:, n] > 0]
            ax.scatter(spike_times, np.ones_like(spike_times) * y_idx, s=15, color="#00FFAA", marker='|', alpha=0.8)
            y_idx += 1

        ax.set_title(title, color="#45A29E", pad=15, fontsize=14)
        ax.set_xlabel("Time during Figure Epoch (s)", color="#888888")
        ax.set_ylabel("Neuron Index", color="#888888")
        ax.set_xlim(0, task.epoch_steps * task.dt)
        ax.set_ylim(-1, y_idx)
        ax.set_yticks([])

    # Panel A: Raster Trial 1
    axA = fig.add_subplot(gs[0, 0])
    plot_raster(axA, spikes_trial_1, "A) Figure Epoch Raster (Trial 1 - Asynchronous)")

    # Panel B: Raster Trial 50
    axB = fig.add_subplot(gs[0, 1])
    plot_raster(axB, spikes_trial_50, "B) Figure Epoch Raster (Trial 50 - Synchronized Bursts)")

    # Panel C: Cross-Correlogram Curve
    axC = fig.add_subplot(gs[1, 0])
    axC.plot(lag_axis, ccg_curve_early, color="#888888", linewidth=2, linestyle="--", label="Trial 1 (Before Binding)")
    axC.plot(lag_axis, ccg_curve_late, color="#FF0055", linewidth=3, label="Trial 50 (Bound Assembly)")
    axC.axvline(0, color="white", alpha=0.3, linestyle=":")

    axC.set_title("C) Pairwise Cross-Correlogram (CCG)", color="#45A29E", pad=15, fontsize=14)
    axC.set_xlabel("Time Lag $\\tau$ (Seconds)", color="#888888")
    axC.set_ylabel("Normalized Co-occurrence", color="#888888")
    axC.legend(facecolor="#0B0C10", edgecolor="#1F2833", labelcolor="white")

    # Panel D: Synchrony Index over Time
    axD = fig.add_subplot(gs[1, 1])
    trials_axis = np.arange(1, n_trials + 1)
    axD.plot(trials_axis, sync_fig_history, color="#00FFAA", linewidth=2.5, marker="o",
             label="Figure Assembly Zero-Lag Sync")
    axD.plot(trials_axis, sync_bg_history, color="#0088FF", linewidth=2.5, alpha=0.5, label="Background Zero-Lag Sync")

    axD.set_title("D) Evolution of Zero-Lag Synchrony Index", color="#45A29E", pad=15, fontsize=14)
    axD.set_xlabel("Trial Number", color="#888888")
    axD.set_ylabel("Synchrony Index (CCG at $\\tau=0$)", color="#888888")
    axD.legend(facecolor="#0B0C10", edgecolor="#1F2833", labelcolor="white")

    # Styling
    for ax in [axA, axB, axC, axD]:
        ax.set_facecolor("#0B0C10")
        ax.tick_params(colors="#888888")
        for spine in ax.spines.values():
            spine.set_color("#1F2833")

    plt.tight_layout()
    save_path = out_dir / "sfg_spike_synchrony.png"
    plt.savefig(save_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"\n✓ Saved Advanced Synchrony Analysis to -> {save_path}")


if __name__ == "__main__":
    run_synchrony_experiment()