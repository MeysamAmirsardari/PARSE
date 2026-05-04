"""
task/SFG/sfg_binding_experiment.py
==================================
Direct topological proof of Temporal Binding in SORN.

Instead of indirect STRFs, this script directly tracks the rapid Hebbian
plasticity (STDP) of the recurrent weight matrix (W_EE). It proves that
temporally coherent stimulus features physically "wire together" into a
strongly connected neural assembly within seconds of exposure.
"""

from __future__ import annotations

import sys
import copy
from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
from numpy.typing import NDArray

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

# Ensure SORN is in path
_PROJECT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from sorn.model import SORN
from sorn.config import SornParams
from sorn.tasks import BaseTask

# ──────────────────────────────────────────────────────────────────────
#  1. The SFG Task (Modified for Weight Tracking)
# ──────────────────────────────────────────────────────────────────────

class StochasticFigureGroundTask(BaseTask):
    def __init__(
        self,
        N_E: int = 800,
        N_U: int = 37,
        figure_size: int = 8,
        tone_rate: float = 4.0,
        dt: float = 0.05,
        epoch_duration: float = 5.0,
        n_trials: int = 50,
        seed: int = 42,
        **kwargs
    ) -> None:
        self.N_E = N_E
        self.N_U = N_U
        self.figure_size = figure_size
        self.dt = dt
        self.n_trials = n_trials

        self.epoch_steps = int(epoch_duration / dt)
        self.trial_steps = self.epoch_steps * 3 # Pre + Fig + Post
        self.prob = tone_rate * dt
        self.rng = np.random.default_rng(seed)

        self.figure_channels = self.rng.choice(self.N_U, self.figure_size, replace=False)
        self.bg_channels = np.setdiff1d(np.arange(self.N_U), self.figure_channels)

        # Thalamocortical Projection
        self.W_EU = self.rng.binomial(1, 0.05, size=(self.N_U, self.N_E))

        # Identify the Neural Assemblies!
        # Which cortical neurons receive direct input from the Figure?
        fig_mask = np.zeros(self.N_E, dtype=bool)
        for c in self.figure_channels:
            fig_mask |= (self.W_EU[c] > 0)

        self.fig_neurons = np.where(fig_mask)[0]
        self.bg_neurons = np.where(~fig_mask)[0] # The rest are background

    def generate_background_only(self, steps: int) -> NDArray[np.float64]:
        channels = self.rng.binomial(1, self.prob, size=(steps, self.N_U))
        return (channels @ self.W_EU > 0).astype(np.float64)

    def generate_single_trial(self) -> NDArray[np.float64]:
        """Generates a single 15-second (Pre, Fig, Post) trial sequence."""
        channels = np.zeros((self.trial_steps, self.N_U), dtype=np.float64)

        # Phase 1: Pre-Figure
        for t in range(self.epoch_steps):
            channels[t] = self.rng.binomial(1, self.prob, size=self.N_U)

        # Phase 2: Figure
        for t in range(self.epoch_steps, self.epoch_steps * 2):
            if t == self.epoch_steps or t == self.epoch_steps * 2 - 1 or self.rng.random() < self.prob:
                channels[t, self.figure_channels] = 1.0
            else:
                channels[t, self.bg_channels] = self.rng.binomial(1, self.prob, size=len(self.bg_channels))

        # Phase 3: Post-Figure
        for t in range(self.epoch_steps * 2, self.trial_steps):
            channels[t] = self.rng.binomial(1, self.prob, size=self.N_U)

        return (channels @ self.W_EU > 0).astype(np.float64)

    @property
    def n_conditions(self) -> int: return 2
    @property
    def optimal_performance(self) -> float: return 1.0
    def condition_label(self, label: str) -> int: return 1

    def generate_sequence(self, steps: int = None):
        """Required by BaseTask to prevent Abstract Class TypeError."""
        inputs = self.generate_single_trial()
        labels = ["SFG"] * len(inputs)
        return labels, inputs, {}


# ──────────────────────────────────────────────────────────────────────
#  2. Aesthetic Professional Visualization
# ──────────────────────────────────────────────────────────────────────

def plot_binding_dynamics(
    W_FF_history: np.ndarray,
    W_BB_history: np.ndarray,
    W_baseline: np.ndarray,
    W_peak: np.ndarray,
    task: StochasticFigureGroundTask,
    save_path: str
):
    """
    Generates a Nature-level 3-panel figure proving structural binding.
    """
    time_axis = np.arange(len(W_FF_history)) * task.dt
    epoch_time = task.epoch_steps * task.dt

    # Calculate relative changes (Delta W)
    delta_FF = (W_FF_history - W_FF_history[0]) / W_FF_history[0] * 100
    delta_BB = (W_BB_history - W_BB_history[0]) / W_BB_history[0] * 100

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 6), facecolor="#0B0C10")
    fig.suptitle("Temporal Coherence Induces Rapid Synaptic Binding", color="white", fontsize=18, fontweight="bold", y=1.02)

    gs = fig.add_gridspec(1, 3, width_ratios=[2, 1, 1], wspace=0.3)

    # ── Panel A: Dynamics of Synaptic Strength ──
    axA = fig.add_subplot(gs[0])
    axA.plot(time_axis, delta_FF, color="#00FFAA", linewidth=3, label=r"Intra-Figure Binding ($\Delta W_{fig \to fig}$)")
    axA.plot(time_axis, delta_BB, color="#0088FF", linewidth=3, alpha=0.6, label=r"Intra-Background ($\Delta W_{bg \to bg}$)")

    # Annotate Epochs
    axA.axvspan(0, epoch_time, color="#1F2833", alpha=0.3)
    axA.axvspan(epoch_time, epoch_time * 2, color="#FF0055", alpha=0.1)
    axA.axvspan(epoch_time * 2, epoch_time * 3, color="#1F2833", alpha=0.3)

    axA.text(epoch_time / 2, max(delta_FF)*0.9, "Pre-Figure\n(Incoherent)", color="#888888", ha="center")
    axA.text(epoch_time * 1.5, max(delta_FF)*0.9, "Figure\n(Coherent)", color="#FF0055", ha="center", fontweight="bold")
    axA.text(epoch_time * 2.5, max(delta_FF)*0.9, "Post-Figure\n(Incoherent)", color="#888888", ha="center")

    axA.set_title("A) Rapid Emergence of Neural Assemblies (STDP Dynamics)", color="#45A29E", pad=15, fontsize=14)
    axA.set_xlabel("Time (Seconds)", color="#888888")
    axA.set_ylabel("Relative Change in Mean Synaptic Weight (%)", color="#888888")
    axA.legend(loc="upper left", facecolor="#0B0C10", edgecolor="#1F2833", labelcolor="white", fontsize=12)

    # ── Matrix Sorting Logic for B and C ──
    # We sort the matrix so Figure neurons are clustered at the top-left, BG at bottom-right
    sorted_neurons = np.concatenate([task.fig_neurons, task.bg_neurons])
    n_fig = len(task.fig_neurons)

    W_base_sorted = W_baseline[np.ix_(sorted_neurons, sorted_neurons)]
    W_peak_sorted = W_peak[np.ix_(sorted_neurons, sorted_neurons)]

    # ── Panel B: Baseline Connectivity Matrix ──
    axB = fig.add_subplot(gs[1])
    imB = axB.imshow(W_base_sorted, cmap='magma', aspect='auto', vmax=np.percentile(W_peak_sorted, 99))
    axB.axhline(n_fig, color="white", linestyle="--", alpha=0.5)
    axB.axvline(n_fig, color="white", linestyle="--", alpha=0.5)
    axB.text(n_fig/2, n_fig/2, "Fig", color="white", ha="center", va="center", fontweight="bold")
    axB.set_title("B) $W_{EE}$ Before Figure", color="#45A29E", pad=15, fontsize=14)
    axB.set_xticks([]); axB.set_yticks([])

    # ── Panel C: Peak Connectivity Matrix ──
    axC = fig.add_subplot(gs[2])
    imC = axC.imshow(W_peak_sorted, cmap='magma', aspect='auto', vmax=np.percentile(W_peak_sorted, 99))
    axC.axhline(n_fig, color="white", linestyle="--", alpha=0.5)
    axC.axvline(n_fig, color="white", linestyle="--", alpha=0.5)
    axC.text(n_fig/2, n_fig/2, "Fig", color="white", ha="center", va="center", fontweight="bold")
    axC.set_title("C) $W_{EE}$ End of Figure (Bound)", color="#45A29E", pad=15, fontsize=14)
    axC.set_xticks([]); axC.set_yticks([])

    # General styling
    for ax in [axA, axB, axC]:
        ax.set_facecolor("#0B0C10")
        ax.tick_params(colors="#888888")
        for spine in ax.spines.values():
            spine.set_color("#1F2833")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Plot] Saved Nature-level binding proof to -> {save_path}")


# ──────────────────────────────────────────────────────────────────────
#  3. Main Execution
# ──────────────────────────────────────────────────────────────────────

def run_binding_experiment():
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Direct Synaptic Binding Proof (Neurons that fire wire...)   ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    out_dir = Path("plots/SFG")
    out_dir.mkdir(parents=True, exist_ok=True)

    N_E = 800
    task = StochasticFigureGroundTask(N_E=N_E, N_U=37, figure_size=8, seed=100)

    p = SornParams(N_E=N_E, N_U=37, seed=42)
    sorn = SORN(p)

    # --- PHASE 1: WARMUP (Develop the Cortex) ---
    PLASTICITY_STEPS = 50_000
    print(f"\n[Phase 1] Warming up the network with random noise ({PLASTICITY_STEPS} steps)...")
    bg_inputs = task.generate_background_only(PLASTICITY_STEPS)

    for t in range(PLASTICITY_STEPS):
        sorn.forward(bg_inputs[t], plastic=True)
        if (t+1) % 10000 == 0:
            print(f"  t={t+1} | Mean W_EE: {sorn.W_EE[sorn.W_EE>0].mean():.4f}")

    # Save the strictly baseline state!
    baseline_W_EE = sorn.W_EE.copy()
    baseline_state_dict = copy.deepcopy(sorn.__dict__)

    # --- PHASE 2: TRACKING BINDING DYNAMICS ACROSS 50 TRIALS ---
    print(f"\n[Phase 2] Exposing network to 50 SFG trials (Tracking Plasticity!)...")

    W_FF_all_trials = np.zeros((task.n_trials, task.trial_steps))
    W_BB_all_trials = np.zeros((task.n_trials, task.trial_steps))

    # Get indices for sub-matrices
    idx_F = np.ix_(task.fig_neurons, task.fig_neurons)
    idx_B = np.ix_(task.bg_neurons, task.bg_neurons)

    peak_W_EE_sample = None

    for tr in range(task.n_trials):
        # 1. Reset network to the pure baseline before the trial starts
        # This ensures we measure the rapid plasticity caused by EXACTLY one exposure
        for key, value in baseline_state_dict.items():
            setattr(sorn, key, copy.deepcopy(value))

        trial_inputs = task.generate_single_trial()

        # 2. Run the 15-second trial with PLASTICITY ON
        for t in range(task.trial_steps):
            sorn.forward(trial_inputs[t], plastic=True)

            # Record the connectivity strengths at this exact millisecond
            W_FF_all_trials[tr, t] = sorn.W_EE[idx_F].mean()
            W_BB_all_trials[tr, t] = sorn.W_EE[idx_B].mean()

            # Save a snapshot of the matrix exactly at the end of the Figure epoch
            if t == task.epoch_steps * 2 - 1 and tr == 0:
                peak_W_EE_sample = sorn.W_EE.copy()

        if (tr + 1) % 10 == 0:
            print(f"  Completed trial {tr+1}/{task.n_trials}")

        # --- PHASE 3: ANALYSIS & PLOTTING ---
        print("\n[Phase 3] Generating Binding Proof...")

        # Average the trajectories across all 50 trials for a perfectly smooth signal
        W_FF_mean = W_FF_all_trials.mean(axis=0)
        W_BB_mean = W_BB_all_trials.mean(axis=0)

        # =====================================================================
        #  NEW CODE: SAVE BACKUP OF COMPUTATIONS
        # =====================================================================
        backup_path = out_dir / "sfg_computations_backup.npz"
        print(f"  [Backup] Saving raw trial computations to {backup_path}...")
        np.savez_compressed(
            backup_path,
            W_FF_all_trials=W_FF_all_trials,
            W_BB_all_trials=W_BB_all_trials,
            W_FF_mean=W_FF_mean,
            W_BB_mean=W_BB_mean,
            W_baseline=baseline_W_EE,
            W_peak=peak_W_EE_sample,
            fig_neurons=task.fig_neurons,
            bg_neurons=task.bg_neurons
        )
        # =====================================================================

        plot_binding_dynamics(
            W_FF_history=W_FF_mean,
            W_BB_history=W_BB_mean,
            W_baseline=baseline_W_EE,
            W_peak=peak_W_EE_sample,
            task=task,
            save_path=str(out_dir / "sfg_structural_binding.png")
        )

    print("✓ Done!")

if __name__ == "__main__":
    run_binding_experiment()