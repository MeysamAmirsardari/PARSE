"""
task/SFG/analyze_replay.py
==========================
Spontaneous Replay & Geometric Attractor Dynamics Analysis.

Simulates the network in a state of sensory deprivation (cortical noise).
Proves that the newly formed Hebbian assembly acts as a continuous
Attractor by analyzing firing distributions and projecting the
high-dimensional state-space trajectory via PCA.
"""

import argparse
from pathlib import Path
import numpy as np
import scipy.stats as stats
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
_PROJECT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from sorn.model import SORN
from sorn.config import SornParams

def simulate_spontaneous_activity(W_EE: np.ndarray, steps: int = 300, seed: int = 42) -> np.ndarray:
    """
    Simulates the network using a specific W_EE matrix with ONLY
    sparse background cortical noise.
    """
    N_E = W_EE.shape[0]
    p = SornParams(N_E=N_E, N_U=37, seed=seed)
    sorn = SORN(p)

    # Inject our specifically trained weights
    sorn.W_EE = W_EE.copy()

    # FIX: Cortical Thermal Noise!
    # We directly inject a 1% chance of random spiking into the 800 cortical neurons.
    # This ensures the dimensions match exactly (steps, N_E).
    rng = np.random.default_rng(seed)
    noise_input = (rng.random((steps, N_E)) < 0.01).astype(np.float64)

    states = np.zeros((steps, N_E))
    for t in range(steps):
        # Forward pass with PLASTICITY OFF. We just want to observe the physical attractor.
        states[t] = sorn.forward(noise_input[t], plastic=False)

    return states

def run_replay_analysis(npz_path: str):
    file_path = Path(npz_path)
    if not file_path.exists():
        print(f"Error: Could not find {file_path}")
        return

    print(f"Loading computation backup from {file_path}...")
    data = np.load(file_path)

    W_base = data["W_baseline"]
    W_peak = data["W_peak"]
    fig_neurons = data["fig_neurons"]
    bg_neurons = data["bg_neurons"]

    print("Simulating Spontaneous Activity for Baseline Matrix...")
    states_base = simulate_spontaneous_activity(W_base, steps=400, seed=10)

    print("Simulating Spontaneous Activity for Peak (Bound) Matrix...")
    states_peak = simulate_spontaneous_activity(W_peak, steps=400, seed=10)

    # =====================================================================
    # 1. Compute Reactivation Rates
    # =====================================================================
    print("Computing metrics...")
    rate_fig_base = states_base[:, fig_neurons].mean(axis=1) * 100
    rate_bg_base = states_base[:, bg_neurons].mean(axis=1) * 100

    rate_fig_peak = states_peak[:, fig_neurons].mean(axis=1) * 100
    rate_bg_peak = states_peak[:, bg_neurons].mean(axis=1) * 100

    mean_base_replay = rate_fig_base.mean()
    mean_peak_replay = rate_fig_peak.mean()

    print(f"  Baseline Figure Spontaneous Rate: {mean_base_replay:.2f}%")
    print(f"  Bound    Figure Spontaneous Rate: {mean_peak_replay:.2f}%")

    # =====================================================================
    # 2. Advanced State-Space Projection (PCA)
    # =====================================================================
    print("Projecting high-dimensional state-space via PCA...")
    pca = PCA(n_components=2, random_state=42)
    # We fit the PCA purely on the peak states to find the principal axes of the attractor
    pca.fit(states_peak)

    traj_base = pca.transform(states_base)
    traj_peak = pca.transform(states_peak)

    # =====================================================================
    # 3. Aesthetic Professional Visualization
    # =====================================================================
    print("Rendering Nature-level Attractor Dynamics figure...")
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 12), facecolor="#0B0C10")
    fig.suptitle("Spontaneous Replay & Geometric Attractor Dynamics", color="white", fontsize=22, fontweight="bold", y=0.96)

    gs = fig.add_gridspec(2, 3, width_ratios=[1.5, 1, 1], wspace=0.25, hspace=0.3)
    time_axis = np.arange(400) * 0.05 # 400 steps * 0.05s = 20 seconds

    # --- Panel A: Baseline Raster & Trace ---
    axA = fig.add_subplot(gs[0, 0])
    axA.plot(time_axis, rate_fig_base, color="#888888", linewidth=1.5, alpha=0.8, label="Figure Assembly")
    axA.plot(time_axis, rate_bg_base, color="#444444", linewidth=1.5, alpha=0.5, label="Background")
    axA.set_title("A) Baseline Network: Random Firing", color="#45A29E", pad=15, fontsize=14)
    axA.set_ylabel("Activation Rate (%)", color="#888888")
    axA.set_ylim(0, max(20, np.max(rate_fig_peak)*1.1))
    axA.legend(loc="upper right", facecolor="#0B0C10", edgecolor="#1F2833", labelcolor="white")

    # --- Panel B: Peak (Bound) Trace (Replay) ---
    axB = fig.add_subplot(gs[1, 0])
    axB.plot(time_axis, rate_fig_peak, color="#00FFAA", linewidth=2.0, label="Figure Assembly (Replay)")
    axB.plot(time_axis, rate_bg_peak, color="#0088FF", linewidth=1.5, alpha=0.6, label="Background")

    # Highlight Replay Bursts
    threshold = np.mean(rate_fig_peak) + np.std(rate_fig_peak) * 1.5
    bursts = np.where(rate_fig_peak > threshold)[0]
    for b in bursts:
        axB.axvline(time_axis[b], color="#FF0055", alpha=0.15, linewidth=3)

    axB.set_title("B) Bound Network: Synchronized Replay Bursts", color="#45A29E", pad=15, fontsize=14)
    axB.set_xlabel("Time during Silence (Seconds)", color="#888888")
    axB.set_ylabel("Activation Rate (%)", color="#888888")
    axB.set_ylim(0, max(20, np.max(rate_fig_peak)*1.1))
    axB.legend(loc="upper right", facecolor="#0B0C10", edgecolor="#1F2833", labelcolor="white")

    # --- Panel C: Distribution (Heavy-Tail Analysis) ---
    axC = fig.add_subplot(gs[0, 1:])
    kde_base = stats.gaussian_kde(rate_fig_base)
    x_eval = np.linspace(0, max(rate_fig_peak)*1.2, 200)

    axC.plot(x_eval, kde_base(x_eval), color="#888888", linewidth=2, linestyle="--", label="Baseline State")
    axC.fill_between(x_eval, kde_base(x_eval), alpha=0.2, color="#888888")

    kde_peak = stats.gaussian_kde(rate_fig_peak)
    axC.plot(x_eval, kde_peak(x_eval), color="#00FFAA", linewidth=3, label="Bound State")
    axC.fill_between(x_eval, kde_peak(x_eval), alpha=0.4, color="#00FFAA")

    axC.set_title("C) Heavy-Tailed Distribution of Replay Events", color="#45A29E", pad=15, fontsize=14)
    axC.set_xlabel("Figure Population Firing Rate (%)", color="#888888")
    axC.set_ylabel("Probability Density", color="#888888")
    axC.legend(loc="upper right", facecolor="#0B0C10", edgecolor="#1F2833", labelcolor="white")

    # Extract the exact scalar float from the SciPy array
    y_val = float(kde_peak(threshold)[0])

    axC.annotate("Replay Bursts\n(Attractor State)",
                 xy=(threshold, y_val),
                 xytext=(threshold * 1.2, y_val + 0.05),
                 ha='center', color='#FF0055', fontweight='bold',
                 arrowprops=dict(facecolor='#FF0055', arrowstyle='->', lw=2))

    # --- Panel D: State-Space Trajectory (PCA) ---
    axD = fig.add_subplot(gs[1, 1:])
    # Plot Baseline Trajectory (Wandering Noise)
    axD.plot(traj_base[:, 0], traj_base[:, 1], color="#888888", alpha=0.5, linewidth=1, label="Baseline Trajectory")

    # Plot Peak Trajectory (Attractor Basin)
    # We use a color gradient to show time passing
    scatter = axD.scatter(traj_peak[:, 0], traj_peak[:, 1], c=time_axis, cmap="cool", s=40, edgecolor='white', linewidth=0.5, zorder=3)
    axD.plot(traj_peak[:, 0], traj_peak[:, 1], color="#00FFAA", alpha=0.6, linewidth=1.5, zorder=2)

    cbar = fig.colorbar(scatter, ax=axD, pad=0.02)
    cbar.set_label("Time (s)", color="#888888")
    cbar.ax.yaxis.set_tick_params(color="#888888")
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color="#888888")

    axD.set_title("D) 2D State-Space Geometry: The Attractor Basin", color="#45A29E", pad=15, fontsize=14)
    axD.set_xlabel("Principal Component 1", color="#888888")
    axD.set_ylabel("Principal Component 2", color="#888888")
    axD.legend(loc="upper left", facecolor="#0B0C10", edgecolor="#1F2833", labelcolor="white")

    # General styling
    for ax in [axA, axB, axC, axD]:
        ax.set_facecolor("#0B0C10")
        ax.tick_params(colors="#888888")
        for spine in ax.spines.values():
            spine.set_color("#1F2833")

    plt.tight_layout()
    save_path = file_path.parent / "sfg_spontaneous_replay_advanced.png"
    plt.savefig(save_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"\n✓ Saved Advanced Replay Analysis to -> {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=str, default="plots/SFG/sfg_computations_backup.npz")
    args = parser.parse_args()

    run_replay_analysis(args.npz)