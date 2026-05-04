"""
sorn.plotting — Post-hoc analysis and visualisation.
======================================================

Standalone functions that take a trained SORN + task and produce
publication-quality figures.  None of these mutate the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

if TYPE_CHECKING:
    from sorn.model import SORN
    from sorn.tasks import BaseTask


def plot_network_analysis(
    sorn: "SORN",
    task: "BaseTask",
    n_steps: int = 2000,
    save_path: Optional[Path] = None,
) -> None:
    """Four-panel diagnostic figure (cf. Figs. 4–5 of the paper).

    A) Raster plot of 50 excitatory neurons
    B) W^{EE} weight distribution
    C) Per-neuron firing rate distribution
    D) Excitatory threshold distribution
    """
    symbols, inputs = task.generate_sequence(n_steps)
    raster = np.zeros((n_steps, sorn.N_E))
    rates = np.zeros(sorn.N_E, dtype=np.float64)

    for i in range(n_steps):
        sorn.forward(inputs[i], plastic=False)
        raster[i] = sorn.x.copy()
        rates += sorn.x

    rates /= n_steps

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"SORN Network Analysis  (N_E={sorn.N_E}, n={getattr(task, 'n', '?')})",
        fontsize=14,
        fontweight="bold",
    )

    # A — Raster
    ax = axes[0, 0]
    n_neurons_show = min(50, sorn.N_E)
    t_show = min(500, n_steps)
    sub = raster[-t_show:, :n_neurons_show].T
    ax.imshow(sub, aspect="auto", cmap="binary", interpolation="none")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Neuron index")
    ax.set_title(f"A) Raster Plot (last {t_show} steps, {n_neurons_show} neurons)")

    # B — Weight distribution
    ax = axes[0, 1]
    w_active = sorn.W_EE[sorn.mask_EE > 0]
    if len(w_active) > 0:
        ax.hist(w_active, bins=50, color="steelblue", edgecolor="white", alpha=0.85)
        ax.axvline(
            w_active.mean(), color="red", ls="--",
            label=f"mean = {w_active.mean():.4f}",
        )
    ax.set_xlabel("Weight")
    ax.set_ylabel("Count")
    ax.set_title("B) W^{EE} Distribution")
    ax.legend(fontsize=9)

    # C — Firing rate distribution
    ax = axes[1, 0]
    ax.hist(rates, bins=30, color="coral", edgecolor="white", alpha=0.85)
    ax.axvline(sorn.H_IP, color="green", ls="--", label=f"H_IP = {sorn.H_IP:.3f}")
    ax.set_xlabel("Firing rate")
    ax.set_ylabel("# Neurons")
    ax.set_title("C) Firing Rate Distribution (cf. Fig. 5E)")
    ax.legend(fontsize=9)

    # D — Threshold distribution
    ax = axes[1, 1]
    ax.hist(sorn.T_E, bins=30, color="mediumpurple", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Threshold T^E")
    ax.set_ylabel("# Neurons")
    ax.set_title("D) Excitatory Threshold Distribution")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"  [Plot] Saved network analysis → {save_path}")
    plt.close(fig)


def plot_scaling_comparison(
    n_values: List[int],
    sorn_perfs: List[float],
    static_perfs: List[float],
    save_path: Optional[Path] = None,
) -> None:
    """Performance-vs-difficulty line plot (cf. Figure 2A)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(n_values, sorn_perfs, "go-", lw=2, ms=8, label="SORN")
    ax.plot(n_values, static_perfs, "bs-", lw=2, ms=8, label="Static Reservoir")
    ax.set_xlabel("Task difficulty n", fontsize=12)
    ax.set_ylabel("Normalised Performance", fontsize=12)
    ax.set_title(
        "SORN vs Static Reservoir — Counting Task\n(cf. Figure 2A, Lazar et al. 2009)",
        fontsize=13,
    )
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"  [Plot] Saved scaling comparison → {save_path}")
    plt.close(fig)
