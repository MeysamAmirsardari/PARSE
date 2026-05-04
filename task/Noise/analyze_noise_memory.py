#!/usr/bin/env python3
"""
analyze_noise_memory.py — Publication-quality analysis of SORN noise memory.
==============================================================================

Reads ``.npz`` files produced by ``noise_task.py`` and generates four
mechanistic analyses with Nature-style figures:

    A. **Repetition Suppression** — Population firing-rate aligned to
       stimulus onset, demonstrating that the evoked response to RN
       diminishes over trials (habituation), replicating the songbird
       NCM physiology (Lu, Fishbein et al.).

    B. **Selective Consistency** — Trial-to-trial reliability of the
       network's state trajectory, showing that the SORN becomes
       specifically consistent for the RN attractor (Goto & Kitajo 2024).

    C. **State-Space Bifurcation (PCA)** — Low-dimensional projection
       of network states during noise presentation, revealing the
       separation of RN vs. N trajectories.

    D. **Synaptic Assembly Carving** — Analysis of W_EE recurrent
       weights, demonstrating that STDP carved a specific sub-network
       (engram) for the repeated noise.

All figures use the publication standard: no top/right spines, minimal
tick marks, high-resolution vector output.

Usage
-----
    python analyze_noise_memory.py results/repeated_noise/noise_pRN0.20_seed42.npz
    python analyze_noise_memory.py results/repeated_noise/*.npz  # batch
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from scipy.stats import sem, mannwhitneyu
from sklearn.decomposition import PCA


# ──────────────────────────────────────────────────────────────────────
#  Global Plotting Style (Nature / J. Neurosci. standard)
# ──────────────────────────────────────────────────────────────────────

_PALETTE = {
    "RN": "#D64933",       # warm red
    "N": "#4A90D9",        # steel blue
    "RN_light": "#F2A999",
    "N_light": "#A3C4E9",
    "engram": "#2E8B57",   # sea-green for engram subpop
    "baseline": "#888888",
    "accent": "#7B2D8E",   # violet accent
}

_FONTSIZE = {"title": 11, "label": 9, "tick": 7, "legend": 7, "panel": 14}


def _setup_style() -> None:
    """Configure matplotlib for publication figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": _FONTSIZE["label"],
        "axes.labelsize": _FONTSIZE["label"],
        "axes.titlesize": _FONTSIZE["title"],
        "xtick.labelsize": _FONTSIZE["tick"],
        "ytick.labelsize": _FONTSIZE["tick"],
        "legend.fontsize": _FONTSIZE["legend"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": 1.2,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.transparent": False,
        "figure.facecolor": "white",
    })


def _despine(ax: plt.Axes) -> None:
    """Remove top and right spines (idempotent)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _panel_label(ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.08) -> None:
    """Add a bold panel label (A, B, C, …) to an axis."""
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=_FONTSIZE["panel"], fontweight="bold",
        va="top", ha="left",
    )


# ──────────────────────────────────────────────────────────────────────
#  Data Loader
# ──────────────────────────────────────────────────────────────────────

def load_experiment(path: str) -> Dict[str, NDArray]:
    """Load an ``.npz`` experiment file into a flat dict.

    Returns
    -------
    data : dict
        Keys mirror the ``np.savez_compressed`` call in
        ``noise_task.py``; arrays are loaded eagerly.
    """
    d = dict(np.load(path, allow_pickle=True))
    return d


# ──────────────────────────────────────────────────────────────────────
#  Analysis A: Repetition Suppression
# ──────────────────────────────────────────────────────────────────────

def compute_repetition_suppression(
    data: Dict[str, NDArray],
) -> Dict[str, NDArray]:
    """Compute mean population firing rate per trial, stratified by type.

    For each trial in Phase 1, the population firing rate is the mean
    of ``x(t)`` across all N_E neurons during the tone presentation
    (onset to offset).

    Returns
    -------
    dict
        ``'rn_rates'``  — 1-D array of mean firing rates for RN trials
        ``'n_rates'``   — 1-D array of mean firing rates for N trials
        ``'rn_trial_indices'`` — which Phase-1 trials were RN
        ``'n_trial_indices'``  — which Phase-1 trials were N
        ``'rn_cumulative'``    — cumulative RN presentation number
    """
    states = data["exposure_states"]
    types = data["trial_types"]
    onsets = data["trial_onsets"].astype(int)
    offsets = data["trial_offsets"].astype(int)
    rn_counts = data["trial_rn_counts"].astype(int)

    rn_rates, n_rates = [], []
    rn_indices, n_indices = [], []
    rn_cumulative = []

    for i in range(len(types)):
        t_type = str(types[i])
        on, off = onsets[i], offsets[i]

        # Clip to array bounds
        on = max(0, on)
        off = min(off, states.shape[0])
        if off <= on:
            continue

        # Mean population rate during this trial's tone
        rate = states[on:off].mean()

        if t_type == "RN":
            rn_rates.append(rate)
            rn_indices.append(i)
            rn_cumulative.append(rn_counts[i])
        else:
            n_rates.append(rate)
            n_indices.append(i)

    return {
        "rn_rates": np.array(rn_rates),
        "n_rates": np.array(n_rates),
        "rn_trial_indices": np.array(rn_indices),
        "n_trial_indices": np.array(n_indices),
        "rn_cumulative": np.array(rn_cumulative),
    }


def _sliding_mean(arr: NDArray, window: int = 5) -> NDArray:
    """Causal sliding-window average for smoothing."""
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    # Pad with the first value to avoid edge artefacts
    padded = np.concatenate([np.full(window - 1, arr[0]), arr])
    return np.convolve(padded, kernel, mode="valid")


# ──────────────────────────────────────────────────────────────────────
#  Analysis B: Selective Consistency
# ──────────────────────────────────────────────────────────────────────

def compute_selective_consistency(
    data: Dict[str, NDArray],
    metric: str = "cosine",
) -> Dict[str, NDArray]:
    """Compute trial-to-trial state-trajectory consistency.

    For RN trials (Phase 2): compute pairwise distances between the
    state trajectory X(t) across all pairs of RN presentations.  A
    lower distance indicates higher consistency — the network produces
    a more stereotyped response.

    For N trials: the same computation serves as a control.

    The **Selective Consistency Index (SCI)** is defined as::

        SCI = 1 − mean_distance(RN pairs) / mean_distance(N pairs)

    When SCI > 0, the network is more consistent for RN than N.

    Parameters
    ----------
    metric : str
        Distance metric for ``scipy.spatial.distance.cdist``.
        ``'cosine'``, ``'euclidean'``, or ``'correlation'``.

    Returns
    -------
    dict
        ``'rn_dists'``   — pairwise distances for RN trajectories
        ``'n_dists'``    — pairwise distances for N trajectories
        ``'sci'``        — Selective Consistency Index (scalar)
        ``'rn_mean_dist_per_timestep'`` — (tone_dur,) mean distance
        ``'n_mean_dist_per_timestep'``  — (tone_dur,) mean distance
    """
    rn_states = data["rn_states"]  # (n_rn, tone_dur, N_E)
    n_states = data["n_states"]    # (n_n, tone_dur, N_E)

    n_rn, tone_dur, N_E = rn_states.shape
    n_n = n_states.shape[0]

    def _pairwise_trajectory_distance(
        states_3d: NDArray,
    ) -> Tuple[NDArray, NDArray]:
        """Compute mean pairwise distance across trial pairs.

        Parameters
        ----------
        states_3d : (n_trials, tone_dur, N_E)

        Returns
        -------
        flat_dists : 1-D array of all pairwise distances (flattened
                     upper triangle of the distance matrix, averaged
                     across time).
        per_timestep : (tone_dur,) mean distance at each time-step.
        """
        n_trials = states_3d.shape[0]
        td = states_3d.shape[1]

        # Flatten each trial's trajectory into a single vector
        # for a global distance measurement
        flat = states_3d.reshape(n_trials, -1)  # (n_trials, tone_dur * N_E)
        D = cdist(flat, flat, metric=metric)
        iu = np.triu_indices(n_trials, k=1)
        flat_dists = D[iu]

        # Per-timestep distances
        per_t = np.zeros(td)
        for t in range(td):
            Dt = cdist(
                states_3d[:, t, :], states_3d[:, t, :], metric=metric
            )
            per_t[t] = Dt[iu].mean() if len(iu[0]) > 0 else 0.0

        return flat_dists, per_t

    rn_flat, rn_per_t = _pairwise_trajectory_distance(rn_states)
    n_flat, n_per_t = _pairwise_trajectory_distance(n_states)

    # Selective Consistency Index
    rn_mean = rn_flat.mean() if len(rn_flat) > 0 else 0.0
    n_mean = n_flat.mean() if len(n_flat) > 0 else 1e-12
    sci = 1.0 - rn_mean / max(n_mean, 1e-12)

    return {
        "rn_dists": rn_flat,
        "n_dists": n_flat,
        "sci": sci,
        "rn_mean_dist_per_timestep": rn_per_t,
        "n_mean_dist_per_timestep": n_per_t,
    }


# ──────────────────────────────────────────────────────────────────────
#  Analysis C: State-Space Bifurcation (PCA)
# ──────────────────────────────────────────────────────────────────────

def compute_pca_trajectories(
    data: Dict[str, NDArray],
    n_components: int = 3,
) -> Dict[str, NDArray]:
    """Project RN and N state trajectories into PCA space.

    PCA is fit on the concatenation of all noise states (both RN and N
    from Phase 2) to find a shared low-dimensional embedding.  Then,
    mean trajectories are computed for each condition.

    Parameters
    ----------
    n_components : int
        Number of PCA dimensions.

    Returns
    -------
    dict
        ``'rn_mean_traj'`` — (tone_dur, n_components) mean RN trajectory
        ``'n_mean_traj'``  — (tone_dur, n_components) mean N trajectory
        ``'rn_all_traj'``  — (n_rn, tone_dur, n_components)
        ``'n_all_traj'``   — (n_n, tone_dur, n_components)
        ``'explained_var'``— (n_components,) variance explained
        ``'pca'``          — fitted PCA object
    """
    rn_states = data["rn_states"]  # (n_rn, tone_dur, N_E)
    n_states = data["n_states"]    # (n_n, tone_dur, N_E)

    # Concatenate all states for PCA fitting
    all_states = np.vstack([
        rn_states.reshape(-1, rn_states.shape[-1]),
        n_states.reshape(-1, n_states.shape[-1]),
    ])

    pca = PCA(n_components=n_components)
    pca.fit(all_states)

    # Project each trial's trajectory
    n_rn, tone_dur, N_E = rn_states.shape
    n_n = n_states.shape[0]

    rn_proj = np.zeros((n_rn, tone_dur, n_components))
    for i in range(n_rn):
        rn_proj[i] = pca.transform(rn_states[i])

    n_proj = np.zeros((n_n, tone_dur, n_components))
    for i in range(n_n):
        n_proj[i] = pca.transform(n_states[i])

    return {
        "rn_mean_traj": rn_proj.mean(axis=0),
        "n_mean_traj": n_proj.mean(axis=0),
        "rn_all_traj": rn_proj,
        "n_all_traj": n_proj,
        "explained_var": pca.explained_variance_ratio_,
        "pca": pca,
    }


# ──────────────────────────────────────────────────────────────────────
#  Analysis D: Synaptic Assembly Carving
# ──────────────────────────────────────────────────────────────────────

def compute_synaptic_assembly(
    data: Dict[str, NDArray],
    top_fraction: float = 0.2,
) -> Dict[str, object]:
    """Identify the RN-responsive engram and measure its synaptic carving.

    Method
    ------
    1. Compute each neuron's mean firing rate during RN trials (Phase 2).
    2. Rank neurons by their RN responsiveness.
    3. Select the top ``top_fraction`` as the "engram" sub-population.
    4. Compare the mean recurrent weight among engram neurons
       vs. the rest (baseline), both pre- and post-exposure.

    Parameters
    ----------
    top_fraction : float
        Fraction of neurons deemed "engram" (most RN-responsive).

    Returns
    -------
    dict
        ``'engram_idx'``      — indices of engram neurons
        ``'baseline_idx'``    — indices of baseline neurons
        ``'w_engram_pre'``    — mean W_EE within engram, pre-exposure
        ``'w_engram_post'``   — mean W_EE within engram, post-exposure
        ``'w_baseline_pre'``  — mean W_EE within baseline, pre-exposure
        ``'w_baseline_post'`` — mean W_EE within baseline, post-exposure
        ``'w_cross_pre'``     — mean W_EE engram→baseline, pre-exposure
        ``'w_cross_post'``    — mean W_EE engram→baseline, post-exposure
        ``'rn_neuron_rates'`` — per-neuron mean rate during RN
        ``'n_neuron_rates'``  — per-neuron mean rate during N
    """
    rn_states = data["rn_states"]  # (n_rn, tone_dur, N_E)
    n_states = data["n_states"]
    W_pre = data["W_EE_pre"]
    W_post = data["W_EE_post"]
    mask = data["mask_EE"]

    N_E = W_pre.shape[0]
    n_engram = max(1, int(top_fraction * N_E))

    # Per-neuron mean firing rate during RN and N
    rn_neuron_rates = rn_states.mean(axis=(0, 1))  # (N_E,)
    n_neuron_rates = n_states.mean(axis=(0, 1))

    # Rank neurons by RN responsiveness
    ranked = np.argsort(rn_neuron_rates)[::-1]
    engram_idx = ranked[:n_engram]
    baseline_idx = ranked[n_engram:]

    def _subpop_mean(W: NDArray, idx: NDArray) -> float:
        """Mean weight in the sub-matrix W[idx, :][:, idx] where mask > 0."""
        sub = W[np.ix_(idx, idx)]
        sub_mask = mask[np.ix_(idx, idx)]
        active = sub[sub_mask > 0]
        return float(active.mean()) if len(active) > 0 else 0.0

    def _cross_mean(W: NDArray, src: NDArray, tgt: NDArray) -> float:
        """Mean weight from src to tgt sub-populations."""
        sub = W[np.ix_(tgt, src)]
        sub_mask = mask[np.ix_(tgt, src)]
        active = sub[sub_mask > 0]
        return float(active.mean()) if len(active) > 0 else 0.0

    return {
        "engram_idx": engram_idx,
        "baseline_idx": baseline_idx,
        "w_engram_pre": _subpop_mean(W_pre, engram_idx),
        "w_engram_post": _subpop_mean(W_post, engram_idx),
        "w_baseline_pre": _subpop_mean(W_pre, baseline_idx),
        "w_baseline_post": _subpop_mean(W_post, baseline_idx),
        "w_cross_pre": _cross_mean(W_pre, engram_idx, baseline_idx),
        "w_cross_post": _cross_mean(W_post, engram_idx, baseline_idx),
        "rn_neuron_rates": rn_neuron_rates,
        "n_neuron_rates": n_neuron_rates,
    }


# ──────────────────────────────────────────────────────────────────────
#  Composite Figure
# ──────────────────────────────────────────────────────────────────────

def plot_composite_figure(
    data: Dict[str, NDArray],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Generate the four-panel publication figure.

    Parameters
    ----------
    data : dict
        Loaded ``.npz`` data.
    save_path : str or None
        If given, save figure to this path (PDF/PNG/SVG).

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    _setup_style()

    # ── Compute all analyses ─────────────────────────────────
    rep_supp = compute_repetition_suppression(data)
    sel_cons = compute_selective_consistency(data, metric="cosine")
    pca_res = compute_pca_trajectories(data, n_components=3)
    assembly = compute_synaptic_assembly(data, top_fraction=0.2)

    # ── Figure layout ────────────────────────────────────────
    fig = plt.figure(figsize=(7.2, 7.5))  # single-column J. Neurosci.
    gs = gridspec.GridSpec(
        2, 2, figure=fig, hspace=0.45, wspace=0.40,
        left=0.10, right=0.95, top=0.94, bottom=0.06,
    )

    # ═════════════════════════════════════════════════════════
    #  Panel A — Repetition Suppression
    # ═════════════════════════════════════════════════════════
    ax_a = fig.add_subplot(gs[0, 0])
    _panel_label(ax_a, "A")

    rn_r = rep_supp["rn_rates"]
    n_r = rep_supp["n_rates"]

    # Smooth for visualisation
    window = max(3, len(rn_r) // 15)
    rn_smooth = _sliding_mean(rn_r, window)
    n_smooth = _sliding_mean(n_r, window)

    ax_a.plot(
        np.arange(len(rn_smooth)), rn_smooth,
        color=_PALETTE["RN"], label="Repeated (RN)", zorder=3,
    )
    ax_a.plot(
        np.arange(len(n_smooth)), n_smooth,
        color=_PALETTE["N"], label="Novel (N)", zorder=2,
    )
    # Individual RN trials as faint dots
    ax_a.scatter(
        np.arange(len(rn_r)), rn_r,
        s=6, alpha=0.25, color=_PALETTE["RN_light"], zorder=1,
        edgecolors="none",
    )
    ax_a.set_xlabel("Trial number (within type)")
    ax_a.set_ylabel("Population firing rate")
    ax_a.set_title("Repetition Suppression")
    ax_a.legend(frameon=False, loc="upper right")
    _despine(ax_a)

    # ═════════════════════════════════════════════════════════
    #  Panel B — Selective Consistency
    # ═════════════════════════════════════════════════════════
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "B")

    time_axis = np.arange(len(sel_cons["rn_mean_dist_per_timestep"]))
    ax_b.plot(
        time_axis, sel_cons["rn_mean_dist_per_timestep"],
        color=_PALETTE["RN"], label="RN pairs",
    )
    ax_b.plot(
        time_axis, sel_cons["n_mean_dist_per_timestep"],
        color=_PALETTE["N"], label="N pairs",
    )
    ax_b.fill_between(
        time_axis, sel_cons["rn_mean_dist_per_timestep"],
        alpha=0.15, color=_PALETTE["RN"],
    )
    ax_b.fill_between(
        time_axis, sel_cons["n_mean_dist_per_timestep"],
        alpha=0.10, color=_PALETTE["N"],
    )
    ax_b.set_xlabel("Time within stimulus (steps)")
    ax_b.set_ylabel(f"Pairwise cosine distance")
    ax_b.set_title(f"Selective Consistency  (SCI = {sel_cons['sci']:.3f})")
    ax_b.legend(frameon=False, loc="upper right")
    _despine(ax_b)

    # Inset: box plot of flat distances
    ax_b_inset = ax_b.inset_axes([0.55, 0.55, 0.40, 0.38])
    bp = ax_b_inset.boxplot(
        [sel_cons["rn_dists"], sel_cons["n_dists"]],
        labels=["RN", "N"],
        widths=0.5,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.0),
        flierprops=dict(markersize=2),
    )
    bp["boxes"][0].set_facecolor(_PALETTE["RN_light"])
    bp["boxes"][1].set_facecolor(_PALETTE["N_light"])
    ax_b_inset.set_ylabel("Distance", fontsize=6)
    ax_b_inset.tick_params(labelsize=5)
    _despine(ax_b_inset)

    # Mann–Whitney U test
    if len(sel_cons["rn_dists"]) > 1 and len(sel_cons["n_dists"]) > 1:
        stat, pval = mannwhitneyu(
            sel_cons["rn_dists"], sel_cons["n_dists"],
            alternative="less",
        )
        sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "n.s."
        ax_b_inset.set_title(f"p = {pval:.1e} {sig}", fontsize=5, pad=2)

    # ═════════════════════════════════════════════════════════
    #  Panel C — PCA State-Space Bifurcation
    # ═════════════════════════════════════════════════════════
    ax_c = fig.add_subplot(gs[1, 0])
    _panel_label(ax_c, "C")

    rn_traj = pca_res["rn_mean_traj"]  # (tone_dur, 3)
    n_traj = pca_res["n_mean_traj"]

    # Plot individual RN trajectories (faint)
    for i in range(min(pca_res["rn_all_traj"].shape[0], 20)):
        ax_c.plot(
            pca_res["rn_all_traj"][i, :, 0],
            pca_res["rn_all_traj"][i, :, 1],
            color=_PALETTE["RN_light"], alpha=0.15, lw=0.5, zorder=1,
        )
    # Plot individual N trajectories (faint)
    for i in range(min(pca_res["n_all_traj"].shape[0], 20)):
        ax_c.plot(
            pca_res["n_all_traj"][i, :, 0],
            pca_res["n_all_traj"][i, :, 1],
            color=_PALETTE["N_light"], alpha=0.15, lw=0.5, zorder=1,
        )

    # Mean trajectories (bold)
    ax_c.plot(
        rn_traj[:, 0], rn_traj[:, 1],
        color=_PALETTE["RN"], lw=2.0, label="RN mean", zorder=4,
    )
    ax_c.plot(
        n_traj[:, 0], n_traj[:, 1],
        color=_PALETTE["N"], lw=2.0, label="N mean", zorder=3,
    )

    # Onset markers
    ax_c.scatter(
        rn_traj[0, 0], rn_traj[0, 1],
        marker="o", s=40, color=_PALETTE["RN"], edgecolors="black",
        linewidths=0.5, zorder=5,
    )
    ax_c.scatter(
        n_traj[0, 0], n_traj[0, 1],
        marker="o", s=40, color=_PALETTE["N"], edgecolors="black",
        linewidths=0.5, zorder=5,
    )

    ev = pca_res["explained_var"]
    ax_c.set_xlabel(f"PC 1 ({ev[0]*100:.1f}%)")
    ax_c.set_ylabel(f"PC 2 ({ev[1]*100:.1f}%)")
    ax_c.set_title("State-Space Trajectories (PCA)")
    ax_c.legend(frameon=False, fontsize=6, loc="upper left")
    _despine(ax_c)

    # ═════════════════════════════════════════════════════════
    #  Panel D — Synaptic Assembly Carving
    # ═════════════════════════════════════════════════════════
    ax_d = fig.add_subplot(gs[1, 1])
    _panel_label(ax_d, "D")

    # Bar chart: engram vs baseline, pre vs post
    conditions = ["Engram\npre", "Engram\npost", "Baseline\npre", "Baseline\npost"]
    values = [
        assembly["w_engram_pre"],
        assembly["w_engram_post"],
        assembly["w_baseline_pre"],
        assembly["w_baseline_post"],
    ]
    colours = [
        _PALETTE["engram"],
        _PALETTE["engram"],
        _PALETTE["baseline"],
        _PALETTE["baseline"],
    ]
    alphas = [0.5, 1.0, 0.5, 1.0]

    bars = ax_d.bar(
        np.arange(len(conditions)), values,
        color=colours, alpha=1.0, edgecolor="black", linewidth=0.5,
        width=0.65,
    )
    # Set individual alphas
    for bar, a in zip(bars, alphas):
        bar.set_alpha(a)

    ax_d.set_xticks(np.arange(len(conditions)))
    ax_d.set_xticklabels(conditions, fontsize=7)
    ax_d.set_ylabel("Mean $W_{EE}$")
    ax_d.set_title("Synaptic Assembly Carving")
    _despine(ax_d)

    # Annotate the change
    delta_eng = assembly["w_engram_post"] - assembly["w_engram_pre"]
    delta_base = assembly["w_baseline_post"] - assembly["w_baseline_pre"]
    ax_d.annotate(
        f"Δ = {delta_eng:+.4f}",
        xy=(0.5, max(values[:2]) + 0.001),
        ha="center", fontsize=6, color=_PALETTE["engram"],
    )
    ax_d.annotate(
        f"Δ = {delta_base:+.4f}",
        xy=(2.5, max(values[2:]) + 0.001),
        ha="center", fontsize=6, color=_PALETTE["baseline"],
    )

    # ── Suptitle with experiment metadata ────────────────────
    prob_rn = float(data.get("cfg_prob_rn", 0.0))
    n_exp = int(data.get("cfg_n_exposure_trials", 0))
    seed = int(data.get("cfg_seed", 0))
    fig.suptitle(
        f"SORN Repeated-Noise Memory  "
        f"(P(RN)={prob_rn:.2f},  {n_exp} exposure trials,  seed={seed})",
        fontsize=10, fontweight="bold", y=0.99,
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path))
        print(f"  [Figure] Saved → {save_path}")

    return fig


# ──────────────────────────────────────────────────────────────────────
#  Supplementary: Temporal Consistency Time-Course During Exposure
# ──────────────────────────────────────────────────────────────────────

def plot_consistency_timecourse(
    data: Dict[str, NDArray],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot how RN consistency evolves over the exposure phase.

    Groups RN trials in Phase 1 into early, middle, and late thirds,
    then computes the within-group state variance to show progressive
    stabilisation.
    """
    _setup_style()

    states = data["exposure_states"]
    types = data["trial_types"]
    onsets = data["trial_onsets"].astype(int)
    offsets = data["trial_offsets"].astype(int)

    # Collect RN trial states
    rn_trial_states = []
    tone_dur = int(data.get("cfg_tone_dur", 50))

    for i in range(len(types)):
        if str(types[i]) != "RN":
            continue
        on, off = onsets[i], offsets[i]
        on = max(0, on)
        off = min(off, states.shape[0])
        if off - on < tone_dur:
            continue
        rn_trial_states.append(states[on:on + tone_dur])

    if len(rn_trial_states) < 6:
        print("  [Warning] Too few RN trials for consistency time-course.")
        fig, ax = plt.subplots(1, 1, figsize=(4, 3))
        ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center",
                transform=ax.transAxes)
        return fig

    rn_arr = np.array(rn_trial_states)  # (n_rn_trials, tone_dur, N_E)
    n_rn = rn_arr.shape[0]
    third = n_rn // 3

    groups = {
        "Early (1st third)": rn_arr[:third],
        "Middle": rn_arr[third:2 * third],
        "Late (3rd third)": rn_arr[2 * third:],
    }

    fig, ax = plt.subplots(1, 1, figsize=(4.5, 3.2))
    colours = [_PALETTE["N"], _PALETTE["accent"], _PALETTE["RN"]]

    for idx, (label, grp) in enumerate(groups.items()):
        # Within-group variance per timestep
        variance = grp.var(axis=0).mean(axis=1)  # (tone_dur,)
        ax.plot(
            np.arange(tone_dur), variance,
            color=colours[idx], label=label, lw=1.5,
        )

    ax.set_xlabel("Time within stimulus (steps)")
    ax.set_ylabel("Mean cross-trial variance")
    ax.set_title("RN Consistency Stabilises Over Exposure")
    ax.legend(frameon=False, fontsize=7)
    _despine(ax)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path))
        print(f"  [Figure] Saved → {save_path}")

    return fig


# ──────────────────────────────────────────────────────────────────────
#  Supplementary: Weight Matrix Visualisation
# ──────────────────────────────────────────────────────────────────────

def plot_weight_matrices(
    data: Dict[str, NDArray],
    assembly: Dict[str, object],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Side-by-side W_EE heatmaps (pre vs post), sorted by engram membership."""
    _setup_style()

    engram_idx = assembly["engram_idx"]
    baseline_idx = assembly["baseline_idx"]
    sorted_idx = np.concatenate([engram_idx, baseline_idx])

    W_pre = data["W_EE_pre"][np.ix_(sorted_idx, sorted_idx)]
    W_post = data["W_EE_post"][np.ix_(sorted_idx, sorted_idx)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.2))

    vmax = max(W_pre.max(), W_post.max())
    im1 = ax1.imshow(W_pre, cmap="inferno", aspect="auto", vmin=0, vmax=vmax)
    ax1.set_title("$W_{EE}$ Pre-Exposure")
    ax1.axhline(len(engram_idx) - 0.5, color="white", lw=0.8, ls="--")
    ax1.axvline(len(engram_idx) - 0.5, color="white", lw=0.8, ls="--")

    im2 = ax2.imshow(W_post, cmap="inferno", aspect="auto", vmin=0, vmax=vmax)
    ax2.set_title("$W_{EE}$ Post-Exposure")
    ax2.axhline(len(engram_idx) - 0.5, color="white", lw=0.8, ls="--")
    ax2.axvline(len(engram_idx) - 0.5, color="white", lw=0.8, ls="--")

    for ax in (ax1, ax2):
        ax.set_xlabel("Pre-synaptic neuron")
        ax.set_ylabel("Post-synaptic neuron")

    fig.colorbar(im2, ax=[ax1, ax2], shrink=0.8, label="Weight")
    fig.suptitle(
        "Engram Sub-Network Carving (sorted: engram | baseline)",
        fontsize=9, fontweight="bold",
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path))
        print(f"  [Figure] Saved → {save_path}")

    return fig


# ──────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Analyse SORN repeated-noise experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "npz_files",
        nargs="+",
        help="One or more .npz files from noise_task.py",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="results/repeated_noise/figures",
        help="Output directory for figures",
    )
    p.add_argument(
        "--format",
        type=str,
        default="pdf",
        choices=["pdf", "png", "svg"],
        help="Figure output format",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for npz_path in args.npz_files:
        stem = Path(npz_path).stem
        print(f"\n{'═' * 65}")
        print(f"  Analysing: {npz_path}")
        print(f"{'═' * 65}")

        data = load_experiment(npz_path)

        # Print summary statistics
        rep = compute_repetition_suppression(data)
        cons = compute_selective_consistency(data)
        asm = compute_synaptic_assembly(data)

        print(f"\n  ── Summary Statistics ──")
        print(f"  Mean RN firing rate : {rep['rn_rates'].mean():.4f} "
              f"(± {sem(rep['rn_rates']):.4f})")
        print(f"  Mean N  firing rate : {rep['n_rates'].mean():.4f} "
              f"(± {sem(rep['n_rates']):.4f})")
        print(f"  Selective Consistency Index (SCI) : {cons['sci']:.4f}")
        print(f"  W_EE engram  Δ : "
              f"{asm['w_engram_post'] - asm['w_engram_pre']:+.5f}")
        print(f"  W_EE baseline Δ: "
              f"{asm['w_baseline_post'] - asm['w_baseline_pre']:+.5f}")

        # Main composite figure
        fig_main = plot_composite_figure(
            data,
            save_path=str(out_dir / f"{stem}_composite.{args.format}"),
        )
        plt.close(fig_main)

        # Supplementary: consistency time-course
        fig_tc = plot_consistency_timecourse(
            data,
            save_path=str(out_dir / f"{stem}_consistency_timecourse.{args.format}"),
        )
        plt.close(fig_tc)

        # Supplementary: weight matrices
        fig_wm = plot_weight_matrices(
            data, asm,
            save_path=str(out_dir / f"{stem}_weight_matrices.{args.format}"),
        )
        plt.close(fig_wm)

    print(f"\n  All analyses complete.  Figures → {out_dir}/")


if __name__ == "__main__":
    main()
