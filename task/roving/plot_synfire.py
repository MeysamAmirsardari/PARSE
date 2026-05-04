#!/usr/bin/env python3
"""
task/roving/plot_synfire.py
============================
Publication-ready visualization of SORN Roving Oddball synfire-chain
dynamics and prediction error signals.

Generates three figures:
  fig_synfire_topology_*.png   — 2x2: Full Topology (Sensory + Hidden)
  fig_synfire_mechanics_*.png  — 2x2: Hidden-layer mechanics & PE signal
  fig_synfire_sensory_dW_*.png — 3-panel: Sensory heatmaps + dW matrix

Usage
-----
  python plot_synfire.py results/roving/roving_*.npz
  python plot_synfire.py results/roving/roving_*.npz --zscore
  python plot_synfire.py results/roving/roving_*.npz --plot-dir plots
"""

from __future__ import annotations

import sys
import argparse
from datetime import datetime
from pathlib import Path
from typing import Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ==================================================================
#  STYLE — clean white academic theme
# ==================================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SIGMA_LFP = 15.0          # Gaussian smoothing σ for LFP proxy
TONE_LETTERS = list("ABCDE")
TONE_COLORS = {"A": "#e41a1c", "B": "#377eb8", "C": "#4daf4a",
               "D": "#ff7f00", "E": "#984ea3"}


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ==================================================================
#  PARADIGM LABELLING
# ==================================================================

def build_paradigm_labels(deviant_tone_pos: int) -> Tuple[str, str, list]:
    """Build the correct temporal tone labels for the roving paradigm.

    Convention (from the user):
        Standard word is ALWAYS "ABC" (A=1st, B=2nd, C=3rd position).
        dev at 3rd: ABC (std) -> ABD/ABE  → paradigm "ABX"
        dev at 2nd: ABC (std) -> ADC/AEC  → paradigm "AXC"
        dev at 1st: ABC (std) -> DBC/EBC  → paradigm "XBC"

    Returns
    -------
    std_label   : "ABC"
    paradigm    : e.g. "ABX", "AXC", "XBC"
    tone_labels : 3-element list of temporal labels, e.g. ["A", "B", "X"]
    """
    base = list("ABC")
    paradigm = list("ABC")
    paradigm[deviant_tone_pos - 1] = "X"
    return "ABC", "".join(paradigm), base


# ==================================================================
#  DATA LOADING & PRE-PROCESSING
# ==================================================================

def load_data(path: str) -> dict:
    return dict(np.load(path, allow_pickle=True))


def smooth_pots(
    pots: NDArray,
    pre_stim_ms: int,
    do_zscore: bool = False,
) -> NDArray:
    """Gaussian-smooth (and optionally z-score) membrane potentials.

    Parameters
    ----------
    pots       : (n_seqs, T, N_E)
    do_zscore  : if True, z-score relative to pre-stimulus baseline.
                 if False, return raw smoothed potentials.
    """
    smoothed = gaussian_filter1d(pots.astype(np.float64), sigma=SIGMA_LFP, axis=1)
    if not do_zscore:
        return smoothed
    baseline = smoothed[:, :pre_stim_ms, :]
    mu = baseline.mean(axis=(0, 1), keepdims=True)
    sd = baseline.std(axis=(0, 1), keepdims=True) + 1e-9
    return (smoothed - mu) / sd


# ==================================================================
#  NEURON SORTING
# ==================================================================

def get_sensory_hidden(W_EU: NDArray) -> Tuple[NDArray, NDArray]:
    input_strength = np.sum(np.abs(W_EU), axis=0)
    sensory_idx = np.where(input_strength > 0)[0]
    hidden_idx = np.where(input_strength == 0)[0]
    return sensory_idx, hidden_idx


def assign_neurons_to_tones(
    data: dict,
) -> Tuple[dict, NDArray]:
    """Assign each neuron to tone A–E using pattern_X masks (ground truth).

    Returns tone_neurons dict {0:idx_array,...} and neuron_tone array.
    """
    N_E = int(data["N_E"])
    neuron_tone = np.full(N_E, -1, dtype=int)
    tone_neurons = {}
    for t_idx, letter in enumerate(TONE_LETTERS):
        key = f"pattern_{letter}"
        if key in data:
            idx = np.where(np.abs(data[key]) > 0)[0]
        else:
            idx = np.array([], dtype=int)
        tone_neurons[t_idx] = idx
        neuron_tone[idx] = t_idx
    return tone_neurons, neuron_tone


def sort_sensory_by_tone_groups(
    tone_neurons: dict,
    reference_trial: NDArray,   # (T, N_E) — late adapted trial
    pre_stim_ms: int,
    stim_steps: int,
) -> Tuple[NDArray, list]:
    """Sort sensory neurons grouped by tone (A, B, C, D, E).

    Within each group, sort by peak activation time.
    Returns (sorted_indices, group_boundaries).
    group_boundaries is a list of (start_row, end_row, tone_letter).
    """
    stim_start = pre_stim_ms
    stim_end = pre_stim_ms + stim_steps

    sorted_sensory = []
    group_boundaries = []
    row_cursor = 0

    for t in range(5):
        idx = tone_neurons[t]
        if len(idx) == 0:
            continue
        activity = reference_trial[stim_start:stim_end, :][:, idx]
        peak_t = np.argmax(activity, axis=0)
        peak_v = np.max(activity, axis=0)
        peak_t[peak_v < 0.05] = stim_end
        inner_order = np.argsort(peak_t)
        sorted_sensory.append(idx[inner_order])
        group_boundaries.append((row_cursor, row_cursor + len(idx), TONE_LETTERS[t]))
        row_cursor += len(idx)

    return np.concatenate(sorted_sensory), group_boundaries


def sort_hidden_by_peak_time(
    hidden_idx: NDArray,
    reference_heatmap: NDArray,
    pre_stim_ms: int,
    stim_steps: int,
) -> NDArray:
    stim_window = reference_heatmap[pre_stim_ms:pre_stim_ms + stim_steps, :]
    hidden_activity = stim_window[:, hidden_idx]
    peak_times = np.argmax(hidden_activity, axis=0)
    peak_vals = np.max(hidden_activity, axis=0)
    peak_times_adj = np.where(peak_vals > 0.05, peak_times, stim_steps + 1)
    order = np.argsort(peak_times_adj)
    return hidden_idx[order]


# ==================================================================
#  TRIAL EXTRACTION
# ==================================================================

def get_trial(
    processed: NDArray,
    seq_block: NDArray,
    seq_rep: NDArray,
    block_val: int,
    rep_val: int,
) -> NDArray:
    mask = (seq_block == block_val) & (seq_rep == rep_val)
    trials = processed[mask]
    if len(trials) == 0:
        raise ValueError(f"No trial found for block={block_val}, rep={rep_val}")
    return trials.mean(axis=0)


# ==================================================================
#  TONE BOUNDARY ANNOTATIONS
# ==================================================================

def annotate_tones(
    ax: plt.Axes,
    pre_stim_ms: int,
    tone_dur: int,
    tone_gap: int,
    tone_labels: list,
    y_frac: float = 0.97,
) -> None:
    """Draw vertical dashed lines and label each tone position."""
    n_tones = len(tone_labels)
    tone_slot = tone_dur + tone_gap
    for i in range(n_tones):
        onset = pre_stim_ms + i * tone_slot
        offset = onset + tone_dur
        ax.axvline(onset, color="k", ls="--", lw=0.8, alpha=0.6)
        if i == n_tones - 1:
            ax.axvline(offset, color="k", ls="--", lw=0.8, alpha=0.6)
        mid = onset + tone_dur / 2
        ax.text(mid, y_frac, tone_labels[i],
                transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=11, fontweight="bold",
                color="k", alpha=0.7)


# ==================================================================
#  HEATMAP HELPERS
# ==================================================================

def _draw_heatmap(
    ax, trial, neuron_order, title, vmin, vmax,
    pre_stim_ms, tone_dur, tone_gap, tone_labels,
    xlabel=True, ylabel=True,
    separator_y=None,
    group_boundaries=None,
):
    """Generic heatmap drawer. Returns AxesImage."""
    T = trial.shape[0]
    ordered = trial[:, neuron_order].T
    n_neurons = len(neuron_order)
    im = ax.imshow(
        ordered, aspect="auto", origin="lower", cmap="RdBu_r",
        vmin=vmin, vmax=vmax,
        extent=[0, T, 0, n_neurons], interpolation="none",
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel("Time (ms)")
    if ylabel:
        ax.set_ylabel("Neuron (sorted)")

    # Sensory/Hidden separator
    if separator_y is not None and separator_y < n_neurons:
        ax.axhline(separator_y, color="cyan", lw=1.5, ls="-", alpha=0.9)

    # Tone group labels on the right (for sensory region)
    if group_boundaries is not None:
        for start, end, letter in group_boundaries:
            if start > 0:
                ax.axhline(start, color="k", lw=1.0, ls="-", alpha=0.6)
            mid_y = (start + end) / 2
            ax.text(T + T * 0.01, mid_y, f"  {letter}",
                    fontsize=11, fontweight="bold", va="center", ha="left",
                    color=TONE_COLORS.get(letter, "k"), clip_on=False)

    annotate_tones(ax, pre_stim_ms, tone_dur, tone_gap, tone_labels)
    return im


# ==================================================================
#  FIGURE 1: Full Topology (Sensory + Hidden)
# ==================================================================

def figure_topology(
    processed: NDArray,
    seq_block: NDArray,
    seq_rep: NDArray,
    sensory_sorted: NDArray,
    hidden_sorted: NDArray,
    sensory_boundaries: list,
    meta: dict,
    plot_dir: Path,
) -> None:
    pre = meta["pre_stim_ms"]
    td = meta["tone_dur"]
    tg = meta["tone_gap"]
    tone_labels = meta["tone_labels"]
    paradigm = meta["paradigm"]
    vmin, vmax = meta["vmin"], meta["vmax"]
    cbar_label = meta["cbar_label"]

    first_block = meta["first_block"]
    last_block = meta["last_block"]
    first_word = meta["first_word"]

    # Combined order: sensory on bottom, hidden on top
    full_order = np.concatenate([sensory_sorted, hidden_sorted])
    n_sens = len(sensory_sorted)

    early_naive   = get_trial(processed, seq_block, seq_rep, first_block, 0)
    late_adapted  = get_trial(processed, seq_block, seq_rep, last_block, 14)
    late_surprise = get_trial(processed, seq_block, seq_rep, last_block, 0)

    # Difference trials (Rep 1 − Rep 15)
    diff_early = early_naive - late_adapted
    diff_late  = late_surprise - late_adapted

    # Auto-scale for difference panels (symmetric around 0)
    diff_abs_max = max(
        np.percentile(np.abs(diff_early[:, full_order]), 99),
        np.percentile(np.abs(diff_late[:, full_order]), 99),
    )
    diff_abs_max = max(diff_abs_max, 0.01)  # safety floor
    diff_vmin, diff_vmax = -diff_abs_max, diff_abs_max

    fig = plt.figure(figsize=(22, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.30, wspace=0.25,
                  width_ratios=[1, 1, 1])

    panel_specs = [
        (gs[0, 0], early_naive,   f"A. Early Block (Block {first_block}, Rep 1 — Naive)",
         vmin, vmax, cbar_label),
        (gs[0, 1], late_adapted,  f"B. Late Block (Block {last_block}, Rep 15 — Adapted)",
         vmin, vmax, cbar_label),
        (gs[0, 2], diff_early,    f"C. Difference (A − B)",
         diff_vmin, diff_vmax, None),
        (gs[1, 0], late_surprise, f"D. Late Block (Block {last_block}, Rep 1 — Surprise)",
         vmin, vmax, cbar_label),
        (gs[1, 1], late_adapted,  f"E. Late Block (Block {last_block}, Rep 15 — Adapted)",
         vmin, vmax, cbar_label),
        (gs[1, 2], diff_late,     f"F. Difference (D − E)",
         diff_vmin, diff_vmax, None),
    ]

    im_main = None
    im_diff = None
    for gs_pos, trial, title, v0, v1, _ in panel_specs:
        ax = fig.add_subplot(gs_pos)
        is_bottom = gs_pos in (gs[1, 0], gs[1, 1], gs[1, 2])
        is_left = gs_pos in (gs[0, 0], gs[1, 0])
        im = _draw_heatmap(
            ax, trial, full_order, title, v0, v1,
            pre, td, tg, tone_labels,
            xlabel=is_bottom, ylabel=is_left,
            separator_y=n_sens,
            group_boundaries=sensory_boundaries,
        )
        if gs_pos == gs[0, 1]:
            im_main = im
        if gs_pos == gs[0, 2]:
            im_diff = im

    # Colorbar for main panels (left of difference columns)
    cbar_ax1 = fig.add_axes([0.635, 0.15, 0.010, 0.70])
    cb1 = fig.colorbar(im_main, cax=cbar_ax1)
    cb1.set_label(cbar_label, fontsize=10)

    # Colorbar for difference panels
    cbar_ax2 = fig.add_axes([0.93, 0.15, 0.010, 0.70])
    cb2 = fig.colorbar(im_diff, cax=cbar_ax2)
    cb2.set_label("Difference (Rep 1 − Rep 15)", fontsize=10)

    fig.text(0.05, 0.98,
             f"Cyan = Sensory/Hidden boundary  |  Standard: ABC  |  "
             f"Paradigm: {paradigm}  |  Deviant at pos {meta['deviant_tone_pos']}  |  "
             f"Word: {first_word} (Block {first_block} vs {last_block})",
             fontsize=10, va="top", ha="left", style="italic", color="grey")

    out = plot_dir / f"fig_synfire_topology_{meta['_ts']}.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved: {out}")


# ==================================================================
#  FIGURE 2: Hidden-Layer Mechanics & Prediction Error
# ==================================================================

def figure_mechanics(
    processed: NDArray,
    seq_block: NDArray,
    seq_rep: NDArray,
    hidden_sorted: NDArray,
    meta: dict,
    plot_dir: Path,
) -> None:
    pre = meta["pre_stim_ms"]
    td = meta["tone_dur"]
    tg = meta["tone_gap"]
    tone_labels = meta["tone_labels"]
    paradigm = meta["paradigm"]
    vmin, vmax = meta["vmin"], meta["vmax"]
    cbar_label = meta["cbar_label"]

    first_block = meta["first_block"]
    last_block = meta["last_block"]

    early_naive   = get_trial(processed, seq_block, seq_rep, first_block, 0)
    late_adapted  = get_trial(processed, seq_block, seq_rep, last_block, 14)
    late_surprise = get_trial(processed, seq_block, seq_rep, last_block, 0)

    n_hidden = len(hidden_sorted)
    T = processed.shape[1]

    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.28)

    # Panel A: Early Naive (hidden only)
    ax_a = fig.add_subplot(gs[0, 0])
    _draw_heatmap(ax_a, early_naive, hidden_sorted,
                  f"A. Hidden — Naive (Block {first_block}, Rep 1)",
                  vmin, vmax, pre, td, tg, tone_labels)

    # Panel B: Late Trained (hidden only)
    ax_b = fig.add_subplot(gs[0, 1])
    im = _draw_heatmap(ax_b, late_adapted, hidden_sorted,
                       f"B. Hidden — Trained (Block {last_block}, Rep 15)",
                       vmin, vmax, pre, td, tg, tone_labels, ylabel=False)

    # Panel C: Stacked Spatial Contrast
    ax_c = fig.add_subplot(gs[1, 0])
    surprise_h = late_surprise[:, hidden_sorted].T
    adapted_h = late_adapted[:, hidden_sorted].T
    stacked = np.vstack([adapted_h, surprise_h])
    ax_c.imshow(stacked, aspect="auto", origin="lower", cmap="RdBu_r",
                vmin=vmin, vmax=vmax,
                extent=[0, T, 0, 2 * n_hidden], interpolation="none")
    ax_c.axhline(n_hidden, color="k", lw=2.0, ls="-")
    ax_c.set_title("C. Spatial Contrast: Surprise vs Adapted",
                   fontsize=13, fontweight="bold", pad=8)
    ax_c.set_xlabel("Time (ms)")
    ax_c.set_ylabel("Hidden neuron (sorted)")
    ax_c.text(T * 0.02, n_hidden * 0.5, "Rep 15\n(Adapted)",
              fontsize=10, va="center", ha="left", color="blue", fontweight="bold")
    ax_c.text(T * 0.02, n_hidden * 1.5, "Rep 1\n(Surprise)",
              fontsize=10, va="center", ha="left", color="red", fontweight="bold")
    annotate_tones(ax_c, pre, td, tg, tone_labels)

    # Panel D: Mean Population Potential
    ax_d = fig.add_subplot(gs[1, 1])
    time_axis = np.arange(T)
    mean_surprise = late_surprise[:, hidden_sorted].mean(axis=1)
    mean_adapted = late_adapted[:, hidden_sorted].mean(axis=1)

    ax_d.plot(time_axis, mean_surprise, color="red", lw=2.0, label="Rep 1 (Surprise)")
    ax_d.plot(time_axis, mean_adapted, color="blue", lw=2.0, label="Rep 15 (Adapted)")
    diff = mean_surprise - mean_adapted
    ax_d.fill_between(time_axis, mean_surprise, mean_adapted,
                      where=diff > 0, alpha=0.25, color="red", label="Prediction Error")

    tone_slot = td + tg
    for i in range(len(tone_labels)):
        onset = pre + i * tone_slot
        ax_d.axvline(onset, color="k", ls="--", lw=0.8, alpha=0.5)
        mid = onset + td / 2
        ax_d.text(mid, 0.95, tone_labels[i], ha="center", va="top", fontsize=11,
                  fontweight="bold", color="k", alpha=0.7,
                  transform=ax_d.get_xaxis_transform())
    last_offset = pre + (len(tone_labels) - 1) * tone_slot + td
    ax_d.axvline(last_offset, color="k", ls="--", lw=0.8, alpha=0.5)

    ax_d.set_title("D. Mean Hidden-Layer Potential", fontsize=13, fontweight="bold", pad=8)
    ax_d.set_xlabel("Time (ms)")
    ax_d.set_ylabel("Mean Firing Rate")
    ax_d.legend(loc="upper right", fontsize=10, framealpha=0.9)
    ax_d.axhline(0, color="grey", lw=0.5, ls=":")

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.70])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label(cbar_label, fontsize=10)

    fig.text(0.05, 0.98,
             f"Hidden neurons only  |  Standard: ABC  |  Paradigm: {paradigm}",
             fontsize=10, va="top", ha="left", style="italic", color="grey")

    out = plot_dir / f"fig_synfire_mechanics_{meta['_ts']}.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved: {out}")


# ==================================================================
#  FIGURE 3: Sensory Neurons by Tone + Tone-Pair dW Matrix
# ==================================================================

def figure_sensory_dw(
    processed: NDArray,
    seq_block: NDArray,
    seq_rep: NDArray,
    data: dict,
    sensory_sorted: NDArray,
    sensory_boundaries: list,
    tone_neurons: dict,
    meta: dict,
    plot_dir: Path,
) -> None:
    pre = meta["pre_stim_ms"]
    td = meta["tone_dur"]
    tg = meta["tone_gap"]
    tone_labels = meta["tone_labels"]
    paradigm = meta["paradigm"]
    vmin, vmax = meta["vmin"], meta["vmax"]
    cbar_label = meta["cbar_label"]

    W_EE = data["W_EE"]
    checkpoint_W_EE = data["checkpoint_W_EE"]

    first_block = meta["first_block"]
    last_block = meta["last_block"]

    late_adapted = get_trial(processed, seq_block, seq_rep, last_block, 14)
    early_naive = get_trial(processed, seq_block, seq_rep, first_block, 0)

    # Difference (Naive − Adapted)
    diff_trial = early_naive - late_adapted

    T = late_adapted.shape[0]
    n_sensory = len(sensory_sorted)

    # Auto-scale for difference panel (symmetric around 0)
    diff_vals = diff_trial[:, sensory_sorted]
    diff_abs_max = max(np.percentile(np.abs(diff_vals), 99), 0.01)
    diff_vmin, diff_vmax = -diff_abs_max, diff_abs_max

    # Tone-pair dW matrix
    dW = W_EE - checkpoint_W_EE
    dw_matrix = np.zeros((5, 5))
    for src in range(5):
        for tgt in range(5):
            src_idx = tone_neurons[src]
            tgt_idx = tone_neurons[tgt]
            if len(src_idx) == 0 or len(tgt_idx) == 0:
                continue
            dw_matrix[tgt, src] = dW[np.ix_(tgt_idx, src_idx)].mean()

    # ===== 4-panel figure =====
    fig = plt.figure(figsize=(28, 10))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1.2, 1.2, 1.2, 1], wspace=0.28)

    def _draw_sensory(ax, trial, title, v0, v1, show_ylabel=True):
        ordered = trial[:, sensory_sorted].T
        im = ax.imshow(
            ordered, aspect="auto", origin="lower", cmap="RdBu_r",
            vmin=v0, vmax=v1,
            extent=[0, T, 0, n_sensory], interpolation="none",
        )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Time (ms)")
        if show_ylabel:
            ax.set_ylabel("Sensory neuron (grouped by tone)")
        for start, end, letter in sensory_boundaries:
            if start > 0:
                ax.axhline(start, color="k", lw=1.2, ls="-", alpha=0.7)
            mid_y = (start + end) / 2
            ax.text(T + T * 0.01, mid_y, f"  {letter}",
                    fontsize=12, fontweight="bold", va="center", ha="left",
                    color=TONE_COLORS.get(letter, "k"), clip_on=False)
        annotate_tones(ax, pre, td, tg, tone_labels)
        return im

    # Panel A: Early Naive
    ax_a = fig.add_subplot(gs[0, 0])
    _draw_sensory(ax_a, early_naive, f"A. Naive (Block {first_block}, Rep 1)",
                  vmin, vmax)

    # Panel B: Late Adapted
    ax_b = fig.add_subplot(gs[0, 1])
    im_main = _draw_sensory(ax_b, late_adapted,
                            f"B. Adapted (Block {last_block}, Rep 15)",
                            vmin, vmax, show_ylabel=False)

    # Panel C: Difference (Naive − Adapted)
    ax_c = fig.add_subplot(gs[0, 2])
    im_diff = _draw_sensory(ax_c, diff_trial,
                            "C. Difference (A − B)",
                            diff_vmin, diff_vmax, show_ylabel=False)

    # Colorbar for main panels (A, B)
    cbar_ax1 = fig.add_axes([0.49, 0.12, 0.006, 0.75])
    cb1 = fig.colorbar(im_main, cax=cbar_ax1)
    cb1.set_label(cbar_label, fontsize=10)

    # Colorbar for difference panel (C)
    cbar_ax2 = fig.add_axes([0.70, 0.12, 0.006, 0.75])
    cb2 = fig.colorbar(im_diff, cax=cbar_ax2)
    cb2.set_label("Difference (Naive − Adapted)", fontsize=10)

    # Panel D: Tone-pair dW matrix
    ax_m = fig.add_subplot(gs[0, 3])
    labels = TONE_LETTERS[:5]
    abs_max = max(np.max(np.abs(dw_matrix)) * 1.05, 0.001)
    im3 = ax_m.imshow(dw_matrix, cmap="RdBu_r", vmin=-abs_max, vmax=abs_max,
                      origin="upper", interpolation="none")
    ax_m.set_xticks(range(5))
    ax_m.set_xticklabels(labels, fontsize=12, fontweight="bold")
    ax_m.set_yticks(range(5))
    ax_m.set_yticklabels(labels, fontsize=12, fontweight="bold")
    ax_m.set_xlabel("Source tone", fontsize=12)
    ax_m.set_ylabel("Target tone", fontsize=12)
    ax_m.set_title("D. Tone-pair weight change", fontsize=13, fontweight="bold", pad=8)

    for i in range(5):
        for j in range(5):
            val = dw_matrix[i, j]
            txt_color = "white" if abs(val) > abs_max * 0.55 else "black"
            ax_m.text(j, i, f"{val:.3f}", ha="center", va="center",
                      fontsize=11, fontweight="bold", color=txt_color)

    cb3 = fig.colorbar(im3, ax=ax_m, fraction=0.046, pad=0.04)
    cb3.set_label("Mean dW", fontsize=10)

    fig.text(0.05, 0.98,
             f"Sensory neurons only  |  Standard: ABC  |  Paradigm: {paradigm}  |  "
             f"Word: {meta['first_word']} (Block {first_block} vs {last_block})  |  "
             f"dW = W_EE(final) − W_EE(checkpoint)",
             fontsize=10, va="top", ha="left", style="italic", color="grey")

    out = plot_dir / f"fig_synfire_sensory_dW_{meta['_ts']}.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved: {out}")


# ==================================================================
#  FIGURE 4: Population Firing Rate by Subpopulation
# ==================================================================

SIGMA_FR = 10.0   # Gaussian smoothing σ for firing-rate traces

def figure_firing_rate(
    processed: NDArray,
    seq_block: NDArray,
    seq_rep: NDArray,
    tone_neurons: dict,
    hidden_idx: NDArray,
    meta: dict,
    plot_dir: Path,
) -> None:
    """Plot mean population potential per tone subpopulation + hidden.

    Uses continuous smoothed membrane potentials (not binary spikes)
    so amplitude differences between conditions are naturally visible.

    Layout: 3×2 grid — rows 1–2 raw traces, row 3 subtraction.
    """
    pre = meta["pre_stim_ms"]
    td = meta["tone_dur"]
    tg = meta["tone_gap"]
    tone_labels = meta["tone_labels"]
    paradigm = meta["paradigm"]
    first_block = meta["first_block"]
    last_block = meta["last_block"]
    first_word = meta["first_word"]

    def _pop_trace(trial: NDArray, neuron_idx: NDArray) -> NDArray:
        """Mean potential across neurons in subpopulation. Returns (T,)."""
        if len(neuron_idx) == 0:
            return np.zeros(trial.shape[0])
        return trial[:, neuron_idx].mean(axis=1)

    early_naive   = get_trial(processed, seq_block, seq_rep, first_block, 0)
    late_adapted  = get_trial(processed, seq_block, seq_rep, last_block, 14)
    late_surprise = get_trial(processed, seq_block, seq_rep, last_block, 0)
    T = early_naive.shape[0]
    time_axis = np.arange(T)

    # Build subpopulation list: tones A–E + Hidden
    subpops = []
    for t_idx, letter in enumerate(TONE_LETTERS):
        idx = tone_neurons[t_idx]
        if len(idx) > 0:
            subpops.append((letter, idx, TONE_COLORS[letter]))
    subpops.append(("Hidden", hidden_idx, "#555555"))

    # Pre-compute per-subpop traces for each condition
    fr_naive = {name: _pop_trace(early_naive, idx) for name, idx, _ in subpops}
    fr_adapted = {name: _pop_trace(late_adapted, idx) for name, idx, _ in subpops}
    fr_surprise = {name: _pop_trace(late_surprise, idx) for name, idx, _ in subpops}

    # ---- 3×2 figure ----
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=True)

    # Shared y-limits for rows 1–2 (natural scale from potentials)
    all_vals = np.concatenate([
        np.concatenate(list(fr_naive.values())),
        np.concatenate(list(fr_adapted.values())),
        np.concatenate(list(fr_surprise.values())),
    ])
    y_lo = np.percentile(all_vals, 0.5)
    y_hi = np.percentile(all_vals, 99.5)
    y_margin = (y_hi - y_lo) * 0.05
    for ax in axes[:2, :].flat:
        ax.set_ylim(y_lo - y_margin, y_hi + y_margin)

    def _draw_tone_boundaries(ax):
        tone_slot = td + tg
        for i in range(len(tone_labels)):
            onset = pre + i * tone_slot
            ax.axvline(onset, color="k", ls="--", lw=0.8, alpha=0.4)
            mid = onset + td / 2
            ax.text(mid, 0.97, tone_labels[i], ha="center", va="top",
                    fontsize=11, fontweight="bold", color="k", alpha=0.6,
                    transform=ax.get_xaxis_transform())
        last_offset = pre + (len(tone_labels) - 1) * tone_slot + td
        ax.axvline(last_offset, color="k", ls="--", lw=0.8, alpha=0.4)

    # Row 1–2: Raw firing rates
    raw_panels = [
        (axes[0, 0], fr_naive,
         f"A. Naive (Block {first_block}, Rep 1)"),
        (axes[0, 1], fr_adapted,
         f"B. Adapted (Block {last_block}, Rep 15)"),
        (axes[1, 0], fr_surprise,
         f"C. Surprise (Block {last_block}, Rep 1)"),
        (axes[1, 1], fr_surprise,
         f"D. Surprise vs Adapted overlay"),
    ]
    for ax, fr_dict, title in raw_panels:
        for name, idx, color in subpops:
            lw = 2.0 if name == "Hidden" else 1.5
            ax.plot(time_axis, fr_dict[name], color=color, lw=lw,
                    label=name, alpha=0.9)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        _draw_tone_boundaries(ax)

    # Panel D overlay: adapted as dashed
    for name, idx, color in subpops:
        lw = 2.0 if name == "Hidden" else 1.5
        axes[1, 1].plot(time_axis, fr_adapted[name], color=color,
                        lw=lw, ls="--", alpha=0.5)

    diff_across = {name: fr_naive[name] - fr_adapted[name] for name in fr_naive}
    diff_within = {name: fr_surprise[name] - fr_adapted[name] for name in fr_surprise}

    diff_panels = [
        (axes[2, 0], diff_across,
         "E. Across blocks: Naive − Adapted"),
        (axes[2, 1], diff_within,
         "F. Within block: Surprise − Adapted"),
    ]

    diff_abs_max = max(
        max(np.abs(v).max() for v in diff_across.values()),
        max(np.abs(v).max() for v in diff_within.values()),
    ) * 1.1

    for ax, diff_dict, title in diff_panels:
        for name, idx, color in subpops:
            lw = 2.0 if name == "Hidden" else 1.5
            ax.plot(time_axis, diff_dict[name], color=color, lw=lw,
                    label=name, alpha=0.9)
        ax.axhline(0, color="grey", lw=0.8, ls=":")
        ax.set_ylim(-diff_abs_max, diff_abs_max)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        _draw_tone_boundaries(ax)

    # Axis labels
    for ax in axes[2, :]:
        ax.set_xlabel("Time (ms)")
    for row in range(2):
        axes[row, 0].set_ylabel("Mean Firing Rate (PSTH)")
    axes[2, 0].set_ylabel("Δ Firing Rate")

    # Legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 1].legend(handles, labels, loc="upper right", fontsize=9,
                      framealpha=0.9, ncol=2)

    # Panel D annotation
    axes[1, 1].text(0.02, 0.95, "Solid = Surprise\nDashed = Adapted",
                    transform=axes[1, 1].transAxes, fontsize=9,
                    va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white",
                              ec="grey", alpha=0.9))

    fig.suptitle(
        f"Mean Firing Rate by Subpopulation (PSTH)  |  "
        f"Word: {first_word} (Block {first_block} vs {last_block})  |  "
        f"Paradigm: {paradigm}",
        fontsize=11, style="italic", color="grey", y=0.99,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = plot_dir / f"fig_synfire_firing_rate_{meta['_ts']}.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved: {out}")


# ==================================================================
#  MAIN
# ==================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synfire-chain & prediction-error visualisation for SORN roving oddball."
    )
    parser.add_argument("npz", type=str, help="Path to .npz result file")
    parser.add_argument("--plot-dir", type=str, default=None,
                        help="Output directory (default: same as npz)")
    parser.add_argument("--zscore", action="store_true", default=False,
                        help="(Legacy, ignored) Z-scoring is disabled for firing-rate mode")
    args = parser.parse_args()

    npz_path = Path(args.npz)
    if not npz_path.exists():
        sys.exit(f"File not found: {npz_path}")

    plot_dir = Path(args.plot_dir) if args.plot_dir else npz_path.parent
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {npz_path} ...")
    data = load_data(str(npz_path))

    # ---- Metadata ----
    N_E = int(data["N_E"])
    pre_stim_ms = int(data["pre_stim_ms"])
    tone_dur = int(data["tone_dur"])
    tone_gap = int(data["tone_gap"])
    stim_steps = int(data["stim_steps"])
    deviant_tone_pos = int(data["deviant_tone_pos"])

    # Paradigm labelling
    std_label, paradigm, tone_labels = build_paradigm_labels(deviant_tone_pos)
    print(f"  N_E={N_E}, Standard: {std_label}, Paradigm: {paradigm}, "
          f"deviant_pos={deviant_tone_pos}")

    # ---- Build PSTH from binary spikes ----
    # NOTE: seq_pots are invalid (missing STD modulation in compute_potential).
    # The binary spikes (seq_states) are correct — the model's internal update
    # applied STD properly.  Smooth the spikes to get a continuous firing rate.
    seq_states = data["seq_states"].astype(np.float32)
    seq_block = data["seq_block"]
    seq_rep = data["seq_rep"]

    print(f"  seq_states shape: {seq_states.shape}")
    print(f"  Building PSTH (sigma={SIGMA_LFP}) ...")
    processed = gaussian_filter1d(seq_states, sigma=SIGMA_LFP, axis=1)

    # Firing rate is in [0, 1] — no z-scoring needed
    vmin = 0.0
    vmax = float(np.percentile(processed, 99.5))
    cbar_label = "Mean Firing Rate"
    print(f"  Colour limits: [{vmin:.3f}, {vmax:.3f}]")

    ts = _timestamp()
    meta = dict(
        pre_stim_ms=pre_stim_ms,
        tone_dur=tone_dur,
        tone_gap=tone_gap,
        stim_steps=stim_steps,
        deviant_tone_pos=deviant_tone_pos,
        tone_labels=tone_labels,
        paradigm=paradigm,
        vmin=vmin,
        vmax=vmax,
        cbar_label=cbar_label,
        zscore=False,
        _ts=ts,
    )

    # ---- Neuron populations ----
    W_EU = data["W_EU"]
    sensory_idx, hidden_idx = get_sensory_hidden(W_EU)
    print(f"  Sensory neurons: {len(sensory_idx)}, Hidden neurons: {len(hidden_idx)}")

    # ---- Tone assignment (ground truth from pattern_X) ----
    tone_neurons, neuron_tone = assign_neurons_to_tones(data)

    # ---- Find matched blocks (same word type) ----
    seq_word = data["seq_word"]
    blocks = np.unique(seq_block)
    first_block = blocks.min()
    first_word = seq_word[seq_block == first_block][0]
    # Decode if bytes
    if isinstance(first_word, bytes):
        first_word = first_word.decode()
    same_word_blocks = [
        b for b in blocks
        if (seq_word[seq_block == b][0].decode()
            if isinstance(seq_word[seq_block == b][0], bytes)
            else seq_word[seq_block == b][0]) == first_word
    ]
    last_block = same_word_blocks[-1]
    print(f"  Block 0 word: {first_word}  |  "
          f"Matched blocks: {same_word_blocks}  |  "
          f"Using first={first_block}, last={last_block}")

    meta["first_block"] = int(first_block)
    meta["last_block"] = int(last_block)
    meta["first_word"] = first_word

    # ---- Sorting (use matched last block as reference) ----
    late_adapted_ref = get_trial(processed, seq_block, seq_rep, last_block, 14)

    sensory_sorted, sensory_boundaries = sort_sensory_by_tone_groups(
        tone_neurons, late_adapted_ref, pre_stim_ms, stim_steps,
    )
    hidden_sorted = sort_hidden_by_peak_time(
        hidden_idx, late_adapted_ref, pre_stim_ms, stim_steps,
    )

    # ---- Generate figures ----
    print("Generating Figure 1: Synfire Topology ...")
    figure_topology(
        processed, seq_block, seq_rep,
        sensory_sorted, hidden_sorted, sensory_boundaries,
        meta, plot_dir,
    )

    print("Generating Figure 2: Hidden-Layer Mechanics ...")
    figure_mechanics(
        processed, seq_block, seq_rep,
        hidden_sorted, meta, plot_dir,
    )

    print("Generating Figure 3: Sensory Neurons + Tone-Pair dW ...")
    figure_sensory_dw(
        processed, seq_block, seq_rep,
        data, sensory_sorted, sensory_boundaries, tone_neurons,
        meta, plot_dir,
    )

    print("Generating Figure 4: Population Potential ...")
    figure_firing_rate(
        processed, seq_block, seq_rep,
        tone_neurons, hidden_idx,
        meta, plot_dir,
    )

    print("Done.")


if __name__ == "__main__":
    main()
