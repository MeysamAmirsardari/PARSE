#!/usr/bin/env python3
"""
task/roving/analyze_posterior_map.py
=====================================
Posterior probability map analysis for the Roving Oddball experiment.

Method (following the ECoG protocol)
-------------------------------------
1.  Pool all blocks.  At each time-point *t* within the recording window,
    collect neural activity vectors from:
      - Repetition 1  (novel, right after a context switch)
      - Repetition 15 (fully adapted)
2.  Train a ridge regression classifier (y = 1 novel, y = 0 adapted).
3.  Freeze the classifier and score every repetition (1-15) at that
    time-point.  Pass through sigmoid → P(novel).
4.  Baseline-correct: subtract mean score from the pre-stimulus period
    (200 ms silence before first tone onset).
5.  Result: a (15 × T) ΔP(novel) map.  x-axis = time relative to
    stimulus onset (ms), y-axis = repetition (1 on top, 15 at bottom).

Two figures are produced:
  Figure 1 — features = raw neural population activity (N_E neurons)
  Figure 2 — features = top PCA components (capturing ≥ 90% variance)

Each figure contains five panels:
  A  Main posterior probability heatmap (baseline-corrected, significance)
  B  Marginal: mean ΔP(novel) per repetition ± SEM
  C  Cross-validated accuracy profile over time
  D  Temporal ΔP(novel) profiles at key repetitions
  E  Per-word-type repetition suppression curves

Usage
-----
  python analyze_posterior_map.py results/roving/roving_NE200_nostd_*.npz
  python analyze_posterior_map.py results/roving/*.npz --outdir plots/roving
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
from numpy.typing import NDArray
from scipy import stats as sp_stats
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, MultipleLocator
import matplotlib.patheffects as pe


# ══════════════════════════════════════════════════════════════════
#  STYLE — Nature double-column, 300 DPI, 7 pt Arial
# ══════════════════════════════════════════════════════════════════

NATURE_2COL_INCH = 7.2        # 183 mm
DPI_SAVE = 300

plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "Helvetica Neue", "DejaVu Sans"],
    "font.size":          7,
    "axes.titlesize":     8,
    "axes.labelsize":     7,
    "xtick.labelsize":    6.5,
    "ytick.labelsize":    6.5,
    "legend.fontsize":    6.5,
    "figure.dpi":         150,
    "savefig.dpi":        DPI_SAVE,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.04,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.5,
    "xtick.major.width":  0.5,
    "ytick.major.width":  0.5,
    "xtick.major.size":   2.5,
    "ytick.major.size":   2.5,
    "lines.linewidth":    0.9,
    "figure.facecolor":   "white",
    "axes.facecolor":     "white",
    "savefig.facecolor":  "white",
    "image.interpolation": "none",
})

# Wong (2011) colour-blind safe palette
C_NOVEL   = "#D55E00"     # vermilion
C_ADAPTED = "#0072B2"     # blue
C_MID     = "#888888"     # grey (chance / baseline)
C_WORDS   = {"ABC": "#0072B2", "ABD": "#D55E00", "ABE": "#009E73"}

# Custom diverging colormap: blue → white → vermilion (perceptually balanced)
_cmap_colors = [
    (0.00, "#2166AC"),  # deep blue (adapted)
    (0.20, "#67A9CF"),
    (0.40, "#D1E5F0"),
    (0.50, "#F7F7F7"),  # white (baseline)
    (0.60, "#FDDBC7"),
    (0.80, "#EF8A62"),
    (1.00, "#B2182B"),  # deep red (novel)
]
CMAP_POSTERIOR = LinearSegmentedColormap.from_list(
    "posterior_diverging",
    [(pos, col) for pos, col in _cmap_colors],
    N=256,
)


def _rep_color(rep: int, n_reps: int = 15):
    """Colour for a given repetition: novel=warm, adapted=cool."""
    frac = (rep - 1) / max(n_reps - 1, 1)
    return CMAP_POSTERIOR(1.0 - frac)  # rep1 = warm, rep15 = cool


def _panel_label(ax, label: str, x: float = -0.08, y: float = 1.06):
    """Bold panel letter (Nature convention)."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top", ha="right",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])


# ══════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════

def load_data(path: str) -> dict:
    raw = np.load(path, allow_pickle=True)
    d = {k: raw[k] for k in raw.files}
    # Decode byte-strings
    for k in ("seq_word", "block_order", "onset_tone_char", "onset_word"):
        if k in d and d[k].dtype.kind in ("S", "U"):
            d[k] = np.array([s if isinstance(s, str) else s.decode()
                             for s in d[k]])
    # Scalar recovery
    for k in ("N_E", "N_U", "tone_dur", "tone_gap", "seq_gap", "seq_steps",
              "stim_steps", "pre_stim_ms", "post_stim_ms",
              "n_tones_per_seq", "n_blocks_per_word", "n_reps_per_block",
              "warmup_steps", "seed", "channels_per_tone"):
        if k in d:
            d[k] = int(d[k])
    for k in ("enable_std", "ablate_inhibition"):
        if k in d:
            d[k] = bool(d[k])
    # Backwards compat: older data without extended window
    if "pre_stim_ms" not in d:
        d["pre_stim_ms"] = 0
        d["post_stim_ms"] = 0
        d["stim_steps"] = d["seq_steps"]
    return d


# ══════════════════════════════════════════════════════════════════
#  POSTERIOR MAP COMPUTATION
# ══════════════════════════════════════════════════════════════════

def _sigmoid(z: NDArray) -> NDArray:
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def compute_posterior_map(
    seq_states: NDArray,     # (n_seqs, seq_steps, N_E) uint8
    seq_rep: NDArray,        # (n_seqs,) int
    seq_block: NDArray,      # (n_seqs,) int
    n_reps: int = 15,
    alpha: float = 10.0,
    mode: str = "raw",
    n_pca: Optional[int] = None,
    smooth_sigma: float = 0.0,
    pre_stim_ms: int = 0,
) -> Tuple[NDArray, NDArray, NDArray]:
    """Compute the posterior probability map with baseline correction.

    Parameters
    ----------
    seq_states : (n_seqs, seq_steps, N_E) uint8
    seq_rep : (n_seqs,)
    seq_block : (n_seqs,)
    n_reps : int
    alpha : float — ridge regularisation
    mode : "raw" | "pca"
    n_pca : number of PCA components (None → 90% variance)
    smooth_sigma : Gaussian σ (ms) applied to the map for display
    pre_stim_ms : int — number of pre-stimulus time steps for baseline

    Returns
    -------
    score_map  : (n_reps, seq_steps)  baseline-corrected ΔP(novel)
    score_all  : (n_reps, seq_steps, n_blocks)  per-block P(novel) (raw)
    cv_acc     : (seq_steps,)  leave-one-block-out CV accuracy
    """
    n_seqs, seq_steps, N_feat = seq_states.shape
    n_blocks = int(seq_block.max()) + 1

    # ── Optional PCA projection ──────────────────────────────
    if mode == "pca":
        flat = seq_states.reshape(-1, N_feat).astype(np.float64)
        n_flat = flat.shape[0]
        if n_flat > 50_000:
            idx_sub = np.random.RandomState(0).choice(n_flat, 50_000, replace=False)
            pca = PCA(n_components=min(50, N_feat)).fit(flat[idx_sub])
        else:
            pca = PCA(n_components=min(50, N_feat)).fit(flat)
        if n_pca is None:
            cumvar = np.cumsum(pca.explained_variance_ratio_)
            n_pca = int(np.searchsorted(cumvar, 0.90) + 1)
            n_pca = max(5, min(n_pca, 50))
        features = np.zeros((n_seqs, seq_steps, n_pca), dtype=np.float64)
        for s in range(n_seqs):
            features[s] = pca.transform(
                seq_states[s].astype(np.float64))[:, :n_pca]
        N_feat = n_pca
        print(f"    PCA: {n_pca} components, "
              f"{np.cumsum(pca.explained_variance_ratio_)[n_pca-1]*100:.1f}% variance")
    else:
        features = seq_states.astype(np.float64)

    # ── Indices by repetition and block ──────────────────────
    block_seq_map = {}  # block_id → {rep → seq_idx}
    for i in range(n_seqs):
        bi = int(seq_block[i])
        ri = int(seq_rep[i])
        block_seq_map.setdefault(bi, {})[ri] = i

    block_ids = sorted(block_seq_map.keys())
    n_blk = len(block_ids)

    idx_novel = np.array([block_seq_map[b][0] for b in block_ids])
    idx_adapted = np.array([block_seq_map[b][n_reps - 1] for b in block_ids])

    # ── Time-point-by-time-point ridge classification ────────
    score_all = np.full((n_reps, seq_steps, n_blk), np.nan)
    cv_acc = np.zeros(seq_steps)
    I = np.eye(N_feat)

    for t in range(seq_steps):
        X_n = features[idx_novel, t, :]        # (n_blk, N_feat)
        X_a = features[idx_adapted, t, :]      # (n_blk, N_feat)
        X_train = np.vstack([X_n, X_a])        # (2*n_blk, N_feat)
        y_train = np.concatenate([np.ones(n_blk), np.zeros(n_blk)])

        # Centre
        X_mean = X_train.mean(axis=0)
        y_mean = y_train.mean()
        Xc = X_train - X_mean
        yc = y_train - y_mean

        # Ridge fit
        w = np.linalg.solve(Xc.T @ Xc + alpha * I, Xc.T @ yc)
        b = y_mean - X_mean @ w

        # ── Leave-one-block-out CV ───────────────────────────
        n_correct = 0
        for i in range(n_blk):
            mask = np.ones(2 * n_blk, dtype=bool)
            mask[i] = False
            mask[n_blk + i] = False
            Xc_loo = X_train[mask] - X_train[mask].mean(axis=0)
            yc_loo = y_train[mask] - y_train[mask].mean()
            X_mean_loo = X_train[mask].mean(axis=0)
            y_mean_loo = y_train[mask].mean()
            w_loo = np.linalg.solve(
                Xc_loo.T @ Xc_loo + alpha * I, Xc_loo.T @ yc_loo)
            b_loo = y_mean_loo - X_mean_loo @ w_loo
            pred_n = (X_n[i] @ w_loo + b_loo) > 0.5
            pred_a = (X_a[i] @ w_loo + b_loo) <= 0.5
            n_correct += int(pred_n) + int(pred_a)
        cv_acc[t] = n_correct / (2 * n_blk)

        # ── Score all repetitions ────────────────────────────
        for r in range(n_reps):
            idx_r = np.array([block_seq_map[b].get(r, -1) for b in block_ids])
            valid = idx_r >= 0
            if valid.any():
                X_r = features[idx_r[valid], t, :]
                raw_scores = X_r @ w + b
                probs = _sigmoid(raw_scores * 4.0)
                score_all[r, t, valid] = probs

    # ── Baseline correction ──────────────────────────────────
    # Subtract mean P(novel) from pre-stimulus period for each repetition
    score_map_raw = np.nanmean(score_all, axis=2)  # (n_reps, seq_steps)

    if pre_stim_ms > 0:
        baseline = np.nanmean(score_map_raw[:, :pre_stim_ms], axis=1, keepdims=True)
        score_map = score_map_raw - baseline
    else:
        score_map = score_map_raw - 0.5  # centre at 0 if no baseline

    # Optional display smoothing (time axis only)
    if smooth_sigma > 0:
        for r in range(n_reps):
            score_map[r] = gaussian_filter1d(score_map[r], sigma=smooth_sigma)

    return score_map, score_all, cv_acc


def compute_significance_map(
    score_all: NDArray,    # (n_reps, seq_steps, n_blocks)
    method: str = "fdr",
    alpha: float = 0.01,
    pre_stim_ms: int = 0,
) -> NDArray:
    """Test each (rep, time) cell against its own baseline distribution.

    For each (rep, time) cell, test whether the block-level scores differ
    from the mean of that repetition's pre-stimulus scores.
    Returns a boolean mask where True = significantly different from baseline.
    """
    n_reps, seq_steps, n_blk = score_all.shape
    p_map = np.ones((n_reps, seq_steps))

    for r in range(n_reps):
        # Compute baseline per block for this repetition
        if pre_stim_ms > 0:
            bl = np.nanmean(score_all[r, :pre_stim_ms, :], axis=0)  # (n_blk,)
        else:
            bl = np.full(n_blk, 0.5)
        for t in range(seq_steps):
            vals = score_all[r, t, :]
            vals_clean = vals[~np.isnan(vals)]
            bl_clean = bl[~np.isnan(vals)]
            if len(vals_clean) >= 3:
                _, p = sp_stats.ttest_rel(vals_clean, bl_clean)
                p_map[r, t] = p

    # FDR correction (Benjamini-Hochberg)
    flat_p = p_map.ravel()
    n_tests = len(flat_p)
    sorted_idx = np.argsort(flat_p)
    sorted_p = flat_p[sorted_idx]
    thresholds = alpha * np.arange(1, n_tests + 1) / n_tests
    reject = np.zeros(n_tests, dtype=bool)
    below = np.where(sorted_p <= thresholds)[0]
    if len(below) > 0:
        cutoff = below[-1]
        reject[sorted_idx[:cutoff + 1]] = True
    sig_map = reject.reshape(n_reps, seq_steps)
    return sig_map


def compute_per_word_curves(
    seq_states: NDArray,
    seq_rep: NDArray,
    seq_block: NDArray,
    seq_word: NDArray,
    n_reps: int,
    alpha: float = 10.0,
    pre_stim_ms: int = 0,
) -> Dict[str, NDArray]:
    """Repetition suppression curve per word type (mean across time).

    Returns dict mapping word_type → (n_reps,) baseline-corrected ΔP(novel).
    """
    words = np.unique(seq_word)
    curves = {}
    for w in words:
        mask = seq_word == w
        if mask.sum() < 2 * n_reps:
            continue
        sub_blocks = seq_block[mask]
        unique_blocks = np.unique(sub_blocks)
        block_remap = {b: i for i, b in enumerate(unique_blocks)}
        sub_block_new = np.array([block_remap[b] for b in sub_blocks])
        sub_rep = seq_rep[mask]
        sub_states = seq_states[mask]

        score_map, _, _ = compute_posterior_map(
            sub_states, sub_rep, sub_block_new,
            n_reps=n_reps, alpha=alpha, mode="raw",
            pre_stim_ms=pre_stim_ms,
        )
        # Average over time (stimulus period only) → (n_reps,)
        if pre_stim_ms > 0:
            curves[w] = score_map[:, pre_stim_ms:].mean(axis=1)
        else:
            curves[w] = score_map.mean(axis=1)
    return curves


# ══════════════════════════════════════════════════════════════════
#  FIGURE
# ══════════════════════════════════════════════════════════════════

def plot_posterior_figure(
    score_map: NDArray,        # (n_reps, seq_steps) baseline-corrected
    score_all: NDArray,        # (n_reps, seq_steps, n_blocks) raw P(novel)
    cv_acc: NDArray,           # (seq_steps,)
    sig_map: NDArray,          # (n_reps, seq_steps) bool
    per_word: Dict[str, NDArray],
    d: dict,                   # full data dict (for metadata)
    title_suffix: str,
    fname: str,
    smooth_sigma: float = 5.0,
):
    """Produce one publication-quality figure with baseline correction."""
    n_reps = score_map.shape[0]
    seq_steps = score_map.shape[1]
    tone_dur = d["tone_dur"]
    n_tones = d["n_tones_per_seq"]
    pre_stim = d.get("pre_stim_ms", 0)
    stim_steps = d.get("stim_steps", seq_steps)

    # Tone onsets (in the recorded window)
    tone_onsets_abs = [pre_stim + i * (tone_dur + d["tone_gap"])
                       for i in range(n_tones)]

    # Time axis: relative to stimulus onset (ms)
    t_ms = np.arange(seq_steps) - pre_stim

    # Smooth the map for display
    disp_map = score_map.copy()
    if smooth_sigma > 0:
        for r in range(n_reps):
            disp_map[r] = gaussian_filter1d(disp_map[r], sigma=smooth_sigma)

    # ── Figure layout ─────────────────────────────────────────
    fig = plt.figure(figsize=(NATURE_2COL_INCH, 8.8))

    gs = GridSpec(
        3, 2,
        height_ratios=[5.0, 1.0, 3.0],
        width_ratios=[5.5, 1.0],
        hspace=0.35, wspace=0.10,
        left=0.10, right=0.86, top=0.93, bottom=0.07,
    )

    ax_heat = fig.add_subplot(gs[0, 0])
    ax_marg = fig.add_subplot(gs[0, 1])
    ax_acc  = fig.add_subplot(gs[1, 0])

    gs_bot = GridSpecFromSubplotSpec(1, 2, gs[2, :], wspace=0.40)
    ax_temp = fig.add_subplot(gs_bot[0, 0])
    ax_word = fig.add_subplot(gs_bot[0, 1])

    # ══════════════════════════════════════════════════════════
    #  PANEL A — Posterior probability heatmap (baseline-corrected)
    # ══════════════════════════════════════════════════════════
    _panel_label(ax_heat, "A", x=-0.07)

    rep_axis = np.arange(1, n_reps + 1)

    # Symmetric diverging norm centered at 0
    vabs = max(abs(np.nanmin(disp_map)), abs(np.nanmax(disp_map)))
    vabs = max(vabs, 0.05)  # minimum range to avoid degenerate colormap
    norm = TwoSlopeNorm(vmin=-vabs, vcenter=0.0, vmax=vabs)

    im = ax_heat.pcolormesh(
        t_ms, rep_axis, disp_map,
        cmap=CMAP_POSTERIOR, norm=norm,
        shading="nearest", rasterized=True,
    )

    # ── Repetition 1 on top (invert y-axis) ──────────────────
    ax_heat.invert_yaxis()

    # Tone structure: vertical lines at tone onsets (relative to stim onset)
    for i in range(n_tones):
        onset_rel = i * (tone_dur + d["tone_gap"])
        ax_heat.axvline(onset_rel, color="white", ls="-", lw=0.5, alpha=0.7, zorder=3)

    # Stimulus offset line
    ax_heat.axvline(stim_steps, color="white", ls="--", lw=0.4, alpha=0.5, zorder=3)

    # Tone labels above heatmap
    tone_labels = ["A", "B", "X"]
    for i in range(n_tones):
        onset_rel = i * (tone_dur + d["tone_gap"])
        mid = onset_rel + tone_dur / 2
        ax_heat.text(
            mid, 0.3, tone_labels[i],
            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            color="#333333",
        )

    # Pre-stimulus region shading (subtle grey)
    ax_heat.axvspan(t_ms[0], 0, alpha=0.06, color="#000000", zorder=0)

    # Post-stimulus region shading
    ax_heat.axvspan(stim_steps, t_ms[-1], alpha=0.03, color="#000000", zorder=0)

    # Stimulus onset marker
    ax_heat.axvline(0, color="k", ls="-", lw=0.6, alpha=0.8, zorder=4)

    # Significance contour (FDR-corrected) — only if sufficient coverage
    sig_frac = sig_map[:, pre_stim:].mean() if pre_stim > 0 else sig_map.mean()
    if sig_frac > 0.02:  # at least 2% of cells significant
        from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
        # Smooth: erode noise → dilate back → Gaussian blur for clean contour
        sig_clean = binary_erosion(sig_map, iterations=1)
        sig_clean = binary_dilation(sig_clean, iterations=2)
        sig_blur = gaussian_filter(sig_clean.astype(float), sigma=1.5)
        ax_heat.contour(
            t_ms, rep_axis, sig_blur,
            levels=[0.5], colors="k", linewidths=0.4,
            linestyles="-", zorder=5, alpha=0.5,
        )

    ax_heat.set_ylabel("Repetition", fontsize=7.5, fontweight="600")
    ax_heat.set_xlabel("")
    ax_heat.set_xlim(t_ms[0], t_ms[-1])
    ax_heat.set_ylim(n_reps + 0.5, 0.5)  # rep 1 on top
    ax_heat.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax_heat.tick_params(axis="x", labelbottom=False, length=2.5, width=0.5)
    ax_heat.tick_params(axis="y", length=2.5, width=0.5)
    ax_heat.spines["top"].set_visible(True)
    ax_heat.spines["right"].set_visible(True)
    ax_heat.spines["top"].set_linewidth(0.3)
    ax_heat.spines["right"].set_linewidth(0.3)

    # Colorbar
    cax = fig.add_axes([0.88, gs[0, 1].get_position(fig).y0,
                        0.013, gs[0, 1].get_position(fig).height])
    cbar = fig.colorbar(im, cax=cax, orientation="vertical")
    cbar.set_label("ΔP(novel)", fontsize=7, labelpad=3)
    cbar.ax.tick_params(labelsize=5.5, width=0.4, length=2)
    cbar.ax.axhline(0, color="k", lw=0.6, ls="-")
    cbar.outline.set_linewidth(0.3)

    # ══════════════════════════════════════════════════════════
    #  PANEL B — Marginal repetition curve
    # ══════════════════════════════════════════════════════════
    _panel_label(ax_marg, "B", x=-0.15)

    # Compute baseline-corrected marginal (stimulus period only)
    raw_mean_per_rep = np.nanmean(score_all, axis=(1, 2))  # (n_reps,) raw P(novel)
    if pre_stim > 0:
        bl = np.nanmean(raw_mean_per_rep[:pre_stim] if pre_stim < n_reps
                        else raw_mean_per_rep)
        # Actually compute per-rep baseline from the score_map (already corrected)
        mean_per_rep = np.nanmean(disp_map[:, pre_stim:], axis=1)  # stim period mean
    else:
        mean_per_rep = np.nanmean(disp_map, axis=1)

    sem_per_rep = np.nanstd(
        np.nanmean(score_all[:, pre_stim:, :] if pre_stim > 0 else score_all,
                   axis=1), axis=1) / np.sqrt(
        max(1, np.sum(~np.isnan(score_all[0, 0, :])))
    )

    # Fill between baseline (0) and curve
    ax_marg.fill_betweenx(
        rep_axis, 0, mean_per_rep,
        where=mean_per_rep >= 0,
        color=C_NOVEL, alpha=0.18, linewidth=0)
    ax_marg.fill_betweenx(
        rep_axis, 0, mean_per_rep,
        where=mean_per_rep < 0,
        color=C_ADAPTED, alpha=0.18, linewidth=0)

    # SEM ribbon
    ax_marg.fill_betweenx(
        rep_axis,
        mean_per_rep - sem_per_rep,
        mean_per_rep + sem_per_rep,
        color="#555555", alpha=0.22, linewidth=0, zorder=2)

    # Curve
    ax_marg.plot(mean_per_rep, rep_axis, color="black", lw=1.1, zorder=4, alpha=0.85)
    ax_marg.scatter(mean_per_rep, rep_axis, s=10, color="black", zorder=5,
                    alpha=0.9, edgecolors="white", linewidth=0.4)

    # Baseline
    ax_marg.axvline(0, color=C_MID, ls=":", lw=0.6, zorder=0)

    ax_marg.invert_yaxis()  # match heatmap
    ax_marg.set_ylim(n_reps + 0.5, 0.5)
    ax_marg.set_yticklabels([])
    ax_marg.set_xlabel("ΔP(novel)", fontsize=6.5, fontweight="600")
    ax_marg.tick_params(axis="y", left=False)
    ax_marg.tick_params(axis="x", length=2, width=0.5)
    ax_marg.spines["left"].set_visible(False)
    ax_marg.xaxis.set_major_locator(MaxNLocator(nbins=3))

    # ══════════════════════════════════════════════════════════
    #  PANEL C — Cross-validation accuracy over time
    # ══════════════════════════════════════════════════════════
    _panel_label(ax_acc, "C", x=-0.07)

    cv_smooth = gaussian_filter1d(cv_acc, sigma=5)
    ax_acc.fill_between(t_ms, 0.5, cv_smooth, where=cv_smooth >= 0.5,
                        color="#2166AC", alpha=0.22, linewidth=0)
    ax_acc.plot(t_ms, cv_smooth, color="#1a4a8a", lw=0.85, zorder=3)
    ax_acc.axhline(0.5, color=C_MID, ls=":", lw=0.5, zorder=0, alpha=0.8)

    # Tone onsets
    for i in range(n_tones):
        onset_rel = i * (tone_dur + d["tone_gap"])
        ax_acc.axvline(onset_rel, color="k", ls="--", lw=0.3, alpha=0.4)

    # Stimulus onset
    ax_acc.axvline(0, color="k", ls="-", lw=0.5, alpha=0.6)

    # Pre-stim shading
    ax_acc.axvspan(t_ms[0], 0, alpha=0.04, color="#000000")

    ax_acc.set_ylabel("CV accuracy", fontsize=6.5, fontweight="600")
    ax_acc.set_xlabel("Time re. stimulus onset (ms)", fontsize=6.5, fontweight="600")
    ax_acc.set_xlim(t_ms[0], t_ms[-1])
    ax_acc.set_ylim(0.38, min(1.0, cv_smooth.max() + 0.08))
    ax_acc.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax_acc.tick_params(length=2, width=0.5)

    # ══════════════════════════════════════════════════════════
    #  PANEL D — Temporal ΔP(novel) at key repetitions
    # ══════════════════════════════════════════════════════════
    _panel_label(ax_temp, "D", x=-0.12)

    key_reps = [1, 4, 8, 12, 15]
    for r in key_reps:
        if r > n_reps:
            continue
        col = _rep_color(r, n_reps)
        trace = gaussian_filter1d(score_map[r - 1], sigma=8)
        lw = 1.2 if r in (1, 15) else 0.8
        alpha_line = 0.95 if r in (1, 15) else 0.7
        ax_temp.plot(t_ms, trace, color=col, lw=lw, label=f"Rep {r}",
                     alpha=alpha_line, zorder=6 if r == 1 else 3)

    ax_temp.axhline(0, color=C_MID, ls=":", lw=0.5)
    ax_temp.axvline(0, color="k", ls="-", lw=0.4, alpha=0.5)
    ax_temp.axvspan(t_ms[0], 0, alpha=0.04, color="#000000")

    # Tone onsets
    for i in range(n_tones):
        onset_rel = i * (tone_dur + d["tone_gap"])
        ax_temp.axvline(onset_rel, color="k", ls="--", lw=0.3, alpha=0.4)

    ax_temp.set_xlabel("Time re. stimulus onset (ms)", fontsize=6.5, fontweight="600")
    ax_temp.set_ylabel("ΔP(novel)", fontsize=6.5, fontweight="600")
    ax_temp.set_xlim(t_ms[0], t_ms[-1])
    ax_temp.tick_params(length=2, width=0.5)
    ax_temp.legend(
        frameon=False, ncol=3, loc="upper right",
        columnspacing=1.0, handlelength=1.0,
        handletextpad=0.5, borderaxespad=0.2, fontsize=5.5,
    )

    # ══════════════════════════════════════════════════════════
    #  PANEL E — Per-word-type repetition curves
    # ══════════════════════════════════════════════════════════
    _panel_label(ax_word, "E", x=-0.14)

    reps_x = np.arange(1, n_reps + 1)

    if per_word:
        for w in sorted(per_word.keys()):
            curve = per_word[w]
            col = C_WORDS.get(w, "#666666")
            ax_word.plot(
                reps_x, curve,
                color=col, marker="o", ms=3.5, lw=1.0,
                label=w, markeredgecolor="white", markeredgewidth=0.5,
                zorder=4, alpha=0.88,
            )

        # Exponential fit to pooled curve
        pooled = np.mean([per_word[w] for w in per_word], axis=0)
        try:
            from scipy.optimize import curve_fit

            def _exp_decay(x, a, b, c):
                return a * np.exp(-b * (x - 1)) + c

            popt, _ = curve_fit(
                _exp_decay, reps_x, pooled,
                p0=[0.2, 0.3, 0.0], maxfev=5000,
                bounds=([-1, 0, -1], [1, 5, 1]),
            )
            x_fine = np.linspace(1, n_reps, 100)
            y_fit = _exp_decay(x_fine, *popt)
            ax_word.plot(
                x_fine, y_fit,
                color="#555555", ls="--", lw=0.8, alpha=0.65, zorder=3,
                label=f"exp. fit (τ = {1/popt[1]:.2f})",
            )
        except Exception:
            pass

    ax_word.axhline(0, color=C_MID, ls=":", lw=0.5, zorder=0, alpha=0.8)
    ax_word.set_xlabel("Repetition", fontsize=6.5, fontweight="600")
    ax_word.set_ylabel("ΔP(novel)", fontsize=6.5, fontweight="600")
    ax_word.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax_word.tick_params(length=2, width=0.5)
    if per_word:
        ax_word.legend(
            frameon=False, loc="upper right",
            handlelength=1.0, handletextpad=0.5, borderaxespad=0.2, fontsize=5.5,
            title="Word type" if len(per_word) > 1 else "",
            title_fontsize=6,
        )

    # ── Suptitle ──────────────────────────────────────────────
    n_e = d.get("N_E", "?")
    std_str = "STD" if d.get("enable_std", False) else "no STD"
    fig.suptitle(
        f"Posterior Probability Map — {title_suffix}  "
        f"(N$_E$={n_e}, {std_str})",
        fontsize=8.5, fontweight="600", y=0.97,
        color="#222222",
    )

    # ── Save ──────────────────────────────────────────────────
    sp = Path(fname)
    sp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(sp), dpi=DPI_SAVE)
    plt.close(fig)
    print(f"  Saved: {sp}")


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Posterior Probability Map — Roving Oddball")
    ap.add_argument("--npz_path", type=str,
                    default="/Users/eminent/Research/task/roving/results/roving/roving_NE200_nostd_20260327_211714.npz",
                    help="Path to experiment .npz file")
    ap.add_argument("--outdir", type=str, default="plots/roving")
    ap.add_argument("--alpha", type=float, default=10.0,
                    help="Ridge regularisation (default: 10)")
    ap.add_argument("--smooth", type=float, default=5.0,
                    help="Gaussian sigma (ms) for display smoothing")
    a = ap.parse_args()

    print(f"\n  Loading: {a.npz_path}")
    d = load_data(a.npz_path)

    seq_states = d["seq_states"]
    seq_rep = d["seq_rep"]
    seq_block = d["seq_block"]
    seq_word = d["seq_word"]
    n_reps = d["n_reps_per_block"]
    pre_stim = d.get("pre_stim_ms", 0)

    tag = d.get("preset", "run")

    # ── Figure 1: Raw neurons ─────────────────────────────────
    print("\n  Computing posterior map (raw neurons)...")
    score_map_raw, score_all_raw, cv_acc_raw = compute_posterior_map(
        seq_states, seq_rep, seq_block,
        n_reps=n_reps, alpha=a.alpha, mode="raw",
        pre_stim_ms=pre_stim,
    )
    print(f"    Mean CV accuracy: {cv_acc_raw.mean():.3f}")

    sig_raw = compute_significance_map(
        score_all_raw, alpha=0.01, pre_stim_ms=pre_stim)
    print(f"    Significant cells (FDR 0.01): "
          f"{sig_raw.sum()} / {sig_raw.size} "
          f"({100 * sig_raw.mean():.1f}%)")

    print("  Computing per-word-type curves...")
    per_word_raw = compute_per_word_curves(
        seq_states, seq_rep, seq_block, seq_word, n_reps,
        alpha=a.alpha, pre_stim_ms=pre_stim)

    plot_posterior_figure(
        score_map_raw, score_all_raw, cv_acc_raw, sig_raw,
        per_word_raw, d,
        title_suffix="Full Population",
        fname=f"{a.outdir}/fig_posterior_raw_{tag}.png",
        smooth_sigma=a.smooth,
    )

    # ── Figure 2: PCA ─────────────────────────────────────────
    print("\n  Computing posterior map (PCA)...")
    score_map_pca, score_all_pca, cv_acc_pca = compute_posterior_map(
        seq_states, seq_rep, seq_block,
        n_reps=n_reps, alpha=1.0, mode="pca",
        pre_stim_ms=pre_stim,
    )
    print(f"    Mean CV accuracy: {cv_acc_pca.mean():.3f}")

    sig_pca = compute_significance_map(
        score_all_pca, alpha=0.01, pre_stim_ms=pre_stim)
    print(f"    Significant cells (FDR 0.01): "
          f"{sig_pca.sum()} / {sig_pca.size} "
          f"({100 * sig_pca.mean():.1f}%)")

    print("  Computing per-word-type curves (PCA)...")
    per_word_pca = compute_per_word_curves(
        seq_states, seq_rep, seq_block, seq_word, n_reps,
        alpha=1.0, pre_stim_ms=pre_stim)

    plot_posterior_figure(
        score_map_pca, score_all_pca, cv_acc_pca, sig_pca,
        per_word_pca, d,
        title_suffix="PCA Subspace",
        fname=f"{a.outdir}/fig_posterior_pca_{tag}.png",
        smooth_sigma=a.smooth,
    )

    # ── Summary ───────────────────────────────────────────────
    sep = "\u2500" * 60
    print(f"\n{sep}")
    print(f"  POSTERIOR PROBABILITY MAP — SUMMARY")
    print(f"{sep}")
    print(f"  {'Measure':<20} {'CV Acc':>8} {'Sig%':>7} "
          f"{'ΔP(nov) R1':>11} {'ΔP(nov) R15':>12}")
    print(f"  {'-' * 60}")
    for label, smap, cv, sig in [
        ("Raw population", score_map_raw, cv_acc_raw, sig_raw),
        ("PCA subspace",   score_map_pca, cv_acc_pca, sig_pca),
    ]:
        r1 = smap[0, pre_stim:].mean() if pre_stim > 0 else smap[0].mean()
        r15 = smap[-1, pre_stim:].mean() if pre_stim > 0 else smap[-1].mean()
        print(f"  {label:<20} {cv.mean():>8.3f} {100*sig.mean():>6.1f}% "
              f"{r1:>11.4f} {r15:>12.4f}")
    print(sep)

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
