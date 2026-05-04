#!/usr/bin/env python3
"""
task/SFG3/plot_sfg.py
=====================
Analysis figure for the Baphy-faithful SFG3 experiment.

For a session of N trials (each 16 s long), produces:

  ROW 1  Cloud-vs-Figure-vs-Cloud heatmaps for the *mean* trial (PSTH
         averaged across trials of the same numFigTones), with neurons
         grouped by frequency channel + hidden.  One column per
         numFigTones value seen in the session.
  ROW 2  Whole-network mean firing rate across the 16-s trial (red = mean,
         shaded = ±1 sd across trials), one column per numFigTones.
         The 5-s figure window is highlighted.
  ROW 3  Tone-aligned average response (whole network, baseline-corrected)
         to figure-chord onsets vs. random ground onsets, one column per
         numFigTones, with a "Last 5 s of session" stability column at the end.
  ROW 4  Connectivity change (W_EE_final − W_EE_warmup), grouped by
         channel-figure / channel-non-figure / hidden, with the figure
         channels highlighted.
"""

from __future__ import annotations

import sys
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 200,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ──────────────────────────────────────────────────────────────────
#  Load
# ──────────────────────────────────────────────────────────────────

def load_sfg3(path: str) -> dict:
    return dict(np.load(path, allow_pickle=True))


# ──────────────────────────────────────────────────────────────────
#  Neuron ordering
# ──────────────────────────────────────────────────────────────────

def build_neuron_order(data: dict) -> Tuple[NDArray, List[Tuple[str, int, int]]]:
    """Return (ordered_neuron_indices, [(label, start, end), ...])."""
    n_channels = int(data["n_channels"])
    N_E = int(data["N_E"])
    ordered: List[int] = []
    groups: List[Tuple[str, int, int]] = []
    used = set()
    for i in range(n_channels):
        name = f"ch{i+1}"
        nrns = data[f"neurons_{name}"].astype(int)
        nrns = [n for n in nrns if n not in used]
        start = len(ordered)
        ordered.extend(nrns)
        used.update(nrns)
        groups.append((name, start, len(ordered)))
    if "hidden_neurons" in data:
        hidden = data["hidden_neurons"].astype(int)
    else:
        hidden = np.array([n for n in range(N_E) if n not in used])
    if len(hidden) > 0:
        start = len(ordered)
        ordered.extend(hidden)
        groups.append(("hidden", start, len(ordered)))
    return np.array(ordered, dtype=int), groups


# ──────────────────────────────────────────────────────────────────
#  Per-trial average PSTH (heatmap)
# ──────────────────────────────────────────────────────────────────

def trial_average_heatmap(
    spike_history: NDArray,              # (total_ms, N_E)
    neuron_order:  NDArray,
    trial_starts:  NDArray,
    trial_ms:      int,
    bin_ms:        int = 10,
    sigma:         float = 1.5,
) -> NDArray:
    """Average PSTH across the supplied trials.

    Returns (n_bins, n_neurons) firing-rate matrix.
    """
    n_bins = trial_ms // bin_ms
    n_neurons = neuron_order.size
    accum = np.zeros((n_bins, n_neurons), dtype=np.float64)
    n_used = 0
    for ts in trial_starts:
        ts = int(ts)
        if ts + trial_ms > spike_history.shape[0]:
            continue
        chunk = spike_history[ts:ts + trial_ms, :][:, neuron_order].astype(np.float32)
        chunk = chunk[:n_bins * bin_ms].reshape(n_bins, bin_ms, n_neurons).mean(axis=1)
        accum += chunk
        n_used += 1
    if n_used == 0:
        return accum
    accum /= n_used
    if sigma > 0:
        for j in range(n_neurons):
            accum[:, j] = gaussian_filter1d(accum[:, j], sigma=sigma)
    return accum


# ──────────────────────────────────────────────────────────────────
#  Whole-network trace (mean ± sd across trials)
# ──────────────────────────────────────────────────────────────────

def trial_whole_network_trace(
    spike_history: NDArray,
    trial_starts:  NDArray,
    trial_ms:      int,
    bin_ms:        int = 10,
    sigma:         float = 2.0,
) -> Tuple[NDArray, NDArray, NDArray]:
    """Return (t_axis_ms, mean_rate, sd_rate) across trials."""
    n_bins = trial_ms // bin_ms
    traces = []
    for ts in trial_starts:
        ts = int(ts)
        if ts + trial_ms > spike_history.shape[0]:
            continue
        chunk = spike_history[ts:ts + trial_ms].astype(np.float32).mean(axis=1)
        chunk = chunk[:n_bins * bin_ms].reshape(n_bins, bin_ms).mean(axis=1)
        if sigma > 0:
            chunk = gaussian_filter1d(chunk, sigma=sigma)
        traces.append(chunk)
    if len(traces) == 0:
        return (np.arange(n_bins) * bin_ms,
                np.zeros(n_bins), np.zeros(n_bins))
    arr = np.stack(traces, axis=0)
    return (np.arange(n_bins) * bin_ms,
            arr.mean(axis=0), arr.std(axis=0))


# ──────────────────────────────────────────────────────────────────
#  Tone-aligned avg whole-network response (baseline-corrected)
# ──────────────────────────────────────────────────────────────────

def tone_aligned_whole_network(
    spike_history:    NDArray,             # (total_ms, N_E)
    figure_onsets_ms: NDArray,             # array of figure-chord onsets
    cloud_onsets_ms:  NDArray,             # array of ground tone onsets
    pre_pad:          int = 50,
    post_pad:         int = 100,
    bin_ms:           int = 2,
    sigma:            float = 1.5,
) -> Tuple[NDArray, NDArray, NDArray, int, int]:
    """Average whole-network FR aligned to figure / cloud onsets.

    Both curves are baseline-corrected by subtracting the mean of the
    pre_pad ms before tone onset.
    """
    snippet_len = pre_pad + post_pad

    def _collect(onsets):
        snips = []
        for o in onsets:
            t0 = int(o) - pre_pad
            t1 = int(o) + post_pad
            if t0 < 0 or t1 > spike_history.shape[0]:
                continue
            snips.append(spike_history[t0:t1].astype(np.float32).mean(axis=1))
        return snips

    fig_snips   = _collect(figure_onsets_ms)
    cloud_snips = _collect(cloud_onsets_ms)

    n_bins = snippet_len // bin_ms

    def _bin_smooth_baseline(snips):
        if not snips:
            return np.zeros(n_bins)
        avg = np.mean(snips, axis=0)
        avg = avg[:n_bins * bin_ms].reshape(n_bins, bin_ms).mean(axis=1)
        avg = gaussian_filter1d(avg, sigma=sigma)
        n_pre_bins = pre_pad // bin_ms
        if n_pre_bins > 0:
            avg = avg - avg[:n_pre_bins].mean()
        return avg

    fig_avg   = _bin_smooth_baseline(fig_snips)
    cloud_avg = _bin_smooth_baseline(cloud_snips)
    t_axis = np.arange(n_bins) * bin_ms - pre_pad
    return t_axis, fig_avg, cloud_avg, len(fig_snips), len(cloud_snips)


def detect_onsets_in_window(
    channel_active: NDArray,    # (total_ms, n_channels)
    channels:       List[int],  # which channels to scan
    win_start:      int,
    win_end:        int,
) -> NDArray:
    """Return absolute-time onsets (transitions 0 → 1) in [win_start,win_end)."""
    out = []
    for ch in channels:
        col = channel_active[win_start:win_end, ch]
        padded = np.concatenate([[0], col])
        local = np.where((padded[1:] == 1) & (padded[:-1] == 0))[0]
        out.extend((local + win_start).tolist())
    return np.asarray(sorted(out), dtype=np.int64)


# ──────────────────────────────────────────────────────────────────
#  Connectivity change (group × group)
# ──────────────────────────────────────────────────────────────────

def compute_connectivity_change(
    data: dict,
    neuron_order: NDArray,
    groups: List[Tuple[str, int, int]],
) -> Tuple[NDArray, List[str]]:
    W_early = data.get("W_EE_warmup")
    W_final = data["W_EE_final"]
    dW = W_final - W_early
    n = len(groups)
    labels = [g[0] for g in groups]
    M = np.zeros((n, n))
    for i, (_, si, ei) in enumerate(groups):
        for j, (_, sj, ej) in enumerate(groups):
            src = neuron_order[sj:ej]
            tgt = neuron_order[si:ei]
            if len(src) == 0 or len(tgt) == 0:
                continue
            M[i, j] = dW[np.ix_(tgt, src)].mean()
    return M, labels


# ──────────────────────────────────────────────────────────────────
#  Main plot
# ──────────────────────────────────────────────────────────────────

def plot_sfg3(data: dict, out_path: Path) -> None:
    N_E      = int(data["N_E"])
    n_chan   = int(data["n_channels"])
    trial_ms = int(data["trial_ms"])
    pre_sil  = int(data["pre_silence_ms"])
    pre_cld  = int(data["pre_cloud_ms"])
    fig_ms   = int(data["figure_ms"])
    post_cld = int(data["post_cloud_ms"])

    spike_history  = data["spike_history"]
    channel_active = data["channel_active"]
    total_ms       = spike_history.shape[0]

    trial_starts        = data["trial_start_ms"]
    trial_n_fig_tones   = data["trial_n_fig_tones"]
    trial_fig_channels  = data["trial_fig_channels"]
    trial_chord_onsets  = data["trial_chord_onsets_ms"]
    trial_figure_start  = data["trial_figure_start_ms"]
    trial_figure_end    = data["trial_figure_end_ms"]

    fig_block_relstart = pre_sil + pre_cld
    fig_block_relend   = fig_block_relstart + fig_ms

    # Group by numFigTones
    unique_nfts = sorted(set(int(x) for x in trial_n_fig_tones))
    n_cols      = max(1, len(unique_nfts))

    # Neuron ordering
    neuron_order, groups = build_neuron_order(data)
    n_neurons = neuron_order.size

    # ── Row 1 heatmaps + Row 2 traces, per numFigTones ──
    bin_ms_hm    = 10
    bin_ms_trace = 10

    heatmaps: Dict[int, NDArray] = {}
    traces:   Dict[int, Tuple[NDArray, NDArray, NDArray]] = {}
    for nft in unique_nfts:
        starts = trial_starts[trial_n_fig_tones == nft]
        heatmaps[nft] = trial_average_heatmap(
            spike_history, neuron_order, starts, trial_ms,
            bin_ms=bin_ms_hm, sigma=1.5)
        traces[nft] = trial_whole_network_trace(
            spike_history, starts, trial_ms,
            bin_ms=bin_ms_trace, sigma=2.0)

    vmax_psth = max((hm.max() for hm in heatmaps.values()), default=0.1)
    vmin_psth = 0.0
    trace_max = max((m.max() + s.max() for _, m, s in traces.values()),
                    default=0.1) * 1.05

    # ── Row 3: tone-aligned avg, per numFigTones (figure vs cloud) ──
    fig_channels_set = set()
    for arr in trial_fig_channels:
        fig_channels_set.update(int(c) for c in arr)
    cloud_channels = [c for c in range(n_chan) if c not in fig_channels_set]

    pre_pad, post_pad = 50, 100
    tone_aligned: Dict[int, Tuple] = {}
    for nft in unique_nfts:
        # Figure-chord onsets across this group's trials
        fig_onsets_list = []
        ground_onsets_list = []
        for ti, this_nft in enumerate(trial_n_fig_tones):
            if int(this_nft) != nft:
                continue
            fig_onsets_list.extend(int(x) for x in trial_chord_onsets[ti])
            # Cloud onsets in this trial (any channel that is not in
            # the trial's figure-channel set).
            this_fig_chs = set(int(c) for c in trial_fig_channels[ti])
            this_cloud   = [c for c in range(n_chan) if c not in this_fig_chs]
            ts = int(trial_starts[ti])
            te = ts + trial_ms
            ground_onsets_list.extend(
                detect_onsets_in_window(channel_active, this_cloud,
                                        ts, te).tolist())
        tone_aligned[nft] = tone_aligned_whole_network(
            spike_history,
            figure_onsets_ms=np.asarray(fig_onsets_list, dtype=np.int64),
            cloud_onsets_ms=np.asarray(ground_onsets_list, dtype=np.int64),
            pre_pad=pre_pad, post_pad=post_pad, bin_ms=2, sigma=1.5,
        )

    # "Stable last 5 s" tone-aligned subplot — uses all trials but last 5 s
    last5_start = max(0, total_ms - 5_000)
    last5_fig_onsets = []
    last5_cloud_onsets = []
    for ti, ts in enumerate(trial_starts):
        ts = int(ts); te = ts + trial_ms
        if te <= last5_start:
            continue
        # Restrict to overlap with [last5_start, total_ms]
        wlo, whi = max(ts, last5_start), te
        for o in trial_chord_onsets[ti]:
            o = int(o)
            if wlo <= o < whi:
                last5_fig_onsets.append(o)
        this_fig_chs = set(int(c) for c in trial_fig_channels[ti])
        this_cloud = [c for c in range(n_chan) if c not in this_fig_chs]
        last5_cloud_onsets.extend(
            detect_onsets_in_window(channel_active, this_cloud, wlo, whi).tolist())
    stable_aligned = tone_aligned_whole_network(
        spike_history,
        figure_onsets_ms=np.asarray(last5_fig_onsets, dtype=np.int64),
        cloud_onsets_ms=np.asarray(last5_cloud_onsets, dtype=np.int64),
        pre_pad=pre_pad, post_pad=post_pad, bin_ms=2, sigma=1.5,
    )

    aligned_all = list(tone_aligned.values()) + [stable_aligned]
    wn_max = max(max(abs(fa).max(), abs(ca).max())
                 for _, fa, ca, _, _ in aligned_all) if aligned_all else 0.05
    ymax_wn = wn_max * 1.15
    ymin_wn = -ymax_wn

    # ── Row 4: Connectivity change (group × group) ──
    dW_mat, labels = compute_connectivity_change(data, neuron_order, groups)
    figure_channels_in_session = sorted(fig_channels_set)
    figure_label_set = {f"ch{c+1}" for c in figure_channels_in_session}

    # ── Layout ──
    n_row3_cols = n_cols + 1                       # +1 stable column
    n_total_cols = max(n_cols, n_row3_cols, 1)
    fig = plt.figure(figsize=(5.0 * n_total_cols, 16))
    gs = gridspec.GridSpec(
        4, n_total_cols + 1,
        width_ratios=[1] * n_total_cols + [0.05],
        height_ratios=[1.5, 0.7, 0.7, 1.0],
        hspace=0.45, wspace=0.30,
    )

    # ════ ROW 1: Heatmaps ════
    last_im = None
    for col_idx, nft in enumerate(unique_nfts):
        ax = fig.add_subplot(gs[0, col_idx])
        hm = heatmaps[nft]
        n_bins = hm.shape[0]
        last_im = ax.imshow(
            hm.T, aspect="auto", origin="lower",
            extent=[0, n_bins * bin_ms_hm, 0, n_neurons],
            cmap="magma", vmin=vmin_psth, vmax=vmax_psth,
            interpolation="nearest",
        )
        # Group boundaries (white)
        for _, gs_, _ in groups:
            ax.axhline(gs_, color="white", lw=0.4, alpha=0.6)
        # Highlight figure block window
        ax.axvspan(fig_block_relstart, fig_block_relend,
                   color="white", alpha=0.0,
                   edgecolor="cyan", lw=1.0)
        ax.axvline(fig_block_relstart, color="cyan", lw=0.8, alpha=0.7)
        ax.axvline(fig_block_relend,   color="cyan", lw=0.8, alpha=0.7)
        ax.set_xlim(0, trial_ms)
        ax.set_ylim(0, n_neurons)
        ax.set_xlabel("Time within trial (ms)")
        if col_idx == 0:
            ax.set_ylabel("Neuron (grouped by channel)")
        n_trials_nft = int((trial_n_fig_tones == nft).sum())
        ax.set_title(f"numFigTones = {nft}  (n={n_trials_nft})",
                     fontweight="bold")

    # Heatmap colorbar
    if last_im is not None:
        cax = fig.add_subplot(gs[0, -1])
        cb = fig.colorbar(last_im, cax=cax)
        cb.set_label("Mean rate", fontsize=9)

    # ════ ROW 2: Whole-network traces, mean ± sd ════
    for col_idx, nft in enumerate(unique_nfts):
        ax = fig.add_subplot(gs[1, col_idx])
        t_ax, m, s = traces[nft]
        ax.fill_between(t_ax, m - s, m + s, color="#888", alpha=0.25)
        ax.plot(t_ax, m, color="#222", lw=1.5)
        ax.axvspan(fig_block_relstart, fig_block_relend,
                   color="#ffe4b3", alpha=0.5, zorder=0)
        ax.axvline(fig_block_relstart, color="#cc8800", lw=0.6, alpha=0.7)
        ax.axvline(fig_block_relend,   color="#cc8800", lw=0.6, alpha=0.7)
        ax.set_ylim(0, trace_max)
        ax.set_xlim(0, trial_ms)
        ax.set_xlabel("Time within trial (ms)")
        if col_idx == 0:
            ax.set_ylabel("Whole-network FR\n(mean ± sd across trials)")

    # ════ ROW 3: Tone-aligned avg, baseline-corrected ════
    for col_idx, nft in enumerate(unique_nfts):
        ax = fig.add_subplot(gs[2, col_idx])
        t_ax, fig_avg, cloud_avg, n_f, n_c = tone_aligned[nft]
        ax.axhline(0, color="#888", lw=0.6, alpha=0.6)
        ax.fill_between(t_ax, 0, fig_avg, color="#d62728", alpha=0.2)
        ax.plot(t_ax, fig_avg, color="#d62728", lw=1.8,
                label=f"Fig chord (n={n_f})")
        ax.fill_between(t_ax, 0, cloud_avg, color="#1f77b4", alpha=0.2)
        ax.plot(t_ax, cloud_avg, color="#1f77b4", lw=1.8,
                label=f"Cloud tones (n={n_c})")
        ax.axvspan(0, 50, color="#eee", alpha=0.5, zorder=0)
        ax.axvline(0,  color="#999", lw=0.6, ls="--", alpha=0.7)
        ax.axvline(50, color="#999", lw=0.6, ls="--", alpha=0.7)
        ax.set_ylim(ymin_wn, ymax_wn)
        ax.set_xlim(t_ax[0], t_ax[-1])
        ax.set_xlabel("Time from onset (ms)")
        if col_idx == 0:
            ax.set_ylabel("Δ Whole-network FR\n(baseline-corrected)")
        ax.legend(loc="upper right", fontsize=7, framealpha=0.85)

    # Stable column
    ax = fig.add_subplot(gs[2, n_cols])
    t_ax, fig_avg, cloud_avg, n_f, n_c = stable_aligned
    ax.axhline(0, color="#888", lw=0.6, alpha=0.6)
    ax.fill_between(t_ax, 0, fig_avg, color="#d62728", alpha=0.2)
    ax.plot(t_ax, fig_avg, color="#d62728", lw=1.8,
            label=f"Fig chord (n={n_f})")
    ax.fill_between(t_ax, 0, cloud_avg, color="#1f77b4", alpha=0.2)
    ax.plot(t_ax, cloud_avg, color="#1f77b4", lw=1.8,
            label=f"Cloud tones (n={n_c})")
    ax.axvspan(0, 50, color="#eee", alpha=0.5, zorder=0)
    ax.axvline(0,  color="#999", lw=0.6, ls="--", alpha=0.7)
    ax.axvline(50, color="#999", lw=0.6, ls="--", alpha=0.7)
    ax.set_ylim(ymin_wn, ymax_wn)
    ax.set_xlim(t_ax[0], t_ax[-1])
    ax.set_xlabel("Time from onset (ms)")
    ax.set_title("Last 5 s of session (stable)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.85)

    # ════ ROW 4: Connectivity change matrix (spans first n_cols cols) ════
    ax = fig.add_subplot(gs[3, :n_total_cols])
    n_grp = len(labels)
    abs_max = max(abs(dW_mat.min()), abs(dW_mat.max()), 1e-8)
    norm = TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)
    im_dw = ax.imshow(dW_mat, cmap="RdBu_r", norm=norm,
                       aspect="auto", origin="upper",
                       interpolation="nearest")
    ax.set_xticks(range(n_grp))
    ax.set_xticklabels(labels, fontsize=6, rotation=90)
    ax.set_yticks(range(n_grp))
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("Source group")
    ax.set_ylabel("Target group")
    ax.set_title("ΔW_EE  (final − warmup),  group × group  "
                 f"(figure channels: {sorted(figure_label_set)})",
                 fontweight="bold")
    # Highlight figure channels
    for k, lab in enumerate(labels):
        if lab in figure_label_set:
            ax.get_xticklabels()[k].set_color("#d62728")
            ax.get_xticklabels()[k].set_fontweight("bold")
            ax.get_yticklabels()[k].set_color("#d62728")
            ax.get_yticklabels()[k].set_fontweight("bold")
    cax2 = fig.add_subplot(gs[3, -1])
    fig.colorbar(im_dw, cax=cax2)

    fig.suptitle(
        f"SFG3 — Baphy-faithful  |  N_E={N_E}  channels={n_chan}  "
        f"trials={int(data['n_trials'])}  "
        f"({total_ms / 1000:.1f} s session)",
        fontsize=13, fontweight="bold", y=1.005,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


# ──────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="SFG3 analysis plot")
    ap.add_argument("npz", type=str, help="Path to SFG3 .npz file")
    args = ap.parse_args()
    p = Path(args.npz)
    if not p.exists():
        print(f"Error: {p} not found")
        sys.exit(1)
    print(f"Loading {p} ...")
    data = load_sfg3(str(p))
    out_dir = p.parent
    plot_sfg3(data, out_dir / f"fig_sfg3_{_ts()}.png")
    print("Done.")


if __name__ == "__main__":
    main()
