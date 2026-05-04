#!/usr/bin/env python3
"""
analyze_ncm_memory.py — Macroscopic trajectory-based analysis of SORN noise memory.
======================================================================================

Reads ``.npz`` files from ``ncm_exposure_task.py`` and produces
publication-quality PNG figures (300 dpi) implementing three
biologically grounded readout strategies:

**Strategy 1 — Template Matching (Trajectory Consistency)**
    Bin X(t) into 50 ms smoothing windows → population trajectory.
    Define a "Stable Template" as the mean trajectory of the last 10
    FRN presentations.  Per-trial Trajectory Distance (1 − Pearson r)
    to this template is the macroscopic *surprisal*.  It should drop
    for FRN as the network locks into a stable attractor, while
    remaining high/noisy for N.

**Strategy 2 — Exact CCBPFS (Lu et al. Fig 3)**
    The paper's core metric: cross-correlation between PSTHs of the
    first and second 500 ms segments, computed in 10 ms bins with the
    first 150 ms trimmed.  Evaluated on Early (1–20) and Late (21–40)
    presentation blocks.

**Strategy 3 — Envelope Decoding**
    Train a Ridge readout on smoothed population states (50 ms windows)
    to decode the broadband amplitude envelope (sum across frequency
    channels, smoothed with a 20 ms kernel).  Evaluate R² per trial.
    FRN decoding should improve as the engram sharpens.

Additionally:
    - Upgraded 6-panel Fig 1 (waveform + spectrogram + spike raster
      with 200 ms zoom window)
    - Synaptic engram formation (W_EE assembly carving)
    - Spike rasters (Lu et al. Fig 3A)

All output: **PNG at 300 dpi**.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from numpy.typing import NDArray
from scipy.stats import sem, pearsonr
from sklearn.linear_model import Ridge


# ──────────────────────────────────────────────────────────────────────
#  Global Style
# ──────────────────────────────────────────────────────────────────────

_PAL = {
    "N": "#333333", "RN": "#2166AC", "FRN": "#D6352B",
    "FRN_light": "#F2A999", "RN_light": "#A3C4E9", "N_light": "#999999",
    "engram": "#2E8B57", "baseline": "#888888",
}
_FS = {"title": 11, "label": 9, "tick": 7, "legend": 7, "panel": 14}
_FIG_DPI = 300


def _setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": _FS["label"],
        "axes.labelsize": _FS["label"],
        "axes.titlesize": _FS["title"],
        "xtick.labelsize": _FS["tick"],
        "ytick.labelsize": _FS["tick"],
        "legend.fontsize": _FS["legend"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.2,
        "savefig.dpi": _FIG_DPI,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    })


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _panel(ax, lbl, x=-0.10, y=1.08):
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=_FS["panel"],
            fontweight="bold", va="top", ha="left")


def _save(fig, path):
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(p), dpi=_FIG_DPI, format="png")
        print(f"  [PNG] → {p}")


# ──────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────

def load(path: str) -> Dict[str, NDArray]:
    return dict(np.load(path, allow_pickle=True))


def _group_by_type(data: Dict) -> Dict[str, List[int]]:
    types = data["trial_types"]
    out: Dict[str, List[int]] = {"N": [], "RN": [], "FRN": []}
    for i, tt in enumerate(types):
        tt = str(tt)
        if tt in out:
            out[tt].append(i)
    return out


def _smooth_1d(x: NDArray, win: int) -> NDArray:
    """Causal boxcar smoothing (no lookahead)."""
    if win <= 1 or len(x) < win:
        return x.copy()
    kernel = np.ones(win) / win
    padded = np.concatenate([np.full(win - 1, x[0]), x])
    return np.convolve(padded, kernel, mode="valid")


def _bin_population_trajectory(
    trial_state: NDArray, bin_width: int = 5
) -> NDArray:
    """Bin (n_frames, N_E) into (n_bins, N_E) by averaging.

    bin_width=5 at 10 ms/frame → 50 ms bins.
    """
    T, N_E = trial_state.shape
    n_bins = T // bin_width
    if n_bins < 1:
        return trial_state.mean(axis=0, keepdims=True)
    trimmed = trial_state[: n_bins * bin_width]
    return trimmed.reshape(n_bins, bin_width, N_E).mean(axis=1)


# ──────────────────────────────────────────────────────────────────────
#  Fig 1 — High-Resolution Input Visualisation
# ──────────────────────────────────────────────────────────────────────

def plot_input_visualisation(
    data: Dict, save_path: Optional[str] = None
) -> plt.Figure:
    """6-panel stacked: full + zoom (200 ms) for waveform, spectrogram,
    and Poisson spike raster."""
    _setup()

    frn_wav = data["frn_wav"]
    frn_spec = data["frn_spec"]
    fs = int(data.get("cfg_fs", 22050))
    n_mels = int(data.get("cfg_n_mels", 64))
    peak_rate = float(data.get("cfg_peak_rate", 0.4))
    sparsity = float(data.get("cfg_sparsity_fraction", 0.10))

    rng = np.random.RandomState(0)
    from noise_spectrogram import spectrogram_to_poisson_spikes
    spikes = spectrogram_to_poisson_spikes(
        frn_spec, peak_rate, rng, sparsity_fraction=sparsity)

    n_frames = spikes.shape[0]
    t_wav = np.arange(len(frn_wav)) / fs * 1000
    half_ms = len(frn_wav) / fs * 500
    stim_dur_ms = len(frn_wav) / fs * 1000
    zoom = (300, 500)
    z_samp = (int(zoom[0] / 1000 * fs), int(zoom[1] / 1000 * fs))
    z_frame = (int(zoom[0] / 1000 * n_frames), int(zoom[1] / 1000 * n_frames))

    fig = plt.figure(figsize=(7.2, 8.0))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.30,
                           width_ratios=[2.5, 1], height_ratios=[1, 1.2, 1])

    # A: Full waveform
    ax = fig.add_subplot(gs[0, 0])
    _panel(ax, "A")
    ax.plot(t_wav, frn_wav, color="k", lw=0.2)
    ax.axvline(half_ms, color=_PAL["FRN"], ls="--", lw=0.8, alpha=0.6)
    ax.axvspan(*zoom, alpha=0.08, color="gold")
    ax.set_ylabel("Amplitude")
    ax.set_xlabel("Time (ms)")
    ax.set_xlim(0, t_wav[-1])
    ax.set_title("FRN Waveform (1 s)")
    _despine(ax)

    # B: Zoomed waveform
    ax = fig.add_subplot(gs[0, 1])
    _panel(ax, "B")
    ax.plot(t_wav[z_samp[0]:z_samp[1]],
            frn_wav[z_samp[0]:z_samp[1]], color="k", lw=0.4)
    ax.set_ylabel("Amplitude")
    ax.set_xlabel("Time (ms)")
    ax.set_title("Zoom: 300–500 ms")
    _despine(ax)

    # C: Full spectrogram
    ax = fig.add_subplot(gs[1, 0])
    _panel(ax, "C")
    ax.imshow(frn_spec, aspect="auto", origin="lower", cmap="magma",
              extent=[0, stim_dur_ms, 0, n_mels], interpolation="bilinear")
    ax.axvline(half_ms, color="w", ls="--", lw=0.6, alpha=0.6)
    ax.axvspan(*zoom, alpha=0.12, color="gold")
    ax.set_ylabel("Mel channel")
    ax.set_xlabel("Time (ms)")
    ax.set_title("Mel Spectrogram")
    _despine(ax)

    # D: Zoomed spectrogram
    ax = fig.add_subplot(gs[1, 1])
    _panel(ax, "D")
    f0, f1 = z_frame
    f1 = min(f1, frn_spec.shape[1])
    ax.imshow(frn_spec[:, f0:f1], aspect="auto", origin="lower", cmap="magma",
              extent=[zoom[0], zoom[1], 0, n_mels], interpolation="bilinear")
    ax.set_ylabel("Mel channel")
    ax.set_xlabel("Time (ms)")
    ax.set_title("Zoom Spectrogram")
    _despine(ax)

    # E: Full spike raster
    ax = fig.add_subplot(gs[2, 0])
    _panel(ax, "E")
    neur, times = np.where(spikes[:, :n_mels].T > 0)
    t_ms = times / n_frames * stim_dur_ms
    ax.scatter(t_ms, neur, s=0.2, c="k", marker="|", linewidths=0.25)
    ax.axvline(half_ms, color=_PAL["FRN"], ls="--", lw=0.6, alpha=0.5)
    ax.axvspan(*zoom, alpha=0.08, color="gold")
    ax.set_ylabel("Input neuron (freq.)")
    ax.set_xlabel("Time (ms)")
    ax.set_xlim(0, stim_dur_ms)
    ax.set_ylim(0, n_mels)
    ax.set_title(f"Poisson Spike Raster (top {int(sparsity*100)}% sparse)")
    _despine(ax)

    # F: Zoomed spike raster
    ax = fig.add_subplot(gs[2, 1])
    _panel(ax, "F")
    m = (t_ms >= zoom[0]) & (t_ms < zoom[1])
    ax.scatter(t_ms[m], neur[m], s=1.5, c="k", marker="|", linewidths=0.5)
    ax.set_ylabel("Input neuron")
    ax.set_xlabel("Time (ms)")
    ax.set_xlim(*zoom)
    ax.set_ylim(0, n_mels)
    ax.set_title("Zoom Spike Raster")
    _despine(ax)

    fig.suptitle("FRN Stimulus — Acoustic Front-End & Temporal Fine Structure",
                 fontsize=10, fontweight="bold", y=0.99)
    _save(fig, save_path)
    return fig


# ──────────────────────────────────────────────────────────────────────
#  Fig 2 — Template Matching / Trajectory Consistency (Surprisal)
# ──────────────────────────────────────────────────────────────────────

def compute_template_surprisal(
    data: Dict, bin_width: int = 5, n_template: int = 10,
) -> Dict[str, NDArray]:
    """Macroscopic surprisal via trajectory distance to a Stable Template.

    1. Bin each trial's X(t) into 50 ms population-rate vectors.
    2. Flatten the binned trajectory into a single long vector.
    3. Build the Stable Template = mean of the last ``n_template`` FRN
       presentations.
    4. For every trial, compute  distance = 1 − Pearson_r(trial, template).

    This distance is the predictive-coding "surprisal" at the
    macroscopic trajectory level.

    Returns dict mapping type → 1-D array of per-trial distances.
    """
    trial_states = data["trial_states"]
    n_trials = trial_states.shape[0]
    groups = _group_by_type(data)

    # Bin all trials
    binned = []
    for i in range(n_trials):
        traj = _bin_population_trajectory(trial_states[i], bin_width)
        binned.append(traj.ravel())  # flat vector

    # Build FRN Stable Template from last n_template presentations
    frn_idxs = groups["FRN"]
    template_idxs = frn_idxs[-n_template:] if len(frn_idxs) >= n_template else frn_idxs
    if not template_idxs:
        return {s: np.array([]) for s in ("N", "RN", "FRN")}
    template = np.mean([binned[i] for i in template_idxs], axis=0)

    # Compute distance for every trial
    result: Dict[str, list] = {"N": [], "RN": [], "FRN": []}
    for stype in ("N", "RN", "FRN"):
        for idx in groups[stype]:
            vec = binned[idx]
            if np.std(vec) < 1e-12 or np.std(template) < 1e-12:
                dist = 1.0
            else:
                r, _ = pearsonr(vec, template)
                dist = 1.0 - r
            result[stype].append(dist)

    return {k: np.array(v) for k, v in result.items()}


def plot_template_surprisal(
    data: Dict, save_path: Optional[str] = None
) -> plt.Figure:
    """Macroscopic Surprisal: trajectory distance to Stable FRN Template."""
    _setup()
    surp = compute_template_surprisal(data)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    fig.suptitle("Trajectory Consistency — Template-Matching Surprisal",
                 fontsize=10, fontweight="bold", y=1.04)

    # A — Distance over presentations
    ax = axes[0]
    _panel(ax, "A")
    for stype, col in [("N", _PAL["N"]), ("RN", _PAL["RN"]),
                        ("FRN", _PAL["FRN"])]:
        vals = surp[stype]
        if len(vals) < 2:
            continue
        x = np.arange(1, len(vals) + 1)
        ax.scatter(x, vals, s=4, alpha=0.3, color=col, edgecolors="none")
        smooth = _smooth_1d(vals, max(3, len(vals) // 8))
        ax.plot(np.arange(1, len(smooth) + 1), smooth,
                color=col, lw=1.5, label=stype)
    ax.set_xlabel("Presentation number (within type)")
    ax.set_ylabel("Trajectory distance (1 − r)")
    ax.set_title("Surprisal Across Trials")
    ax.legend(frameon=False)
    _despine(ax)

    # B — Mean: Early vs Late
    ax = axes[1]
    _panel(ax, "B")
    x_pos = np.arange(3)
    width = 0.35
    early, late = [], []
    for stype in ("N", "RN", "FRN"):
        vals = surp[stype]
        n = len(vals)
        cut = min(20, n // 2)
        early.append(vals[:cut].mean() if cut > 0 else 0)
        late.append(vals[cut:2 * cut].mean() if cut > 0 else 0)

    ax.bar(x_pos - width / 2, early, width,
           color=[_PAL["N_light"], _PAL["RN_light"], _PAL["FRN_light"]],
           edgecolor="k", lw=0.5, label="Early")
    ax.bar(x_pos + width / 2, late, width,
           color=[_PAL["N"], _PAL["RN"], _PAL["FRN"]],
           edgecolor="k", lw=0.5, label="Late")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["N", "RN", "FRN"])
    ax.set_ylabel("Mean trajectory distance")
    ax.set_title("Early vs Late Surprisal")
    ax.legend(frameon=False, fontsize=6)
    _despine(ax)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, save_path)
    return fig


# ──────────────────────────────────────────────────────────────────────
#  Fig 3 — Exact CCBPFS (Lu et al. Fig 3)
# ──────────────────────────────────────────────────────────────────────

def _compute_ccbpfs_single(
    trial_state: NDArray, onset_trim: int = 15,
) -> float:
    """CCBPFS for one trial.

    1. Compute PSTH = mean firing rate across neurons at each 10 ms bin.
    2. Split into first-half and second-half segments.
    3. Trim the first ``onset_trim`` bins (150 ms onset transient).
    4. Pearson r at zero lag.
    """
    n_frames = trial_state.shape[0]
    half = n_frames // 2
    if half <= onset_trim + 2:
        return 0.0

    psth = trial_state.mean(axis=1)  # (n_frames,)
    seg1 = psth[onset_trim:half]
    seg2 = psth[half + onset_trim: half + onset_trim + len(seg1)]

    ml = min(len(seg1), len(seg2))
    if ml < 3:
        return 0.0
    seg1, seg2 = seg1[:ml], seg2[:ml]

    s1 = seg1 - seg1.mean()
    s2 = seg2 - seg2.mean()
    denom = np.sqrt(np.sum(s1 ** 2)) * np.sqrt(np.sum(s2 ** 2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(s1 * s2) / denom)


def compute_ccbpfs(data: Dict) -> Dict[str, Dict[str, NDArray]]:
    """CCBPFS for Early (1–20) and Late (21–40) blocks per type."""
    trial_states = data["trial_states"]
    groups = _group_by_type(data)
    result = {}
    for stype in ("N", "RN", "FRN"):
        idxs = groups[stype]
        early, late = [], []
        for rank, i in enumerate(idxs):
            val = _compute_ccbpfs_single(trial_states[i])
            if rank < 20:
                early.append(val)
            elif rank < 40:
                late.append(val)
        result[stype] = {"early": np.array(early), "late": np.array(late)}
    return result


def compute_ccbpfs_per_trial(data: Dict) -> Dict[str, NDArray]:
    """CCBPFS per trial (all presentations), for time-course plotting."""
    trial_states = data["trial_states"]
    groups = _group_by_type(data)
    result = {}
    for stype in ("N", "RN", "FRN"):
        vals = [_compute_ccbpfs_single(trial_states[i]) for i in groups[stype]]
        result[stype] = np.array(vals)
    return result


def plot_ccbpfs(
    data: Dict, save_path: Optional[str] = None
) -> plt.Figure:
    """Replicate Lu et al. Fig 3: CCBPFS over trials + Early/Late bars."""
    _setup()
    ccb_block = compute_ccbpfs(data)
    ccb_trial = compute_ccbpfs_per_trial(data)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
    fig.suptitle("CCBPFS — Temporal Pattern Match (cf. Lu et al. Fig 3)",
                 fontsize=10, fontweight="bold", y=1.04)

    # A — CCBPFS over presentations (time-course)
    ax = axes[0]
    _panel(ax, "A")
    for stype, col in [("N", _PAL["N"]), ("RN", _PAL["RN"]),
                        ("FRN", _PAL["FRN"])]:
        vals = ccb_trial[stype]
        if len(vals) < 2:
            continue
        x = np.arange(1, len(vals) + 1)
        ax.scatter(x, vals, s=4, alpha=0.3, color=col, edgecolors="none")
        smooth = _smooth_1d(vals, max(3, len(vals) // 8))
        ax.plot(np.arange(1, len(smooth) + 1), smooth,
                color=col, lw=1.5, label=stype)
    ax.set_xlabel("Presentation # (within type)")
    ax.set_ylabel("CCBPFS (Pearson r)")
    ax.set_title("CCBPFS Over Trials")
    ax.axhline(0, color="gray", ls=":", lw=0.5)
    ax.legend(frameon=False)
    _despine(ax)

    # B — Early vs Late bars
    ax = axes[1]
    _panel(ax, "B")
    x_pos = np.arange(3)
    w = 0.35
    ev, lv = [], []
    for stype in ("N", "RN", "FRN"):
        e = ccb_block[stype]["early"]
        l = ccb_block[stype]["late"]
        ev.append(e.mean() if len(e) else 0)
        lv.append(l.mean() if len(l) else 0)
    ax.bar(x_pos - w / 2, ev, w,
           color=[_PAL["N_light"], _PAL["RN_light"], _PAL["FRN_light"]],
           edgecolor="k", lw=0.5, label="Early (1–20)")
    ax.bar(x_pos + w / 2, lv, w,
           color=[_PAL["N"], _PAL["RN"], _PAL["FRN"]],
           edgecolor="k", lw=0.5, label="Late (21–40)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["N", "RN", "FRN"])
    ax.set_ylabel("Mean CCBPFS")
    ax.set_title("Early vs Late")
    ax.axhline(0, color="gray", ls=":", lw=0.5)
    ax.legend(frameon=False, fontsize=6)
    _despine(ax)

    # C — ΔCCBPFS (Late − Early)
    ax = axes[2]
    _panel(ax, "C")
    for stype, col in [("RN", _PAL["RN"]), ("FRN", _PAL["FRN"])]:
        e = ccb_block[stype]["early"]
        l = ccb_block[stype]["late"]
        if len(e) and len(l):
            ax.bar(stype, l.mean() - e.mean(), color=col, alpha=0.7,
                   edgecolor="k", lw=0.5)
    ax.set_ylabel("ΔCCBPFS (Late − Early)")
    ax.set_title("Change After Exposure")
    ax.axhline(0, color="gray", ls=":", lw=0.5)
    _despine(ax)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, save_path)
    return fig


# ──────────────────────────────────────────────────────────────────────
#  Fig 4 — Envelope Decoding
# ──────────────────────────────────────────────────────────────────────

def _extract_broadband_envelope(
    trial_input: NDArray, n_mels: int, smooth_win: int = 2,
) -> NDArray:
    """Broadband envelope = sum of spectrogram amplitudes across channels,
    smoothed with a boxcar of ``smooth_win`` frames (≈ 20 ms at 10 ms/frame).

    Parameters
    ----------
    trial_input : (n_frames, N_E) — raw Poisson spike input.
    n_mels : int — number of actual Mel channels (rest is zero-pad).
    smooth_win : int — smoothing kernel width in frames.

    Returns
    -------
    envelope : (n_frames,) — smoothed broadband envelope.
    """
    spec_part = trial_input[:, :n_mels]   # (n_frames, n_mels)
    broadband = spec_part.sum(axis=1)      # (n_frames,)
    return _smooth_1d(broadband, smooth_win)


def compute_envelope_decoding(
    data: Dict, alpha: float = 10.0, bin_width: int = 5,
    smooth_win: int = 2,
) -> Dict[str, NDArray]:
    """Train a Ridge readout: smoothed X(t) → broadband envelope.

    Training uses the first 30 % of all trials.  R² is evaluated
    per-trial for each type.

    Returns dict mapping type → 1-D array of per-trial R² values.
    """
    trial_states = data["trial_states"]   # (n_trials, T, N_E)
    trial_inputs = data["trial_inputs"]   # (n_trials, T, N_E)
    n_trials, T, N_E = trial_states.shape
    n_mels = int(data.get("cfg_n_mels", 64))

    n_train = max(5, int(0.3 * n_trials))

    # Build training data: binned states → envelope
    X_list, Y_list = [], []
    for i in range(n_train):
        binned = _bin_population_trajectory(trial_states[i], bin_width)
        env = _extract_broadband_envelope(trial_inputs[i], n_mels, smooth_win)
        # Bin the envelope to match
        n_bins = binned.shape[0]
        env_binned = env[:n_bins * bin_width].reshape(n_bins, bin_width).mean(axis=1)
        X_list.append(binned)
        Y_list.append(env_binned)

    if not X_list:
        return {s: np.array([]) for s in ("N", "RN", "FRN")}

    X_train = np.vstack(X_list)
    Y_train = np.concatenate(Y_list)

    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(X_train, Y_train)

    # Evaluate per-trial R²
    groups = _group_by_type(data)
    result: Dict[str, list] = {"N": [], "RN": [], "FRN": []}
    for stype in ("N", "RN", "FRN"):
        for idx in groups[stype]:
            binned = _bin_population_trajectory(trial_states[idx], bin_width)
            env = _extract_broadband_envelope(trial_inputs[idx], n_mels, smooth_win)
            n_bins = binned.shape[0]
            env_binned = env[:n_bins * bin_width].reshape(n_bins, bin_width).mean(axis=1)

            y_pred = model.predict(binned)
            ss_res = np.sum((env_binned - y_pred) ** 2)
            ss_tot = np.sum((env_binned - env_binned.mean()) ** 2)
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            result[stype].append(float(r2))

    return {k: np.array(v) for k, v in result.items()}


def plot_envelope_decoding(
    data: Dict, save_path: Optional[str] = None
) -> plt.Figure:
    """Broadband Envelope Decoding R² across trials."""
    _setup()
    env_r2 = compute_envelope_decoding(data)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    fig.suptitle("Broadband Envelope Decoding (Macroscopic TFS Proxy)",
                 fontsize=10, fontweight="bold", y=1.04)

    # A — R² over presentations
    ax = axes[0]
    _panel(ax, "A")
    for stype, col in [("N", _PAL["N"]), ("RN", _PAL["RN"]),
                        ("FRN", _PAL["FRN"])]:
        vals = env_r2[stype]
        if len(vals) < 2:
            continue
        x = np.arange(1, len(vals) + 1)
        ax.scatter(x, vals, s=4, alpha=0.3, color=col, edgecolors="none")
        smooth = _smooth_1d(vals, max(3, len(vals) // 8))
        ax.plot(np.arange(1, len(smooth) + 1), smooth,
                color=col, lw=1.5, label=stype)
    ax.set_xlabel("Presentation # (within type)")
    ax.set_ylabel("$R^2$ (envelope decoding)")
    ax.set_title("Envelope Reconstruction Over Trials")
    ax.legend(frameon=False)
    _despine(ax)

    # B — Early vs Late
    ax = axes[1]
    _panel(ax, "B")
    x_pos = np.arange(3)
    w = 0.35
    ev, lv = [], []
    for stype in ("N", "RN", "FRN"):
        vals = env_r2[stype]
        n = len(vals)
        cut = min(20, n // 2)
        ev.append(vals[:cut].mean() if cut > 0 else 0)
        lv.append(vals[cut:2 * cut].mean() if cut > 0 else 0)
    ax.bar(x_pos - w / 2, ev, w,
           color=[_PAL["N_light"], _PAL["RN_light"], _PAL["FRN_light"]],
           edgecolor="k", lw=0.5, label="Early")
    ax.bar(x_pos + w / 2, lv, w,
           color=[_PAL["N"], _PAL["RN"], _PAL["FRN"]],
           edgecolor="k", lw=0.5, label="Late")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["N", "RN", "FRN"])
    ax.set_ylabel("Mean $R^2$")
    ax.set_title("Early vs Late Envelope Fidelity")
    ax.legend(frameon=False, fontsize=6)
    _despine(ax)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, save_path)
    return fig


# ──────────────────────────────────────────────────────────────────────
#  Fig 5 — Synaptic Engram Formation
# ──────────────────────────────────────────────────────────────────────

def compute_engram(data: Dict, top_frac: float = 0.2) -> Dict[str, object]:
    trial_states = data["trial_states"]
    W_pre, W_post = data["W_EE_pre"], data["W_EE_post"]
    mask = data["mask_EE"]
    N_E = W_pre.shape[0]
    ne = max(1, int(top_frac * N_E))
    groups = _group_by_type(data)

    frn_late = groups["FRN"][20:40] if len(groups["FRN"]) > 20 else groups["FRN"][-10:]
    frn_rates = (np.mean([trial_states[i].mean(axis=0) for i in frn_late], axis=0)
                 if frn_late else np.zeros(N_E))
    n_late = groups["N"][20:40] if len(groups["N"]) > 20 else groups["N"][-10:]
    n_rates = (np.mean([trial_states[i].mean(axis=0) for i in n_late], axis=0)
               if n_late else np.zeros(N_E))

    ranked = np.argsort(frn_rates)[::-1]
    engram, baseline = ranked[:ne], ranked[ne:]

    def _sm(W, idx):
        sub = W[np.ix_(idx, idx)]
        m = mask[np.ix_(idx, idx)]
        a = sub[m > 0]
        return float(a.mean()) if len(a) else 0.0

    return {
        "engram_idx": engram, "baseline_idx": baseline,
        "frn_rates": frn_rates, "n_rates": n_rates,
        "w_engram_pre": _sm(W_pre, engram),
        "w_engram_post": _sm(W_post, engram),
        "w_baseline_pre": _sm(W_pre, baseline),
        "w_baseline_post": _sm(W_post, baseline),
    }


def plot_engram(data: Dict, save_path: Optional[str] = None) -> plt.Figure:
    _setup()
    eng = compute_engram(data)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8))
    fig.suptitle("Synaptic Engram Formation — STDP Assembly Carving",
                 fontsize=10, fontweight="bold", y=1.03)

    ax = axes[0]
    _panel(ax, "A")
    si = np.concatenate([eng["engram_idx"], eng["baseline_idx"]])
    ax.imshow(data["W_EE_post"][np.ix_(si, si)], cmap="inferno",
              aspect="auto", vmin=0, interpolation="nearest")
    ne = len(eng["engram_idx"])
    ax.axhline(ne - 0.5, color="w", lw=0.8, ls="--")
    ax.axvline(ne - 0.5, color="w", lw=0.8, ls="--")
    ax.set_xlabel("Pre-syn")
    ax.set_ylabel("Post-syn")
    ax.set_title("$W_{EE}$ Post (sorted)")
    _despine(ax)

    ax = axes[1]
    _panel(ax, "B")
    labels = ["Eng\npre", "Eng\npost", "Base\npre", "Base\npost"]
    vals = [eng["w_engram_pre"], eng["w_engram_post"],
            eng["w_baseline_pre"], eng["w_baseline_post"]]
    cols = [_PAL["engram"]] * 2 + [_PAL["baseline"]] * 2
    alps = [0.5, 1.0, 0.5, 1.0]
    bars = ax.bar(range(4), vals, color=cols, edgecolor="k", lw=0.5)
    for b, a in zip(bars, alps):
        b.set_alpha(a)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("Mean $W_{EE}$")
    ax.set_title("Assembly Weights")
    de = eng["w_engram_post"] - eng["w_engram_pre"]
    db = eng["w_baseline_post"] - eng["w_baseline_pre"]
    ax.annotate(f"Δ={de:+.4f}", xy=(0.5, max(vals[:2]) * 1.03),
                ha="center", fontsize=5, color=_PAL["engram"])
    ax.annotate(f"Δ={db:+.4f}", xy=(2.5, max(vals[2:]) * 1.03),
                ha="center", fontsize=5, color=_PAL["baseline"])
    _despine(ax)

    ax = axes[2]
    _panel(ax, "C")
    ax.scatter(eng["n_rates"], eng["frn_rates"], s=5, alpha=0.4,
               color=_PAL["FRN"], edgecolors="none")
    ax.scatter(eng["n_rates"][eng["engram_idx"]],
               eng["frn_rates"][eng["engram_idx"]],
               s=8, alpha=0.7, color=_PAL["engram"],
               edgecolors="k", lw=0.3, label="Engram")
    lim = max(eng["frn_rates"].max(), eng["n_rates"].max(), 1e-6) * 1.1
    ax.plot([0, lim], [0, lim], "k:", lw=0.5)
    ax.set_xlabel("N rate (late)")
    ax.set_ylabel("FRN rate (late)")
    ax.set_title("Neuron Selectivity")
    ax.legend(frameon=False, fontsize=6)
    _despine(ax)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, save_path)
    return fig


# ──────────────────────────────────────────────────────────────────────
#  Fig 6 — Raster Plots
# ──────────────────────────────────────────────────────────────────────

def plot_rasters(
    data: Dict, save_path: Optional[str] = None,
    n_neurons: int = 50, n_trials_show: int = 40,
) -> plt.Figure:
    _setup()
    trial_states = data["trial_states"]
    groups = _group_by_type(data)

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.5), sharex=True)
    fig.suptitle("Spike Rasters Aligned to Stimulus Onset (cf. Fig 3A)",
                 fontsize=10, fontweight="bold", y=0.99)

    for ax, (stype, colour, title) in zip(axes, [
        ("FRN", _PAL["FRN"], "Frozen Repeated Noise (FRN)"),
        ("RN", _PAL["RN"], "Repeated Noise (RN)"),
        ("N", _PAL["N"], "Novel Noise (N)"),
    ]):
        idxs = groups[stype][:n_trials_show]
        if not idxs:
            ax.set_title(f"{title} — no data")
            continue
        for rank, idx in enumerate(idxs):
            ts = trial_states[idx][:, :n_neurons]
            spike_t, spike_n = np.where(ts.T > 0)
            ax.scatter(spike_n, spike_t + rank * n_neurons,
                       s=0.08, c=colour, marker="|", linewidths=0.15)
        n_show = len(idxs)
        ax.set_ylabel(f"{title}\n({n_show} trials)")
        ax.set_ylim(0, n_show * n_neurons)
        for i in range(1, n_show):
            ax.axhline(i * n_neurons, color="gray", lw=0.15, alpha=0.3)
        _despine(ax)

    axes[-1].set_xlabel("SORN timestep (≈10 ms bins)")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, save_path)
    return fig


# ──────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Analyse NCM repeated-noise SORN experiments")
    parser.add_argument("npz_files", nargs="+")
    parser.add_argument("--out_dir", default="results/ncm_noise/figures")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for npz in args.npz_files:
        stem = Path(npz).stem
        print(f"\n{'═' * 60}")
        print(f"  Analysing: {npz}")
        print(f"{'═' * 60}")

        data = load(npz)

        # Summary
        surp = compute_template_surprisal(data)
        ccb_b = compute_ccbpfs(data)
        env = compute_envelope_decoding(data)
        eng = compute_engram(data)

        print(f"\n  ── Summary ──")
        for s in ("N", "RN", "FRN"):
            sv = surp[s]
            ev = env[s]
            if len(sv):
                print(f"  {s:>3}  surprisal={sv.mean():.4f}±{sem(sv):.4f}"
                      f"  env_R²={ev.mean():.4f}±{sem(ev):.4f}")
        for s in ("N", "RN", "FRN"):
            e, l = ccb_b[s]["early"], ccb_b[s]["late"]
            if len(e) and len(l):
                print(f"  CCBPFS {s}: early={e.mean():.4f} "
                      f"late={l.mean():.4f} Δ={l.mean() - e.mean():+.4f}")
        de = eng["w_engram_post"] - eng["w_engram_pre"]
        db = eng["w_baseline_post"] - eng["w_baseline_pre"]
        print(f"  W_EE engram Δ={de:+.5f}  baseline Δ={db:+.5f}")

        for fn, name in [
            (plot_input_visualisation, "fig1_input"),
            (plot_template_surprisal, "fig2_surprisal"),
            (plot_ccbpfs, "fig3_ccbpfs"),
            (plot_envelope_decoding, "fig4_envelope"),
            (plot_engram, "fig5_engram"),
            (plot_rasters, "fig6_rasters"),
        ]:
            fig = fn(data, save_path=str(out / f"{stem}_{name}.png"))
            plt.close(fig)

    print(f"\n  All analyses complete.  Figures → {out}/")


if __name__ == "__main__":
    main()
