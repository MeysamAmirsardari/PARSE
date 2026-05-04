#!/usr/bin/env python3
"""
task/local_global/analyze_mechanistic.py
=========================================
Mechanistic analysis: *how* does the SORN learn local-global oddball
regularities?

Figures produced
----------------
  Fig 4 — Synfire-chain structure in W_EE
  Fig 5 — Learning dynamics (weight, threshold, eigenvalue evolution)
  Fig 6 — Neural ablation (progressive lesion curves)
  Fig 7 — Inhibition role (post-hoc ablation: freeze → remove I → test)
  Fig 8 — Assembly & effective-connectivity structure
  Fig 9 — Effective dimensionality & participation ratio

Usage
-----
  python analyze_mechanistic.py --npz_path results/local_global/*.npz
  python analyze_mechanistic.py --npz_path <path> --pkl_path <path>
"""

from __future__ import annotations

import sys
import pickle
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
from numpy.typing import NDArray
from scipy import stats as sp_stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.colors as mcolors

_PROJECT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from sorn.model import SORN
from sorn.config import SornParams, STDParams
from task.local_global.config import get_preset, LocalGlobalConfig


# ══════════════════════════════════════════════════════════════════
#  STYLE
# ══════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "lines.linewidth": 1.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

COL = {
    "run1_std": "#2166AC", "run1_dev": "#B2182B",
    "run2_std": "#4DAF4A", "run2_dev": "#FF7F00",
    "type1": "#7570B3", "type2": "#D95F02", "type3": "#1B9E77",
    "intact": "#2166AC", "ablated": "#B2182B",
    "warmup": "#999999", "hab": "#4DAF4A", "test": "#E41A1C",
    "selective": "#E41A1C", "random": "#999999",
}


def _plab(ax, lab, x=-0.14, y=1.08):
    ax.text(x, y, lab, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left")


def _savefig(fig, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(p))
    plt.close(fig)
    print(f"  Saved: {p}")


# ══════════════════════════════════════════════════════════════════
#  DATA LOADER
# ══════════════════════════════════════════════════════════════════

def load_data(npz_path: str) -> dict:
    raw = np.load(npz_path, allow_pickle=True)
    d = {k: raw[k] for k in raw.files}
    for k in list(d.keys()):
        if hasattr(d[k], "dtype") and d[k].dtype.kind == "S":
            d[k] = np.array([s.decode() for s in d[k]])
    for k in ("N_E", "N_U", "channels_per_tone", "warmup_steps", "seed",
              "TONE_DUR", "TONE_GAP", "SEQ_GAP", "SEQ_STEPS",
              "N_TONES", "N_HAB", "N_TEST"):
        if k in d:
            d[k] = int(d[k])
    for k in ("projection_density", "eta_stdp", "eta_ip", "std_U"):
        if k in d:
            d[k] = float(d[k])
    for k in ("enable_std", "ablate_inhibition"):
        if k in d:
            d[k] = bool(d[k])
    return d


def load_pkl(pkl_path: str) -> dict:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


# ══════════════════════════════════════════════════════════════════
#  HELPER: reconstruct SORN from saved state
# ══════════════════════════════════════════════════════════════════

def _rebuild_sorn(pkl: dict, run: str) -> SORN:
    """Reconstruct a SORN from the pickle state dict."""
    sorn = SORN(pkl["params"])
    sorn.load_state_dict(pkl[f"{run}_state"])
    return sorn


def _rebuild_encoder_patterns(d: dict) -> dict:
    """Get encoder patterns from npz data."""
    return {"X": d["pattern_X"], "Y": d["pattern_Y"]}


# ══════════════════════════════════════════════════════════════════
#  FIG 4: SYNFIRE-CHAIN ANALYSIS
# ══════════════════════════════════════════════════════════════════

def _detect_chains(W_EE: NDArray, mask_X: NDArray, mask_Y: NDArray,
                   threshold_percentile: float = 95) -> dict:
    """
    Detect synfire-chain-like sequential structure in W_EE.

    Approach: compute the one-step transition probability matrix
    P[i,j] = W_EE[j,i] (column i → row j drive), then look for
    sequential motifs by measuring chain strength along the
    X→X→...→X and X→X→...→Y pathways.
    """
    N = W_EE.shape[0]
    # Transition strength: P[i→j] = W_EE[j,i] (j receives from i)
    P = W_EE.T.copy()
    np.fill_diagonal(P, 0)

    # Chain strength: product of transition weights along a path
    # We compute the mean transition strength within/between groups
    groups = {
        "X": np.where(mask_X)[0],
        "Y": np.where(mask_Y)[0],
        "other": np.where(~mask_X & ~mask_Y)[0],
    }

    trans = {}
    for src_name, src_idx in groups.items():
        for tgt_name, tgt_idx in groups.items():
            if len(src_idx) == 0 or len(tgt_idx) == 0:
                trans[(src_name, tgt_name)] = 0.0
                continue
            block = P[np.ix_(tgt_idx, src_idx)]
            trans[(src_name, tgt_name)] = float(block.mean())

    # Multi-step propagation (chain detection)
    # P^k gives k-step transition probabilities
    P_norm = P / (P.sum(axis=0, keepdims=True) + 1e-12)
    chain_depths = {}
    for k in range(1, 6):
        Pk = np.linalg.matrix_power(P_norm, k)
        for src, tgt in [("X", "X"), ("X", "Y"), ("Y", "Y"), ("Y", "X")]:
            si, ti = groups[src], groups[tgt]
            if len(si) > 0 and len(ti) > 0:
                chain_depths[(src, tgt, k)] = float(Pk[np.ix_(ti, si)].mean())

    # Eigenvalue analysis of P (spectral radius = edge of chaos)
    eigs = np.linalg.eigvals(P_norm)
    spectral_radius = float(np.max(np.abs(eigs)))

    # Strong-path detection: find the strongest sequential path of length 5
    # using greedy forward search from each X-selective neuron
    threshold = np.percentile(P[P > 0], threshold_percentile) if (P > 0).any() else 0
    strong_P = (P > threshold).astype(float) * P

    chain_lengths = []
    for start in groups["X"][:20]:  # sample from X neurons
        path = [start]
        current = start
        for step in range(10):
            candidates = np.where(strong_P[:, current] > 0)[0]
            candidates = candidates[~np.isin(candidates, path)]
            if len(candidates) == 0:
                break
            nxt = candidates[np.argmax(strong_P[candidates, current])]
            path.append(nxt)
            current = nxt
        chain_lengths.append(len(path))

    return {
        "trans": trans,
        "chain_depths": chain_depths,
        "spectral_radius": spectral_radius,
        "chain_lengths": chain_lengths,
        "P": P,
        "groups": groups,
    }


def plot_synfire_chains(d: dict, outdir: str):
    """Fig 4: Synfire-chain structure."""
    N_E = d["N_E"]
    mask_X, mask_Y = d["mask_X"], d["mask_Y"]

    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 3, hspace=0.40, wspace=0.40,
                  left=0.07, right=0.96, top=0.92, bottom=0.07)

    for ri, (run_label, prefix) in enumerate([
        ("Run 1 (std=xxxxx)", "run1"),
        ("Run 2 (std=xxxxy)", "run2"),
    ]):
        W_EE = d[f"{prefix}_W_EE"]
        chain = _detect_chains(W_EE, mask_X, mask_Y)

        # Panel A/D: Transition-strength matrix (group-level)
        ax = fig.add_subplot(gs[ri, 0])
        _plab(ax, "A" if ri == 0 else "D")
        gnames = ["X", "Y", "other"]
        tmat = np.zeros((3, 3))
        for i, src in enumerate(gnames):
            for j, tgt in enumerate(gnames):
                tmat[j, i] = chain["trans"].get((src, tgt), 0)
        im = ax.imshow(tmat, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(3)); ax.set_xticklabels(gnames)
        ax.set_yticks(range(3)); ax.set_yticklabels(gnames)
        ax.set_xlabel("Source group"); ax.set_ylabel("Target group")
        ax.set_title(f"Transition strength\n{run_label}")
        plt.colorbar(im, ax=ax, shrink=0.7)
        for i in range(3):
            for j in range(3):
                ax.text(i, j, f"{tmat[j,i]:.4f}", ha="center", va="center",
                        fontsize=7, color="white" if tmat[j,i] > tmat.max()*0.6 else "black")

        # Panel B/E: Multi-step chain depth
        ax = fig.add_subplot(gs[ri, 1])
        _plab(ax, "B" if ri == 0 else "E")
        for (src, tgt), col, ls in [
            (("X", "X"), COL["run1_std"], "-"),
            (("X", "Y"), COL["run1_dev"], "--"),
            (("Y", "Y"), COL["run2_std"], "-"),
            (("Y", "X"), COL["run2_dev"], "--"),
        ]:
            ks = sorted([k for (s, t, k) in chain["chain_depths"] if s == src and t == tgt])
            vals = [chain["chain_depths"][(src, tgt, k)] for k in ks]
            ax.plot(ks, vals, color=col, ls=ls, marker="o", ms=4,
                    label=f"{src}→{tgt}")
        ax.set_xlabel("Chain depth (steps)")
        ax.set_ylabel("Mean transition probability")
        ax.set_title(f"Multi-step propagation\n{run_label}")
        ax.legend(frameon=False, fontsize=7)

        # Panel C/F: Chain length histogram + spectral radius
        ax = fig.add_subplot(gs[ri, 2])
        _plab(ax, "C" if ri == 0 else "F")
        lengths = chain["chain_lengths"]
        ax.hist(lengths, bins=range(1, max(lengths) + 2), color=COL["type1"],
                alpha=0.7, edgecolor="white", lw=0.5)
        ax.axvline(np.mean(lengths), color="red", ls="--", lw=1,
                    label=f"mean={np.mean(lengths):.1f}")
        ax.set_xlabel("Chain length (neurons)")
        ax.set_ylabel("Count")
        ax.set_title(f"Sequential path lengths\n"
                      f"spectral radius={chain['spectral_radius']:.3f}")
        ax.legend(frameon=False)

    fig.suptitle("Fig 4 — Synfire-Chain Structure in W_EE", fontsize=13,
                 fontweight="bold", y=0.97)
    _savefig(fig, f"{outdir}/fig4_synfire_chains.png")


# ══════════════════════════════════════════════════════════════════
#  FIG 5: LEARNING DYNAMICS
# ══════════════════════════════════════════════════════════════════

def plot_learning_dynamics(d: dict, outdir: str):
    """Fig 5: Weight, threshold, eigenvalue, and firing rate evolution."""
    if "dyn_snap_steps" not in d:
        print("  [SKIP] Fig 5: no dynamics data (record_dynamics=False?)")
        return

    steps  = d["dyn_snap_steps"]
    phases = d["dyn_snap_phase"]
    if hasattr(phases[0], "decode"):
        phases = np.array([p.decode() for p in phases])

    fig = plt.figure(figsize=(14, 12))
    gs = GridSpec(3, 2, hspace=0.40, wspace=0.35,
                  left=0.08, right=0.96, top=0.93, bottom=0.06)

    # Phase colouring
    phase_cols = {"init": "k", "warmup": COL["warmup"],
                  "warmup_end": COL["warmup"],
                  "hab1_end": COL["hab"], "test1_end": COL["test"],
                  "hab2_end": COL["hab"], "test2_end": COL["test"]}

    def _phase_bg(ax):
        """Add light background shading for phase boundaries."""
        for ph, col in [("warmup", "#f0f0f0"), ("hab", "#e8f5e9"),
                         ("test", "#fce4ec")]:
            mask = np.array([ph in str(p) for p in phases])
            if mask.any():
                idx = np.where(mask)[0]
                ax.axvspan(steps[idx[0]], steps[idx[-1]],
                           alpha=0.15, color=col, zorder=0)

    # A: Firing rate
    ax = fig.add_subplot(gs[0, 0])
    _plab(ax, "A")
    ax.plot(steps, d["dyn_rate_E"], color=COL["run1_std"], lw=1, label="E rate")
    ax.plot(steps, d["dyn_rate_I"], color=COL["run1_dev"], lw=1, alpha=0.6,
            label="I rate")
    _phase_bg(ax)
    ax.set_xlabel("Step"); ax.set_ylabel("Firing rate")
    ax.set_title("Population firing rates"); ax.legend(frameon=False)

    # B: Threshold evolution
    ax = fig.add_subplot(gs[0, 1])
    _plab(ax, "B")
    ax.plot(steps, d["dyn_T_E_mean"], color=COL["type1"], lw=1.2, label="mean T_E")
    ax.fill_between(steps,
                     d["dyn_T_E_mean"] - d["dyn_T_E_std"],
                     d["dyn_T_E_mean"] + d["dyn_T_E_std"],
                     alpha=0.2, color=COL["type1"])
    _phase_bg(ax)
    ax.set_xlabel("Step"); ax.set_ylabel("Threshold")
    ax.set_title("Intrinsic plasticity (T_E)"); ax.legend(frameon=False)

    # C: W_EE statistics
    ax = fig.add_subplot(gs[1, 0])
    _plab(ax, "C")
    ax.plot(steps, d["dyn_W_EE_mean"], color=COL["type2"], lw=1.2, label="mean W_EE")
    ax.fill_between(steps,
                     np.array(d["dyn_W_EE_mean"]) - np.array(d["dyn_W_EE_std"]),
                     np.array(d["dyn_W_EE_mean"]) + np.array(d["dyn_W_EE_std"]),
                     alpha=0.2, color=COL["type2"])
    _phase_bg(ax)
    ax.set_xlabel("Step"); ax.set_ylabel("Weight")
    ax.set_title("Excitatory weight evolution (W_EE)"); ax.legend(frameon=False)

    # D: Sparsity
    ax = fig.add_subplot(gs[1, 1])
    _plab(ax, "D")
    ax.plot(steps, d["dyn_W_EE_sparsity"], color=COL["type3"], lw=1.2)
    _phase_bg(ax)
    ax.set_xlabel("Step"); ax.set_ylabel("Sparsity (frac. zero)")
    ax.set_title("Structural plasticity (W_EE sparsity)")

    # E: Top eigenvalues
    ax = fig.add_subplot(gs[2, 0])
    _plab(ax, "E")
    eigs = np.array(d["dyn_eig_top5"])
    for i in range(min(5, eigs.shape[1])):
        alpha = 1.0 - 0.15 * i
        ax.plot(steps, eigs[:, i], lw=1, alpha=alpha,
                label=f"eig_{i+1}" if i < 3 else None)
    ax.axhline(1.0, color="red", ls=":", lw=0.8, label="critical (=1)")
    _phase_bg(ax)
    ax.set_xlabel("Step"); ax.set_ylabel("Eigenvalue (real)")
    ax.set_title("Edge-of-chaos indicator (top eigenvalues of W_EE)")
    ax.legend(frameon=False, fontsize=7)

    # F: Weight difference (pre vs post learning) — if full matrices saved
    ax = fig.add_subplot(gs[2, 1])
    _plab(ax, "F")
    if "checkpoint_W_EE" in d and "run1_W_EE" in d:
        W_pre = d["checkpoint_W_EE"]
        W_post = d["run1_W_EE"]
        dW = W_post - W_pre
        vmax = max(abs(dW.min()), abs(dW.max()), 1e-8)
        im = ax.imshow(dW, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       aspect="auto", interpolation="nearest")
        plt.colorbar(im, ax=ax, shrink=0.7, label="dW")
        ax.set_title("W_EE change (post - pre learning, Run 1)")
        ax.set_xlabel("Pre-synaptic"); ax.set_ylabel("Post-synaptic")
    else:
        ax.text(0.5, 0.5, "No checkpoint data", transform=ax.transAxes,
                ha="center", va="center", fontsize=12, color="grey")
        ax.set_title("W_EE change (not available)")

    fig.suptitle("Fig 5 — Learning Dynamics", fontsize=13,
                 fontweight="bold", y=0.97)
    _savefig(fig, f"{outdir}/fig5_learning_dynamics.png")


# ══════════════════════════════════════════════════════════════════
#  FIG 6: NEURAL ABLATION
# ══════════════════════════════════════════════════════════════════

def _compute_deviant_score(d: dict, run: str, measure_fn) -> float:
    """Compute mean measure at 5th tone for deviants in a run."""
    measure = measure_fn(d, run)
    pos = d[f"{run}_meta_tone_pos"].astype(int)
    dev = d[f"{run}_meta_is_deviant"]
    vals = measure[(pos == 4) & dev]
    return float(vals.mean()) if len(vals) > 0 else 0.0


def _template_distance(d: dict, run: str) -> NDArray:
    """Simple template distance measure for ablation tests."""
    states = d[f"{run}_onset_states"]
    pos = d[f"{run}_meta_tone_pos"].astype(int)
    is_std = d[f"{run}_meta_is_standard"]

    # Build template from standards
    templates = {}
    for p in range(5):
        mask = (pos == p) & is_std
        if mask.any():
            templates[p] = states[mask].mean(axis=0)

    dist = np.zeros(len(states))
    for i in range(len(states)):
        p = pos[i]
        if p in templates:
            dist[i] = np.linalg.norm(states[i] - templates[p])
    return dist


def _run_ablation_test(pkl: dict, d: dict, neuron_indices: NDArray,
                       run: str = "run1") -> dict:
    """
    Ablate specific neurons from a trained SORN and measure impact.

    Ablation = clamp neuron spike output to 0 by zeroing its outgoing
    W_EE row and incoming W_EE column (effectively silencing it).
    """
    sorn = _rebuild_sorn(pkl, run)

    # Ablate: zero outgoing connections (row in W_EE.T = column in W_EE)
    for idx in neuron_indices:
        sorn.W_EE[idx, :] = 0.0   # no outgoing drive
        sorn.W_EE[:, idx] = 0.0   # no incoming drive
        sorn.mask_EE[idx, :] = 0
        sorn.mask_EE[:, idx] = 0

    # Run a short test: present standards and deviants, measure response
    N_E = d["N_E"]
    patterns = _rebuild_encoder_patterns(d)
    mask_X, mask_Y = d["mask_X"], d["mask_Y"]

    # Present 20 xxxxx and 5 xxxxy sequences, collect 5th-tone FR
    from task.local_global.local_global_task import (
        ToneEncoder, generate_seq_inputs, SEQ_TONES,
    )
    from task.local_global.config import get_preset

    cfg = get_preset("default")  # just for timing params

    fr_std, fr_dev = [], []
    for seq_type in (["xxxxx"] * 20 + ["xxxxy"] * 5):
        tones = SEQ_TONES[seq_type]
        t = 0
        for ti, tone in enumerate(tones):
            u = patterns[tone].copy() if tone in patterns else np.zeros(N_E)
            for _ in range(cfg.tone_dur):
                state = sorn.forward(u, plastic=False)
                if ti == 4 and _ == 0:  # 5th tone onset
                    fr_sel = state[mask_X].mean() if tone == "X" else state[mask_Y].mean()
                    if seq_type == "xxxxx":
                        fr_std.append(fr_sel)
                    else:
                        fr_dev.append(fr_sel)
                t += 1
            if ti < len(tones) - 1:
                for _ in range(cfg.tone_gap):
                    sorn.forward(np.zeros(N_E), plastic=False)
        # Gap
        for _ in range(min(500, cfg.seq_gap)):
            sorn.forward(np.zeros(N_E), plastic=False)

    return {
        "fr_std_mean": float(np.mean(fr_std)) if fr_std else 0.0,
        "fr_dev_mean": float(np.mean(fr_dev)) if fr_dev else 0.0,
        "fr_diff": float(np.mean(fr_dev) - np.mean(fr_std)) if fr_std and fr_dev else 0.0,
    }


def plot_neural_ablation(d: dict, pkl: dict, outdir: str):
    """Fig 6: Progressive ablation of selective vs random neurons."""
    N_E = d["N_E"]
    mask_X, mask_Y = d["mask_X"], d["mask_Y"]

    fig = plt.figure(figsize=(14, 7))
    gs = GridSpec(2, 3, hspace=0.45, wspace=0.40,
                  left=0.08, right=0.96, top=0.90, bottom=0.08)

    for ri, run in enumerate(["run1", "run2"]):
        W_EE = d[f"{run}_W_EE"]

        # Compute selectivity: diff in outgoing weights to X vs Y groups
        out_to_X = W_EE[:, mask_X].sum(axis=1) if mask_X.any() else np.zeros(N_E)
        out_to_Y = W_EE[:, mask_Y].sum(axis=1) if mask_Y.any() else np.zeros(N_E)
        selectivity = np.abs(out_to_X - out_to_Y)
        selective_order = np.argsort(selectivity)[::-1]  # most selective first

        rng_abl = np.random.RandomState(123)
        random_order = rng_abl.permutation(N_E)

        # Progressive ablation: 0%, 5%, 10%, 20%, 30%, 50%
        fracs = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
        results_sel, results_rnd = [], []

        for frac in fracs:
            n_remove = int(frac * N_E)
            if n_remove == 0:
                res = _run_ablation_test(pkl, d, np.array([], dtype=int), run)
            else:
                res = _run_ablation_test(pkl, d, selective_order[:n_remove], run)
            results_sel.append(res)

            if n_remove == 0:
                results_rnd.append(res)
            else:
                res_r = _run_ablation_test(pkl, d, random_order[:n_remove], run)
                results_rnd.append(res_r)

        # Panel A/D: Deviant response vs ablation fraction
        ax = fig.add_subplot(gs[ri, 0])
        _plab(ax, "A" if ri == 0 else "D")
        ax.plot(fracs, [r["fr_dev_mean"] for r in results_sel],
                color=COL["selective"], marker="o", ms=5, label="Selective")
        ax.plot(fracs, [r["fr_dev_mean"] for r in results_rnd],
                color=COL["random"], marker="s", ms=5, label="Random")
        ax.set_xlabel("Fraction ablated")
        ax.set_ylabel("Mean deviant FR (5th tone)")
        ax.set_title(f"Deviant response decay — {run.upper()}")
        ax.legend(frameon=False)

        # Panel B/E: Standard response
        ax = fig.add_subplot(gs[ri, 1])
        _plab(ax, "B" if ri == 0 else "E")
        ax.plot(fracs, [r["fr_std_mean"] for r in results_sel],
                color=COL["selective"], marker="o", ms=5, label="Selective")
        ax.plot(fracs, [r["fr_std_mean"] for r in results_rnd],
                color=COL["random"], marker="s", ms=5, label="Random")
        ax.set_xlabel("Fraction ablated")
        ax.set_ylabel("Mean standard FR (5th tone)")
        ax.set_title(f"Standard response decay — {run.upper()}")
        ax.legend(frameon=False)

        # Panel C/F: Deviant - standard difference
        ax = fig.add_subplot(gs[ri, 2])
        _plab(ax, "C" if ri == 0 else "F")
        ax.plot(fracs, [r["fr_diff"] for r in results_sel],
                color=COL["selective"], marker="o", ms=5, label="Selective")
        ax.plot(fracs, [r["fr_diff"] for r in results_rnd],
                color=COL["random"], marker="s", ms=5, label="Random")
        ax.axhline(0, color="grey", ls=":", lw=0.5)
        ax.set_xlabel("Fraction ablated")
        ax.set_ylabel("Deviant - Standard FR")
        ax.set_title(f"Discrimination capacity — {run.upper()}")
        ax.legend(frameon=False)

    fig.suptitle("Fig 6 — Neural Ablation (selective vs random lesions)",
                 fontsize=13, fontweight="bold", y=0.97)
    _savefig(fig, f"{outdir}/fig6_neural_ablation.png")


# ══════════════════════════════════════════════════════════════════
#  FIG 7: INHIBITION ROLE (POST-HOC ABLATION)
# ══════════════════════════════════════════════════════════════════

def _run_inhibition_ablation_test(pkl: dict, d: dict, run: str,
                                   remove_inh: bool = False) -> dict:
    """
    Run test sequences on a frozen SORN with/without inhibition.

    This is the *post-hoc* ablation: the network was trained WITH
    inhibition, then we freeze it, optionally remove I, and test.
    """
    sorn = _rebuild_sorn(pkl, run)
    if remove_inh:
        sorn.W_EI[:] = 0.0
        sorn.W_IE[:] = 0.0

    N_E = d["N_E"]
    patterns = _rebuild_encoder_patterns(d)
    mask_X, mask_Y = d["mask_X"], d["mask_Y"]
    cfg = get_preset("default")

    # Run all test conditions
    conditions = {
        "xxxxx_std": ("xxxxx", True),
        "xxxxx_dev": ("xxxxx", False),
        "xxxxy_std": ("xxxxy", True),
        "xxxxy_dev": ("xxxxy", False),
    }

    results = {}
    for cond_name, (seq_type, _) in conditions.items():
        tones = SEQ_TONES[seq_type]
        all_fr_5th = []
        all_states_5th = []

        for trial in range(30):  # 30 repetitions
            for ti, tone in enumerate(tones):
                u = patterns[tone].copy() if tone in patterns else np.zeros(N_E)
                for step in range(cfg.tone_dur):
                    state = sorn.forward(u, plastic=False)
                    if ti == 4 and step == 0:
                        fr = state[mask_X].mean() if tone == "X" else state[mask_Y].mean()
                        all_fr_5th.append(fr)
                        all_states_5th.append(state.copy())
                if ti < len(tones) - 1:
                    for _ in range(cfg.tone_gap):
                        sorn.forward(np.zeros(N_E), plastic=False)
            # short gap
            for _ in range(200):
                sorn.forward(np.zeros(N_E), plastic=False)

        results[cond_name] = {
            "fr_5th": np.array(all_fr_5th),
            "states_5th": np.array(all_states_5th),
        }

    return results


def plot_inhibition_role(d: dict, pkl: dict, outdir: str):
    """Fig 7: Post-hoc inhibition ablation — freeze, remove I, test."""
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 3, hspace=0.45, wspace=0.40,
                  left=0.08, right=0.96, top=0.90, bottom=0.08)

    for ri, run in enumerate(["run1", "run2"]):
        print(f"    Inhibition ablation — {run}...")
        intact = _run_inhibition_ablation_test(pkl, d, run, remove_inh=False)
        ablated = _run_inhibition_ablation_test(pkl, d, run, remove_inh=True)

        # Panel A/D: Intact vs ablated — 5th-tone FR per condition
        ax = fig.add_subplot(gs[ri, 0])
        _plab(ax, "A" if ri == 0 else "D")
        cond_names = ["xxxxx_std", "xxxxy_dev"] if run == "run1" else ["xxxxy_std", "xxxxx_dev"]
        x_pos = np.arange(len(cond_names))
        width = 0.35
        for ci, cond in enumerate(cond_names):
            m_int = intact[cond]["fr_5th"].mean() if len(intact[cond]["fr_5th"]) > 0 else 0
            m_abl = ablated[cond]["fr_5th"].mean() if len(ablated[cond]["fr_5th"]) > 0 else 0
            s_int = intact[cond]["fr_5th"].std() / max(np.sqrt(len(intact[cond]["fr_5th"])), 1)
            s_abl = ablated[cond]["fr_5th"].std() / max(np.sqrt(len(ablated[cond]["fr_5th"])), 1)
            ax.bar(ci - width/2, m_int, width, yerr=s_int, color=COL["intact"],
                   capsize=3, label="Intact" if ci == 0 else None)
            ax.bar(ci + width/2, m_abl, width, yerr=s_abl, color=COL["ablated"],
                   capsize=3, label="No inh." if ci == 0 else None)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([c.replace("_", " ") for c in cond_names], fontsize=7)
        ax.set_ylabel("Sub-pop FR (5th tone)")
        ax.set_title(f"5th-tone response — {run.upper()}")
        ax.legend(frameon=False)

        # Panel B/E: Discrimination (dev - std) intact vs ablated
        ax = fig.add_subplot(gs[ri, 1])
        _plab(ax, "B" if ri == 0 else "E")
        std_cond = "xxxxx_std" if run == "run1" else "xxxxy_std"
        dev_cond = "xxxxy_dev" if run == "run1" else "xxxxx_dev"
        diff_intact = (intact[dev_cond]["fr_5th"].mean() -
                       intact[std_cond]["fr_5th"].mean())
        diff_ablated = (ablated[dev_cond]["fr_5th"].mean() -
                        ablated[std_cond]["fr_5th"].mean())
        bars = ax.bar(["Intact", "No inh."], [diff_intact, diff_ablated],
                       color=[COL["intact"], COL["ablated"]], width=0.5,
                       edgecolor="white")
        ax.axhline(0, color="grey", ls=":", lw=0.5)
        ax.set_ylabel("Deviant - Standard FR")
        ax.set_title(f"Discrimination — {run.upper()}")

        # Panel C/F: PCA of 5th-tone states (intact vs ablated)
        ax = fig.add_subplot(gs[ri, 2])
        _plab(ax, "C" if ri == 0 else "F")
        all_states = []
        labels = []
        for cond in [std_cond, dev_cond]:
            for label_prefix, data_src in [("intact", intact), ("no_inh", ablated)]:
                states = data_src[cond]["states_5th"]
                if len(states) > 0:
                    all_states.append(states)
                    labels.extend([f"{label_prefix}_{cond}"] * len(states))
        if all_states:
            all_states = np.vstack(all_states)
            pca = PCA(n_components=2, random_state=0)
            proj = pca.fit_transform(all_states)
            for lbl, col, mk in [
                (f"intact_{std_cond}", COL["intact"], "o"),
                (f"intact_{dev_cond}", COL["intact"], "^"),
                (f"no_inh_{std_cond}", COL["ablated"], "o"),
                (f"no_inh_{dev_cond}", COL["ablated"], "^"),
            ]:
                idx = [i for i, l in enumerate(labels) if l == lbl]
                if idx:
                    ax.scatter(proj[idx, 0], proj[idx, 1], c=col, marker=mk,
                               s=15, alpha=0.5, label=lbl.replace("_", " "),
                               edgecolors="none")
            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
            ax.set_title(f"PCA (5th tone) — {run.upper()}")
            ax.legend(frameon=False, fontsize=5, markerscale=1.5)

    fig.suptitle("Fig 7 — Role of Inhibition (post-hoc ablation)",
                 fontsize=13, fontweight="bold", y=0.97)
    _savefig(fig, f"{outdir}/fig7_inhibition_role.png")


# ══════════════════════════════════════════════════════════════════
#  FIG 8: ASSEMBLY STRUCTURE & EFFECTIVE CONNECTIVITY
# ══════════════════════════════════════════════════════════════════

def plot_assembly_structure(d: dict, outdir: str):
    """Fig 8: Assembly detection, input selectivity, and STDP-sculpted structure."""
    N_E = d["N_E"]
    mask_X, mask_Y = d["mask_X"], d["mask_Y"]

    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 3, hspace=0.45, wspace=0.40,
                  left=0.08, right=0.96, top=0.92, bottom=0.08)

    for ri, (run_label, prefix) in enumerate([
        ("Run 1 (std=xxxxx)", "run1"),
        ("Run 2 (std=xxxxy)", "run2"),
    ]):
        W_post = d[f"{prefix}_W_EE"]
        W_pre = d.get("checkpoint_W_EE", np.zeros_like(W_post))

        # Panel A/D: Sorted W_EE by selectivity
        ax = fig.add_subplot(gs[ri, 0])
        _plab(ax, "A" if ri == 0 else "D")
        # Sort neurons: X-selective, other, Y-selective
        sel = np.zeros(N_E)
        sel[mask_X] = 1
        sel[mask_Y] = -1
        order = np.argsort(sel)[::-1]
        W_sorted = W_post[np.ix_(order, order)]
        im = ax.imshow(W_sorted, cmap="viridis", aspect="auto",
                       interpolation="nearest")
        # Mark group boundaries
        n_x = int(mask_X.sum())
        n_y = int(mask_Y.sum())
        for b in [n_x, N_E - n_y]:
            ax.axhline(b - 0.5, color="white", lw=0.5, ls="--")
            ax.axvline(b - 0.5, color="white", lw=0.5, ls="--")
        ax.set_title(f"W_EE (sorted by selectivity)\n{run_label}")
        ax.set_xlabel("Pre"); ax.set_ylabel("Post")
        plt.colorbar(im, ax=ax, shrink=0.7)

        # Panel B/E: Within-group vs between-group weight strength
        ax = fig.add_subplot(gs[ri, 1])
        _plab(ax, "B" if ri == 0 else "E")
        groups_idx = {
            "X": np.where(mask_X)[0],
            "Y": np.where(mask_Y)[0],
            "O": np.where(~mask_X & ~mask_Y)[0],
        }
        pairs = [("X", "X"), ("Y", "Y"), ("X", "Y"), ("Y", "X"),
                 ("X", "O"), ("O", "X"), ("Y", "O"), ("O", "Y")]
        pair_labels = [f"{s}->{t}" for s, t in pairs]
        w_means_pre, w_means_post = [], []
        for s, t in pairs:
            si, ti = groups_idx[s], groups_idx[t]
            if len(si) > 0 and len(ti) > 0:
                block_pre = W_pre[np.ix_(ti, si)]
                block_post = W_post[np.ix_(ti, si)]
                w_means_pre.append(block_pre.mean())
                w_means_post.append(block_post.mean())
            else:
                w_means_pre.append(0)
                w_means_post.append(0)

        x_pos = np.arange(len(pairs))
        ax.bar(x_pos - 0.2, w_means_pre, 0.35, color="#AAAAAA",
               label="Pre-learning", edgecolor="white")
        ax.bar(x_pos + 0.2, w_means_post, 0.35, color=COL["type1"],
               label="Post-learning", edgecolor="white")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(pair_labels, fontsize=6, rotation=45, ha="right")
        ax.set_ylabel("Mean weight")
        ax.set_title(f"Group connectivity\n{run_label}")
        ax.legend(frameon=False, fontsize=7)

        # Panel C/F: Hierarchical clustering of neurons by W_EE row similarity
        ax = fig.add_subplot(gs[ri, 2])
        _plab(ax, "C" if ri == 0 else "F")
        # Cosine distance between neuron output profiles
        norms = np.linalg.norm(W_post, axis=1, keepdims=True)
        W_normed = W_post / np.maximum(norms, 1e-10)
        cos_sim = W_normed @ W_normed.T
        cos_dist = np.clip(1 - cos_sim, 0, 2)
        np.fill_diagonal(cos_dist, 0)

        try:
            condensed = squareform(cos_dist)
            Z = linkage(condensed, method="ward")
            cluster_ids = fcluster(Z, t=5, criterion="maxclust")

            # Color neurons by cluster membership + overlay selectivity
            scatter_x = np.arange(N_E)
            ax.scatter(scatter_x, cluster_ids, c="grey", s=8, alpha=0.3)
            ax.scatter(scatter_x[mask_X], cluster_ids[mask_X],
                       c=COL["run1_std"], s=20, marker="^", label="X-selective")
            ax.scatter(scatter_x[mask_Y], cluster_ids[mask_Y],
                       c=COL["run2_std"], s=20, marker="v", label="Y-selective")
            ax.set_xlabel("Neuron index")
            ax.set_ylabel("Cluster ID")
            ax.set_title(f"Hierarchical clustering (5 clusters)\n{run_label}")
            ax.legend(frameon=False, fontsize=7)
        except Exception as e:
            ax.text(0.5, 0.5, f"Clustering failed:\n{e}",
                    transform=ax.transAxes, ha="center", va="center", fontsize=8)
            ax.set_title(f"Clustering — {run_label}")

    fig.suptitle("Fig 8 — Assembly Structure & Effective Connectivity",
                 fontsize=13, fontweight="bold", y=0.97)
    _savefig(fig, f"{outdir}/fig8_assembly_structure.png")


# ══════════════════════════════════════════════════════════════════
#  FIG 9: EFFECTIVE DIMENSIONALITY & PARTICIPATION RATIO
# ══════════════════════════════════════════════════════════════════

def _participation_ratio(states: NDArray) -> float:
    """
    Participation ratio: PR = (sum lambda_i)^2 / sum(lambda_i^2).
    Measures the effective dimensionality of the neural representation.
    """
    if len(states) < 2:
        return 0.0
    cov = np.cov(states.T)
    eigs = np.linalg.eigvalsh(cov)
    eigs = eigs[eigs > 0]
    if len(eigs) == 0:
        return 0.0
    return float((eigs.sum() ** 2) / (eigs ** 2).sum())


def plot_dimensionality(d: dict, outdir: str):
    """Fig 9: Effective dimensionality of neural responses."""
    N_E = d["N_E"]
    mask_X, mask_Y = d["mask_X"], d["mask_Y"]

    fig = plt.figure(figsize=(14, 7))
    gs = GridSpec(2, 3, hspace=0.45, wspace=0.40,
                  left=0.08, right=0.96, top=0.90, bottom=0.08)

    for ri, (run_label, prefix) in enumerate([
        ("Run 1", "run1"), ("Run 2", "run2"),
    ]):
        states = d[f"{prefix}_onset_states"]
        pos = d[f"{prefix}_meta_tone_pos"].astype(int)
        is_std = d[f"{prefix}_meta_is_standard"]
        is_dev = d[f"{prefix}_meta_is_deviant"]

        # Panel A/D: Participation ratio per condition
        ax = fig.add_subplot(gs[ri, 0])
        _plab(ax, "A" if ri == 0 else "D")
        conds = {"Standard": is_std, "Deviant": is_dev}
        for ci, (cond_name, mask) in enumerate(conds.items()):
            prs = []
            for p in range(5):
                s = states[(pos == p) & mask]
                prs.append(_participation_ratio(s))
            ax.plot(range(1, 6), prs, marker="o", ms=5,
                    color=COL["run1_std"] if ci == 0 else COL["run1_dev"],
                    label=cond_name)
        ax.set_xlabel("Tone position")
        ax.set_ylabel("Participation ratio")
        ax.set_title(f"Effective dimensionality\n{run_label}")
        ax.legend(frameon=False)

        # Panel B/E: Explained variance by PCA components
        ax = fig.add_subplot(gs[ri, 1])
        _plab(ax, "B" if ri == 0 else "E")
        for cond_name, mask, col in [
            ("Standard", is_std, COL["run1_std"]),
            ("Deviant", is_dev, COL["run1_dev"]),
        ]:
            s = states[mask]
            if len(s) > 5:
                pca = PCA(n_components=min(20, *s.shape), random_state=0)
                pca.fit(s)
                ax.plot(range(1, len(pca.explained_variance_ratio_) + 1),
                        np.cumsum(pca.explained_variance_ratio_),
                        color=col, marker=".", ms=4, label=cond_name)
        ax.set_xlabel("Number of PCs")
        ax.set_ylabel("Cumulative variance explained")
        ax.set_title(f"PCA spectrum\n{run_label}")
        ax.legend(frameon=False)
        ax.axhline(0.9, color="grey", ls=":", lw=0.5)

        # Panel C/F: Dimensionality over learning (habituation)
        ax = fig.add_subplot(gs[ri, 2])
        _plab(ax, "C" if ri == 0 else "F")
        hab_prefix = f"{prefix}_hab"
        if f"{hab_prefix}_onset_states" in d:
            hab_states = d[f"{hab_prefix}_onset_states"]
            hab_pos = d[f"{hab_prefix}_meta_tone_pos"].astype(int)
            hab_sidx = d[f"{hab_prefix}_meta_seq_idx"].astype(int)

            # PR at 5th tone per habituation sequence (cumulative window)
            seq_ids = sorted(np.unique(hab_sidx))
            prs_cumul = []
            cumul_states = []
            for si in seq_ids:
                mask = (hab_pos == 4) & (hab_sidx == si)
                s = hab_states[mask]
                if len(s) > 0:
                    cumul_states.extend(s.tolist())
                if len(cumul_states) >= 3:
                    prs_cumul.append(_participation_ratio(np.array(cumul_states)))
                else:
                    prs_cumul.append(0)
            ax.plot(np.array(seq_ids[:len(prs_cumul)]) + 1, prs_cumul,
                    color=COL["type3"], marker="o", ms=4)
            ax.set_xlabel("Habituation sequence")
            ax.set_ylabel("Cumulative PR (5th tone)")
            ax.set_title(f"Dimensionality during habituation\n{run_label}")
        else:
            ax.text(0.5, 0.5, "No hab data", transform=ax.transAxes,
                    ha="center", va="center")

    fig.suptitle("Fig 9 — Effective Dimensionality & Participation Ratio",
                 fontsize=13, fontweight="bold", y=0.97)
    _savefig(fig, f"{outdir}/fig9_dimensionality.png")


# ══════════════════════════════════════════════════════════════════
#  SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════

def print_mechanistic_summary(d: dict):
    """Print summary of mechanistic measures."""
    sep = "=" * 80
    print(f"\n{sep}")
    print("  MECHANISTIC ANALYSIS SUMMARY")
    print(f"{sep}")

    N_E = d["N_E"]
    mask_X, mask_Y = d["mask_X"], d["mask_Y"]

    for prefix in ["run1", "run2"]:
        W = d.get(f"{prefix}_W_EE")
        if W is None:
            continue
        print(f"\n  {prefix.upper()}:")

        # Edge-of-chaos indicator
        eigs = np.linalg.eigvals(W)
        sr = np.max(np.abs(eigs))
        print(f"    Spectral radius of W_EE: {sr:.4f}")

        # Assembly strength
        X_idx = np.where(mask_X)[0]
        Y_idx = np.where(mask_Y)[0]
        if len(X_idx) > 0 and len(Y_idx) > 0:
            wXX = W[np.ix_(X_idx, X_idx)].mean()
            wYY = W[np.ix_(Y_idx, Y_idx)].mean()
            wXY = W[np.ix_(X_idx, Y_idx)].mean()
            wYX = W[np.ix_(Y_idx, X_idx)].mean()
            print(f"    W_EE block means: X->X={wXX:.5f}  Y->Y={wYY:.5f}  "
                  f"X->Y={wXY:.5f}  Y->X={wYX:.5f}")

        # Dimensionality
        states = d.get(f"{prefix}_onset_states")
        if states is not None:
            pr = _participation_ratio(states)
            print(f"    Participation ratio (all onsets): {pr:.2f}")

        # Threshold stats
        T_E = d.get(f"{prefix}_T_E")
        if T_E is not None:
            print(f"    T_E: mean={T_E.mean():.4f}  std={T_E.std():.4f}  "
                  f"min={T_E.min():.4f}  max={T_E.max():.4f}")

    if "dyn_snap_steps" in d:
        n_snaps = len(d["dyn_snap_steps"])
        print(f"\n  Dynamics: {n_snaps} snapshots recorded")
        eigs_final = d["dyn_eig_top5"][-1] if len(d["dyn_eig_top5"]) > 0 else []
        if len(eigs_final) > 0:
            print(f"    Final top eigenvalue: {eigs_final[0]:.4f}")

    print(f"\n{sep}\n")


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

SEQ_TONES = {
    "xxxxx": ["X", "X", "X", "X", "X"],
    "xxxxy": ["X", "X", "X", "X", "Y"],
}


def main():
    ap = argparse.ArgumentParser(
        description="Mechanistic analysis for Local-Global Oddball",
    )
    ap.add_argument("--npz_path",
    default="/Users/eminent/Research/task/local_global/results/local_global/local_global_NE200_nostd_20260327_032625.npz",
                    help="Path to experiment .npz results")
    ap.add_argument("--pkl_path", default=None,
                    help="Path to .state.pkl (auto-detected if omitted)")
    ap.add_argument("--outdir", default=None,
                    help="Output directory for figures")
    ap.add_argument("--skip_ablation", action="store_true",
                    help="Skip slow ablation analyses (Fig 6, 7)")
    a = ap.parse_args()

    npz_path = Path(a.npz_path)
    pkl_path = Path(a.pkl_path) if a.pkl_path else npz_path.with_suffix(".state.pkl")

    if a.outdir:
        outdir = a.outdir
    else:
        outdir = f"plots/local_global/mechanistic"

    print(f"\n  Loading: {npz_path}")
    d = load_data(str(npz_path))

    pkl = None
    if pkl_path.exists():
        print(f"  Loading state: {pkl_path}")
        pkl = load_pkl(str(pkl_path))
    else:
        print(f"  [WARN] No .state.pkl found at {pkl_path}")
        print(f"         Ablation analyses (Fig 6, 7) will be skipped.")

    preset_name = str(d.get("preset", "unknown"))
    enable_std = bool(d.get("enable_std", False))
    print(f"  Preset={preset_name}  N_E={d['N_E']}  "
          f"STD={'ON' if enable_std else 'OFF'}")

    # ── Summary ──────────────────────────────────────────
    print_mechanistic_summary(d)

    # ── Fig 4: Synfire chains ────────────────────────────
    print("\n  Fig 4: Synfire-chain analysis...")
    plot_synfire_chains(d, outdir)

    # ── Fig 5: Learning dynamics ─────────────────────────
    print("\n  Fig 5: Learning dynamics...")
    plot_learning_dynamics(d, outdir)

    # ── Fig 6: Neural ablation ───────────────────────────
    if pkl and not a.skip_ablation:
        print("\n  Fig 6: Neural ablation (this may take a few minutes)...")
        plot_neural_ablation(d, pkl, outdir)
    else:
        print("\n  [SKIP] Fig 6: Neural ablation (no pkl or --skip_ablation)")

    # ── Fig 7: Inhibition role ───────────────────────────
    if pkl and not a.skip_ablation:
        print("\n  Fig 7: Inhibition role (post-hoc ablation)...")
        plot_inhibition_role(d, pkl, outdir)
    else:
        print("\n  [SKIP] Fig 7: Inhibition role (no pkl or --skip_ablation)")

    # ── Fig 8: Assembly structure ────────────────────────
    print("\n  Fig 8: Assembly structure...")
    plot_assembly_structure(d, outdir)

    # ── Fig 9: Dimensionality ────────────────────────────
    print("\n  Fig 9: Effective dimensionality...")
    plot_dimensionality(d, outdir)

    print(f"\n  All mechanistic figures saved to {outdir}/")
    print("  Done.\n")


if __name__ == "__main__":
    main()
