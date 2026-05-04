#!/usr/bin/env python3
"""
task/local_global/analyze_local_global.py
==========================================
Analysis for the Local-Global Oddball SORN experiment.

Three readout measures, each in a separate publication-quality figure:

  Fig 1 — Regression Readout:  distance from habituation template
  Fig 2 — PCA Deviation:       Euclidean distance from running-mean template
  Fig 3 — Sub-Pop Firing Rate: avg FR of top-20 % tone-selective neurons

Each figure has 6 panels (3×2):
  A–C: The three deviant-response types (bar plots with sig. brackets)
       Type 1 (Local)   — xxxxx-std (run1) vs xxxxy-std (run2)
       Type 2 (Global)  — xxxxx-std (run1) vs xxxxx-dev (run2)
       Type 3 (ΔLocal)  — xxxxy-dev (run1) vs xxxxy-std (run2)
  D:   Within-sequence profile (measure at each of 5 tone positions)
  E:   Trial-by-trial evolution (5th tone, deviants) during test phase
  F:   Habituation adaptation (5th tone over 20 habituation sequences)

Usage
-----
  python analyze_local_global.py --npz_path results/local_global/*.npz
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from numpy.typing import NDArray
from scipy import stats as sp_stats
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ══════════════════════════════════════════════════════════════════
#  STYLE — White theme, Nature-quality
# ══════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "lines.linewidth": 1.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# Colours
COL = {
    "cond_A": "#2166AC",   # blue  — first condition in each comparison
    "cond_B": "#B2182B",   # red   — second condition
    "run1_std": "#2166AC", "run1_dev": "#B2182B",
    "run2_std": "#4DAF4A", "run2_dev": "#FF7F00",
    "type1": "#7570B3", "type2": "#D95F02", "type3": "#1B9E77",
}


# ══════════════════════════════════════════════════════════════════
#  DATA LOADER
# ══════════════════════════════════════════════════════════════════

def load_data(path: str) -> dict:
    raw = np.load(path, allow_pickle=True)
    d = {k: raw[k] for k in raw.files}
    # Decode byte-strings
    for k in list(d.keys()):
        if hasattr(d[k], "dtype") and d[k].dtype.kind == "S":
            d[k] = np.array([s.decode() for s in d[k]])
    # Scalar recovery
    for k in ("N_E", "N_U", "channels_per_tone", "warmup_steps", "seed",
              "TONE_DUR", "TONE_GAP", "SEQ_GAP", "SEQ_STEPS",
              "N_TONES", "N_HAB", "N_TEST"):
        if k in d:
            d[k] = int(d[k])
    for k in ("projection_density", "eta_stdp", "eta_ip"):
        if k in d:
            d[k] = float(d[k])
    return d


# ══════════════════════════════════════════════════════════════════
#  READOUT 1: REGRESSION (per-run ridge → surprisal)
# ══════════════════════════════════════════════════════════════════

def _build_hab_templates(d: dict):
    """
    Build per-run, per-position mean onset-state templates from habituation.

    Each run's standard habituation creates a template of the expected
    neural response at each tone position.  Deviants in the test phase
    should deviate from this template.

    Returns
    -------
    templates : dict  {(run, pos): mean_state}
    """
    templates = {}
    for run_hab in ("run1_hab", "run2_hab"):
        run_key = run_hab.split("_hab")[0]  # "run1" or "run2"
        states = d[f"{run_hab}_onset_states"]
        pos    = d[f"{run_hab}_meta_tone_pos"].astype(int)
        for p in range(5):
            mask = pos == p
            if mask.any():
                templates[(run_key, p)] = states[mask].mean(axis=0)
    return templates


def compute_regression_surprisal(d: dict, run: str,
                                  templates: dict) -> NDArray:
    """
    Regression readout: Euclidean distance from the habituation template.

    For each tone onset, measures how far the network's response is from
    the mean habituated response at that position.  Standards should be
    close (low distance); deviants should be far (high distance).

    This is equivalent to a linear regression trained on standards to
    predict the 'expected' state, then measuring residual norm.
    """
    states = d[f"{run}_onset_states"]
    pos    = d[f"{run}_meta_tone_pos"].astype(int)
    n = len(states)
    dist = np.zeros(n)

    for i in range(n):
        p = pos[i]
        key = (run, p)
        if key in templates:
            dist[i] = np.linalg.norm(states[i] - templates[key])
        else:
            dist[i] = 0.0

    print(f"    {run} Regression (template dist): mean={dist.mean():.3f}")
    return dist


def compute_regression_surprisal_hab(d: dict, run_hab: str,
                                      templates: dict) -> NDArray:
    """Template distance for habituation sequences (progressive adaptation)."""
    run_key = run_hab.split("_hab")[0]
    states = d[f"{run_hab}_onset_states"]
    pos    = d[f"{run_hab}_meta_tone_pos"].astype(int)
    n = len(states)
    dist = np.zeros(n)

    # For habituation, use running mean to show progressive adaptation
    running = {}
    for i in range(n):
        p = pos[i]
        key = (run_key, p)
        if key not in running:
            running[key] = states[i].copy()
            dist[i] = 0.0
        else:
            dist[i] = np.linalg.norm(states[i] - running[key])
            running[key] = 0.85 * running[key] + 0.15 * states[i]

    return dist


# ══════════════════════════════════════════════════════════════════
#  READOUT 2: PCA DEVIATION
# ══════════════════════════════════════════════════════════════════

def compute_pca_deviation(d: dict, run: str,
                          n_comp: int = 10, alpha: float = 0.85) -> NDArray:
    """Euclidean distance from running-mean PCA template per tone position."""
    states = d[f"{run}_onset_states"]
    tone_pos = d[f"{run}_meta_tone_pos"].astype(int)

    pca = PCA(n_components=min(n_comp, *states.shape), random_state=0)
    proj = pca.fit_transform(states)
    nc = proj.shape[1]

    rmean = [np.zeros(nc) for _ in range(5)]
    init  = [False] * 5
    surp  = np.zeros(len(states))

    for i in range(len(states)):
        p = tone_pos[i]
        if not init[p]:
            rmean[p] = proj[i].copy()
            init[p] = True
            surp[i] = 0.0
        else:
            surp[i] = np.linalg.norm(proj[i] - rmean[p])
            rmean[p] = alpha * rmean[p] + (1 - alpha) * proj[i]

    ve = pca.explained_variance_ratio_.sum()
    print(f"    {run} PCA deviation: var_exp={ve:.3f}  mean={surp.mean():.3f}")
    return surp


def compute_pca_deviation_hab(d: dict, run_hab: str,
                              n_comp: int = 10, alpha: float = 0.85) -> NDArray:
    """PCA deviation for habituation sequences."""
    states = d[f"{run_hab}_onset_states"]
    tone_pos = d[f"{run_hab}_meta_tone_pos"].astype(int)

    pca = PCA(n_components=min(n_comp, *states.shape), random_state=0)
    proj = pca.fit_transform(states)
    nc = proj.shape[1]

    rmean = [np.zeros(nc) for _ in range(5)]
    init  = [False] * 5
    surp  = np.zeros(len(states))

    for i in range(len(states)):
        p = tone_pos[i]
        if not init[p]:
            rmean[p] = proj[i].copy()
            init[p] = True
        else:
            surp[i] = np.linalg.norm(proj[i] - rmean[p])
            rmean[p] = alpha * rmean[p] + (1 - alpha) * proj[i]

    return surp


# ══════════════════════════════════════════════════════════════════
#  READOUT 3: SUB-POPULATION FIRING RATE
# ══════════════════════════════════════════════════════════════════

def compute_subpop_fr(d: dict, run: str) -> NDArray:
    """
    Average FR of the tone-selective sub-population.
    For tone X onsets → FR of mask_X neurons.
    For tone Y onsets → FR of mask_Y neurons.
    """
    states = d[f"{run}_onset_states"]
    tones  = d[f"{run}_meta_tone"]
    mask_X = d["mask_X"]
    mask_Y = d["mask_Y"]

    fr = np.zeros(len(tones))
    for i, tone in enumerate(tones):
        if tone == "X":
            fr[i] = states[i][mask_X].mean()
        elif tone == "Y":
            fr[i] = states[i][mask_Y].mean()
        else:
            fr[i] = states[i][mask_X | mask_Y].mean()

    print(f"    {run} SubPop FR: mean={fr.mean():.4f}")
    return fr


def compute_subpop_fr_hab(d: dict, run_hab: str) -> NDArray:
    """SubPop FR for habituation sequences."""
    states = d[f"{run_hab}_onset_states"]
    tones  = d[f"{run_hab}_meta_tone"]
    mask_X = d["mask_X"]
    mask_Y = d["mask_Y"]

    fr = np.zeros(len(tones))
    for i, tone in enumerate(tones):
        if tone == "X":
            fr[i] = states[i][mask_X].mean()
        elif tone == "Y":
            fr[i] = states[i][mask_Y].mean()
        else:
            fr[i] = states[i][mask_X | mask_Y].mean()
    return fr


# ══════════════════════════════════════════════════════════════════
#  EXTRACT 5TH-TONE DATA BY CONDITION
# ══════════════════════════════════════════════════════════════════

def extract_5th_tone(d: dict, measure_run1: NDArray, measure_run2: NDArray):
    """
    Extract measure values at tone position 4 (5th tone, 0-indexed)
    grouped by the conditions needed for the 3 deviant-response types.

    Returns
    -------
    types : dict with keys "type1", "type2", "type3"
        Each value is a dict with "cond_A" and "cond_B" arrays.
    profiles : dict for within-sequence profiles
    trial_data : dict for trial-by-trial plots
    """
    # Run 1 test metadata
    r1_pos  = d["run1_meta_tone_pos"].astype(int)
    r1_seq  = d["run1_meta_seq_type"]
    r1_std  = d["run1_meta_is_standard"]
    r1_dev  = d["run1_meta_is_deviant"]
    r1_sidx = d["run1_meta_seq_idx"].astype(int)

    # Run 2 test metadata
    r2_pos  = d["run2_meta_tone_pos"].astype(int)
    r2_seq  = d["run2_meta_seq_type"]
    r2_std  = d["run2_meta_is_standard"]
    r2_dev  = d["run2_meta_is_deviant"]
    r2_sidx = d["run2_meta_seq_idx"].astype(int)

    # -- 5th tone (pos=4) conditions --

    # Type 1 (Local): xxxxx-std run1 vs xxxxy-std run2
    t1_A = measure_run1[(r1_pos == 4) & (r1_seq == "xxxxx") & r1_std]
    t1_B = measure_run2[(r2_pos == 4) & (r2_seq == "xxxxy") & r2_std]

    # Type 2 (Global): xxxxx-std run1 vs xxxxx-dev run2
    t2_A = measure_run1[(r1_pos == 4) & (r1_seq == "xxxxx") & r1_std]
    t2_B = measure_run2[(r2_pos == 4) & (r2_seq == "xxxxx") & r2_dev]

    # Type 3 (ΔLocal): xxxxy-dev run1 vs xxxxy-std run2
    t3_A = measure_run1[(r1_pos == 4) & (r1_seq == "xxxxy") & r1_dev]
    t3_B = measure_run2[(r2_pos == 4) & (r2_seq == "xxxxy") & r2_std]

    types = {
        "type1": {"cond_A": t1_A, "cond_B": t1_B,
                  "label_A": "xxxxx std (R1)", "label_B": "xxxxy std (R2)",
                  "title": "Type 1 — Local"},
        "type2": {"cond_A": t2_A, "cond_B": t2_B,
                  "label_A": "xxxxx std (R1)", "label_B": "xxxxx dev (R2)",
                  "title": "Type 2 — Global"},
        "type3": {"cond_A": t3_A, "cond_B": t3_B,
                  "label_A": "xxxxy dev (R1)", "label_B": "xxxxy std (R2)",
                  "title": "Type 3 — Δ Local"},
    }

    # -- Within-sequence profiles (all 5 positions) --
    profiles = {}
    for pos in range(5):
        profiles[("run1", "std", pos)] = measure_run1[
            (r1_pos == pos) & r1_std]
        profiles[("run1", "dev", pos)] = measure_run1[
            (r1_pos == pos) & r1_dev]
        profiles[("run2", "std", pos)] = measure_run2[
            (r2_pos == pos) & r2_std]
        profiles[("run2", "dev", pos)] = measure_run2[
            (r2_pos == pos) & r2_dev]

    # -- Trial-by-trial (5th tone, deviants) --
    trial_data = {}
    for si in np.unique(r1_sidx):
        mask = (r1_pos == 4) & r1_dev & (r1_sidx == si)
        if mask.any():
            trial_data[("run1", int(si))] = measure_run1[mask].mean()
    for si in np.unique(r2_sidx):
        mask = (r2_pos == 4) & r2_dev & (r2_sidx == si)
        if mask.any():
            trial_data[("run2", int(si))] = measure_run2[mask].mean()

    return types, profiles, trial_data


def extract_hab_5th_tone(d: dict, measure_hab: NDArray, run_hab: str):
    """Extract 5th-tone measure values across habituation sequences."""
    pos  = d[f"{run_hab}_meta_tone_pos"].astype(int)
    sidx = d[f"{run_hab}_meta_seq_idx"].astype(int)
    vals = {}
    for si in np.unique(sidx):
        mask = (pos == 4) & (sidx == si)
        if mask.any():
            vals[int(si)] = measure_hab[mask].mean()
    return vals


# ══════════════════════════════════════════════════════════════════
#  PLOTTING HELPERS
# ══════════════════════════════════════════════════════════════════

def _plab(ax, lab, x=-0.14, y=1.08):
    ax.text(x, y, lab, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left")


def _sig_bracket(ax, x1, x2, y, p, h=0.02):
    s = ("***" if p < 0.001 else "**" if p < 0.01
         else "*" if p < 0.05 else "n.s.")
    yr = ax.get_ylim()[1] - ax.get_ylim()[0]
    dy = h * yr
    ax.plot([x1, x1, x2, x2], [y, y + dy, y + dy, y], lw=0.8, c="k")
    ax.text((x1 + x2) / 2, y + dy, s, ha="center", va="bottom", fontsize=8)


# ══════════════════════════════════════════════════════════════════
#  GENERIC FIGURE (one per readout)
# ══════════════════════════════════════════════════════════════════

def plot_readout_figure(d: dict, types: dict, profiles: dict,
                        trial_data: dict,
                        hab1_curve: dict, hab2_curve: dict,
                        ylabel: str, title: str, fname: str):
    """
    6-panel figure (3×2) for one readout measure.
    Row 1: A–C = the 3 deviant-response types
    Row 2: D = within-sequence profile, E = trial-by-trial, F = habituation
    """
    fig = plt.figure(figsize=(11.0, 7.5))
    gs = GridSpec(2, 3, hspace=0.45, wspace=0.40,
                  left=0.08, right=0.96, top=0.90, bottom=0.08)

    type_cols = {
        "type1": (COL["type1"], "#C4B8D9"),
        "type2": (COL["type2"], "#FDBF6F"),
        "type3": (COL["type3"], "#B2DF8A"),
    }

    panel_labels = ["A", "B", "C", "D", "E", "F"]

    # ── Panels A–C: Deviant-response types ───────────────────
    for ci, (tkey, tdata) in enumerate(types.items()):
        ax = fig.add_subplot(gs[0, ci])
        _plab(ax, panel_labels[ci])

        cA = tdata["cond_A"]
        cB = tdata["cond_B"]
        dark, light = type_cols[tkey]

        means = [cA.mean() if len(cA) > 0 else 0,
                 cB.mean() if len(cB) > 0 else 0]
        sems  = [cA.std() / max(np.sqrt(len(cA)), 1) if len(cA) > 0 else 0,
                 cB.std() / max(np.sqrt(len(cB)), 1) if len(cB) > 0 else 0]

        bars = ax.bar([0, 1], means, yerr=sems, width=0.6,
                       color=[dark, light], edgecolor="white", lw=0.5,
                       capsize=4, error_kw={"lw": 0.8})
        ax.set_xticks([0, 1])
        ax.set_xticklabels([tdata["label_A"], tdata["label_B"]],
                            fontsize=7, rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(tdata["title"], fontsize=10)

        # Significance
        if len(cA) > 1 and len(cB) > 1:
            _, p = sp_stats.mannwhitneyu(cA, cB, alternative="two-sided")
            ym = max(means[0] + sems[0], means[1] + sems[1])
            _sig_bracket(ax, 0, 1, ym * 1.05, p)

    # ── Panel D: Within-sequence profile ─────────────────────
    ax = fig.add_subplot(gs[1, 0])
    _plab(ax, "D")
    positions = np.arange(1, 6)
    for run, cond, col, mk, lab in [
        ("run1", "std", COL["run1_std"], "o", "R1 std (xxxxx)"),
        ("run1", "dev", COL["run1_dev"], "s", "R1 dev (xxxxy)"),
        ("run2", "std", COL["run2_std"], "^", "R2 std (xxxxy)"),
        ("run2", "dev", COL["run2_dev"], "D", "R2 dev (xxxxx)"),
    ]:
        means, sems = [], []
        for p in range(5):
            v = profiles.get((run, cond, p), np.array([]))
            means.append(v.mean() if len(v) > 0 else 0)
            sems.append(v.std() / max(np.sqrt(len(v)), 1) if len(v) > 0 else 0)
        ax.errorbar(positions, means, yerr=sems, color=col, marker=mk,
                     ms=5, capsize=3, lw=1.3, label=lab)
    ax.set_xlabel("Tone position")
    ax.set_ylabel(ylabel)
    ax.set_title("Within-sequence profile")
    ax.set_xticks(positions)
    ax.set_xticklabels(["1(x)", "2(x)", "3(x)", "4(x)", "5(x/y)"])
    ax.legend(frameon=False, fontsize=6, loc="best")

    # ── Panel E: Trial-by-trial (5th tone, deviants) ─────────
    ax = fig.add_subplot(gs[1, 1])
    _plab(ax, "E")
    for run, col, lab in [
        ("run1", COL["run1_dev"], "R1 deviant"),
        ("run2", COL["run2_dev"], "R2 deviant"),
    ]:
        ts = {k[1]: v for k, v in trial_data.items() if k[0] == run}
        if not ts:
            continue
        tx = sorted(ts)
        ty = [ts[t] for t in tx]
        ax.plot(tx, ty, color=col, alpha=0.25, lw=0.6)
        if len(ty) >= 5:
            kernel = np.ones(5) / 5
            ys = np.convolve(ty, kernel, "valid")
            xs = tx[2:2 + len(ys)]
            ax.plot(xs, ys, color=col, lw=1.5, label=lab)
        else:
            ax.plot(tx, ty, color=col, lw=1.5, label=lab)
    ax.set_xlabel("Test sequence index")
    ax.set_ylabel(f"{ylabel} (5th tone)")
    ax.set_title("Deviant response across trials")
    ax.legend(frameon=False, fontsize=7)

    # ── Panel F: Habituation curve ───────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    _plab(ax, "F")
    for hcurve, col, lab in [
        (hab1_curve, COL["run1_std"], "R1 hab (xxxxx)"),
        (hab2_curve, COL["run2_std"], "R2 hab (xxxxy)"),
    ]:
        if not hcurve:
            continue
        sx = sorted(hcurve)
        sy = [hcurve[s] for s in sx]
        ax.plot(np.array(sx) + 1, sy, color=col, marker="o", ms=4,
                lw=1.3, label=lab)
    ax.set_xlabel("Habituation sequence")
    ax.set_ylabel(f"{ylabel} (5th tone)")
    ax.set_title("Habituation adaptation")
    ax.legend(frameon=False, fontsize=7)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.97)
    sp = Path(fname)
    sp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(sp))
    plt.close(fig)
    print(f"  Saved: {sp}")


# ══════════════════════════════════════════════════════════════════
#  SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════

def print_summary(types_dict: dict):
    """Print summary statistics for all readouts × all types."""
    sep = "─" * 90
    print(f"\n{'═' * 90}")
    print("  LOCAL-GLOBAL ODDBALL — RESULTS (5th Tone)")
    print(f"{'═' * 90}")

    hdr = (f"  {'Readout':<18} {'Type':<14} "
           f"{'Cond A':>10} {'Cond B':>10} {'Δ(A-B)':>10} "
           f"{'U-stat':>10} {'p':>10}")
    print(f"\n{sep}")
    print(hdr)
    print(f"  {'-' * 84}")

    for readout_name, types in types_dict.items():
        for tkey, tdata in types.items():
            cA = tdata["cond_A"]
            cB = tdata["cond_B"]
            mA = cA.mean() if len(cA) > 0 else 0
            mB = cB.mean() if len(cB) > 0 else 0
            delta = mA - mB
            if len(cA) > 1 and len(cB) > 1:
                U, p = sp_stats.mannwhitneyu(cA, cB, alternative="two-sided")
            else:
                U, p = 0.0, 1.0
            stars = ("***" if p < .001 else "**" if p < .01
                     else "*" if p < .05 else "")
            print(f"  {readout_name:<18} {tdata['title']:<14} "
                  f"{mA:>10.4f} {mB:>10.4f} {delta:>+10.4f} "
                  f"{U:>10.1f} {p:>10.4f} {stars}")

    print(f"{'═' * 90}\n")


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_path",
                    default="/Users/eminent/Research/task/local_global/results/local_global/local_global_NE200_20260327_022402.npz")
    ap.add_argument("--outdir", default="plots/local_global")
    a = ap.parse_args()

    print(f"\n  Loading: {a.npz_path}")
    d = load_data(a.npz_path)

    N_E = d["N_E"]
    print(f"  N_E={N_E}  N_HAB={d['N_HAB']}  N_TEST={d['N_TEST']}")

    # ── Compute readouts ─────────────────────────────────────
    print("\n  Computing readouts...")

    # 1. Regression (template distance from habituation)
    templates = _build_hab_templates(d)
    surp_r1 = compute_regression_surprisal(d, "run1", templates)
    surp_r2 = compute_regression_surprisal(d, "run2", templates)
    surp_h1 = compute_regression_surprisal_hab(d, "run1_hab", templates)
    surp_h2 = compute_regression_surprisal_hab(d, "run2_hab", templates)

    # 2. PCA deviation
    pca_r1 = compute_pca_deviation(d, "run1")
    pca_r2 = compute_pca_deviation(d, "run2")
    pca_h1 = compute_pca_deviation_hab(d, "run1_hab")
    pca_h2 = compute_pca_deviation_hab(d, "run2_hab")

    # 3. SubPop FR
    fr_r1 = compute_subpop_fr(d, "run1")
    fr_r2 = compute_subpop_fr(d, "run2")
    fr_h1 = compute_subpop_fr_hab(d, "run1_hab")
    fr_h2 = compute_subpop_fr_hab(d, "run2_hab")

    # ── Extract conditions ───────────────────────────────────
    print("\n  Extracting conditions...")

    types_reg, prof_reg, trial_reg = extract_5th_tone(d, surp_r1, surp_r2)
    types_pca, prof_pca, trial_pca = extract_5th_tone(d, pca_r1, pca_r2)
    types_fr,  prof_fr,  trial_fr  = extract_5th_tone(d, fr_r1, fr_r2)

    # Habituation curves
    hab1_reg = extract_hab_5th_tone(d, surp_h1, "run1_hab")
    hab2_reg = extract_hab_5th_tone(d, surp_h2, "run2_hab")
    hab1_pca = extract_hab_5th_tone(d, pca_h1, "run1_hab")
    hab2_pca = extract_hab_5th_tone(d, pca_h2, "run2_hab")
    hab1_fr  = extract_hab_5th_tone(d, fr_h1, "run1_hab")
    hab2_fr  = extract_hab_5th_tone(d, fr_h2, "run2_hab")

    # ── Summary ──────────────────────────────────────────────
    print_summary({
        "Regression": types_reg,
        "PCA Deviation": types_pca,
        "SubPop FR": types_fr,
    })

    # ── Figures ──────────────────────────────────────────────
    print("\n  Generating figures...")
    od = a.outdir

    plot_readout_figure(
        d, types_reg, prof_reg, trial_reg, hab1_reg, hab2_reg,
        ylabel="Template distance",
        title="Fig 1 — Regression Readout  (distance from habituation template)",
        fname=f"{od}/fig1_regression.png",
    )

    plot_readout_figure(
        d, types_pca, prof_pca, trial_pca, hab1_pca, hab2_pca,
        ylabel="PCA distance",
        title="Fig 2 — PCA Attractor Deviation",
        fname=f"{od}/fig2_pca_deviation.png",
    )

    plot_readout_figure(
        d, types_fr, prof_fr, trial_fr, hab1_fr, hab2_fr,
        ylabel="Sub-Pop FR",
        title="Fig 3 — Sub-Population Firing Rate (top 20 % selective)",
        fname=f"{od}/fig3_subpop_fr.png",
    )

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
