#!/usr/bin/env python3
"""
task/roving/analyze_roving.py
==============================
Analysis for the Roving Oddball SORN experiment.

Computes four surprisal definitions at tone onsets, then generates
five separate publication-quality figures (white theme):

  Fig 1 — Readout Surprisal:     -log₂ P(tone | X(t-1))
  Fig 2 — Sub-Pop Firing Rate:   mask_C / mask_D targeted MMN
  Fig 3 — Global Firing Rate:    mean of all E neurons
  Fig 4 — PCA Attractor Deviation
  Fig 5 — PCA State-Space Trajectories

Each surprisal figure contains 4 panels:
  A. ABC word: Dev(1st) vs Std(5th) per tone position
  B. ABD word: Dev(1st) vs Std(5th) per tone position
  C. Adaptation curve: 3rd-tone surprisal across reps 1→5
  D. Trial-over-trial: deviant 3rd-tone across all 50 trials

Usage
-----
  python analyze_roving.py results/roving/*.npz
"""

from __future__ import annotations
import sys, argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy import stats as sp_stats
from scipy.special import softmax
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

COL = {
    "ABC_dev": "#2166AC", "ABC_std": "#92C5DE",
    "ABD_dev": "#B2182B", "ABD_std": "#F4A582",
    "C_line":  "#2166AC", "D_line":  "#B2182B",
}


# ══════════════════════════════════════════════════════════════════
#  DATA LOADER
# ══════════════════════════════════════════════════════════════════

def load_data(path: str) -> dict:
    raw = np.load(path, allow_pickle=True)
    d = {k: raw[k] for k in raw.files}
    # Decode byte-strings
    for k in ("meta_tone", "meta_word_type", "all_word_types"):
        if k in d and d[k].dtype.kind == "S":
            d[k] = np.array([s.decode() for s in d[k]])
    # Scalar recovery
    for k in ("N_E", "N_U", "channels_per_tone", "warmup_steps", "n_hab",
              "n_trials", "n_reps", "seed", "TONE_DUR", "TONE_GAP",
              "WORD_GAP", "WORD_STEPS"):
        if k in d: d[k] = int(d[k])
    return d


# ══════════════════════════════════════════════════════════════════
#  SURPRISAL COMPUTATION
# ══════════════════════════════════════════════════════════════════

def compute_readout_surprisal(d: dict) -> NDArray:
    """Def 1: -log₂ P(tone | X(t-1)) via softmax linear readout."""
    X = d["onset_pre_states"]          # (n, N_E) states BEFORE tone
    y = d["meta_tone_class"]           # (n,) class IDs
    n_classes = 5
    N = X.shape[1]
    # One-hot targets
    Y = np.zeros((len(y), n_classes))
    for i in range(len(y)):
        Y[i, int(y[i])] = 1.0
    # Ridge regression + softmax
    alpha = 1e-3
    W = np.linalg.solve(X.T @ X + alpha * np.eye(N), X.T @ Y)
    probs = softmax(X @ W, axis=1)
    surp = np.array([-np.log2(np.clip(probs[i, int(y[i])], 1e-12, 1.0))
                     for i in range(len(y))])
    acc = (probs.argmax(1) == y).mean()
    print(f"    Readout: acc={acc:.4f}  mean={surp.mean():.3f} bits")
    return surp


def compute_subpop_fr(d: dict) -> NDArray:
    """
    Def 2: Stimulus-specific sub-pop firing rate (targeted MMN).
    For tone C → mean FR of mask_C neurons.
    For tone D → mean FR of mask_D neurons.
    For A/B → mean FR of (mask_C | mask_D) neurons.
    """
    states = d["onset_states"]     # (n, N_E) binary
    tones  = d["meta_tone"]
    mask_C = d["mask_C"]
    mask_D = d["mask_D"]
    mask_AB = mask_C | mask_D

    surp = np.zeros(len(tones))
    for i, tone in enumerate(tones):
        if tone == "C":
            surp[i] = states[i][mask_C].mean()
        elif tone == "D":
            surp[i] = states[i][mask_D].mean()
        else:
            surp[i] = states[i][mask_AB].mean()

    print(f"    SubPop FR: mean={surp.mean():.4f}")
    return surp


def compute_global_fr(d: dict) -> NDArray:
    """Def 3: Global mean firing rate of all E neurons."""
    states = d["onset_states"]
    surp = states.mean(axis=1)
    print(f"    Global FR: mean={surp.mean():.4f}")
    return surp


def compute_pca_deviation(d: dict, n_comp: int = 10, alpha: float = 0.85) -> NDArray:
    """Def 4: Euclidean distance from running-mean PCA template."""
    states = d["onset_states"]
    tone_idx = d["meta_tone_idx"]

    pca = PCA(n_components=min(n_comp, *states.shape), random_state=0)
    proj = pca.fit_transform(states)
    nc = proj.shape[1]

    rmean = [np.zeros(nc) for _ in range(3)]
    init  = [False] * 3
    surp  = np.zeros(len(states))

    for i in range(len(states)):
        p = int(tone_idx[i])
        if not init[p]:
            rmean[p] = proj[i].copy()
            init[p] = True
            surp[i] = 0.0
        else:
            surp[i] = np.linalg.norm(proj[i] - rmean[p])
            rmean[p] = alpha * rmean[p] + (1 - alpha) * proj[i]

    ve = pca.explained_variance_ratio_.sum()
    print(f"    PCA deviation: var_exp={ve:.3f}  mean={surp.mean():.3f}")
    return surp


# ══════════════════════════════════════════════════════════════════
#  CONDITION DATA EXTRACTOR
# ══════════════════════════════════════════════════════════════════

def get_condition_data(d: dict, surp: NDArray) -> dict:
    """
    Bin surprisal values by condition.
    Keys: (word_type, "dev"/"std", tone_idx)
          (word_type, "pos", rep_in_block)       — adaptation curve
          (word_type, "dev_trial", trial_idx)    — trial-over-trial
    """
    n_reps   = d["n_reps"]
    data = defaultdict(list)

    word_types = d["meta_word_type"]
    tone_idxs  = d["meta_tone_idx"]
    reps       = d["meta_rep_in_block"]
    is_dev     = d["meta_is_deviant"]
    is_std     = d["meta_is_standard"]
    trials     = d["meta_trial_idx"]

    for i in range(len(surp)):
        wt = word_types[i]
        ti = int(tone_idxs[i])
        rib = int(reps[i])

        if is_dev[i]:
            data[(wt, "dev", ti)].append(surp[i])
        if is_std[i]:
            data[(wt, "std", ti)].append(surp[i])
        # 3rd tone adaptation across reps
        if ti == 2:
            data[(wt, "pos", rib)].append(surp[i])
        # 3rd tone deviant across trials
        if ti == 2 and rib == 0:
            data[(wt, "dev_trial", int(trials[i]))].append(surp[i])

    return data


# ══════════════════════════════════════════════════════════════════
#  PLOTTING HELPERS
# ══════════════════════════════════════════════════════════════════

def _plab(ax, lab, x=-0.12, y=1.08):
    ax.text(x, y, lab, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left")


def _sig_bracket(ax, x1, x2, y, p, h=0.02):
    s = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    yr = ax.get_ylim()[1] - ax.get_ylim()[0]
    dy = h * yr
    ax.plot([x1, x1, x2, x2], [y, y+dy, y+dy, y], lw=0.8, c="k")
    ax.text((x1+x2)/2, y+dy, s, ha="center", va="bottom", fontsize=8)


# ══════════════════════════════════════════════════════════════════
#  GENERIC SURPRISAL FIGURE  (4 panels: A/B/C/D)
# ══════════════════════════════════════════════════════════════════

def plot_surprisal_figure(d: dict, surp: NDArray, stype: str,
                          title: str, fname: str):
    """
    One figure with 4 panels for a given surprisal definition.
    A: ABC Dev vs Std per tone
    B: ABD Dev vs Std per tone
    C: Adaptation (3rd tone across 5 reps)
    D: Deviant 3rd tone across trials
    """
    data = get_condition_data(d, surp)

    fig = plt.figure(figsize=(8.5, 7.0))
    gs = GridSpec(2, 2, hspace=0.40, wspace=0.35,
                  left=0.10, right=0.95, top=0.90, bottom=0.08)
    xp = np.arange(3)
    w = 0.35

    # ── A: ABC Dev vs Std ──────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    _plab(ax, "A")
    tone_labels = ["A", "B", "C"]
    for ci, (cond, col, lab) in enumerate([
        ("dev", COL["ABC_dev"], "Deviant (1st)"),
        ("std", COL["ABC_std"], "Standard (5th)"),
    ]):
        means, sems = [], []
        for ti in range(3):
            v = np.array(data.get(("ABC", cond, ti), [0]))
            means.append(v.mean())
            sems.append(v.std() / max(np.sqrt(len(v)), 1))
        off = -w/2 if ci == 0 else w/2
        ax.bar(xp + off, means, w, yerr=sems, color=col,
               edgecolor="white", lw=0.5, capsize=3, label=lab,
               error_kw={"lw": 0.8})
    # Sig bracket on 3rd tone
    dv = np.array(data.get(("ABC", "dev", 2), []))
    sv = np.array(data.get(("ABC", "std", 2), []))
    if len(dv) > 1 and len(sv) > 1:
        _, p = sp_stats.ttest_ind(dv, sv)
        ym = max(dv.mean() + dv.std()/np.sqrt(len(dv)),
                 sv.mean() + sv.std()/np.sqrt(len(sv)))
        _sig_bracket(ax, 2-w/2, 2+w/2, ym*1.02, p)
    ax.set_xticks(xp); ax.set_xticklabels(tone_labels)
    ax.set_xlabel("Tone"); ax.set_ylabel(stype)
    ax.set_title("ABC: Deviant vs Standard")
    ax.legend(frameon=False, fontsize=7)

    # ── B: ABD Dev vs Std ──────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    _plab(ax, "B")
    tone_labels_d = ["A", "B", "D"]
    for ci, (cond, col, lab) in enumerate([
        ("dev", COL["ABD_dev"], "Deviant (1st)"),
        ("std", COL["ABD_std"], "Standard (5th)"),
    ]):
        means, sems = [], []
        for ti in range(3):
            v = np.array(data.get(("ABD", cond, ti), [0]))
            means.append(v.mean())
            sems.append(v.std() / max(np.sqrt(len(v)), 1))
        off = -w/2 if ci == 0 else w/2
        ax.bar(xp + off, means, w, yerr=sems, color=col,
               edgecolor="white", lw=0.5, capsize=3, label=lab,
               error_kw={"lw": 0.8})
    dv = np.array(data.get(("ABD", "dev", 2), []))
    sv = np.array(data.get(("ABD", "std", 2), []))
    if len(dv) > 1 and len(sv) > 1:
        _, p = sp_stats.ttest_ind(dv, sv)
        ym = max(dv.mean() + dv.std()/np.sqrt(len(dv)),
                 sv.mean() + sv.std()/np.sqrt(len(sv)))
        _sig_bracket(ax, 2-w/2, 2+w/2, ym*1.02, p)
    ax.set_xticks(xp); ax.set_xticklabels(tone_labels_d)
    ax.set_xlabel("Tone"); ax.set_ylabel(stype)
    ax.set_title("ABD: Deviant vs Standard")
    ax.legend(frameon=False, fontsize=7)

    # ── C: Adaptation (3rd tone across 5 reps) ────────────
    ax = fig.add_subplot(gs[1, 0])
    _plab(ax, "C")
    positions = np.arange(1, 6)
    for wt, col, mk, tl in [
        ("ABC", COL["C_line"], "o", "Tone C (ABC)"),
        ("ABD", COL["D_line"], "s", "Tone D (ABD)"),
    ]:
        means, sems = [], []
        for p in range(5):
            v = np.array(data.get((wt, "pos", p), [0]))
            means.append(v.mean())
            sems.append(v.std() / max(np.sqrt(len(v)), 1))
        ax.errorbar(positions, means, yerr=sems, color=col,
                    marker=mk, ms=6, capsize=3, label=tl, lw=1.5)
    ax.set_xlabel("Repetition in block")
    ax.set_ylabel(f"{stype} (3rd tone)")
    ax.set_title("Adaptation within block")
    ax.set_xticks(positions)
    ax.legend(frameon=False)

    # ── D: Deviant 3rd tone across trials ──────────────────
    ax = fig.add_subplot(gs[1, 1])
    _plab(ax, "D")
    for wt, col, mk, tl in [
        ("ABC", COL["C_line"], "o", "Tone C deviant"),
        ("ABD", COL["D_line"], "s", "Tone D deviant"),
    ]:
        ts = {}
        for k, v in data.items():
            if k[0] == wt and k[1] == "dev_trial":
                ts[k[2]] = np.mean(v)
        if ts:
            tx = sorted(ts)
            ty = [ts[t] for t in tx]
            ax.plot(tx, ty, color=col, alpha=0.25, lw=0.8)
            # Smoothed
            if len(ty) >= 5:
                kernel = np.ones(5) / 5
                ys = np.convolve(ty, kernel, "valid")
                xs = tx[2:2+len(ys)]
                ax.plot(xs, ys, color=col, marker=mk, ms=3, lw=1.5, label=tl)
            else:
                ax.plot(tx, ty, color=col, marker=mk, ms=3, lw=1.5, label=tl)
    ax.set_xlabel("Trial"); ax.set_ylabel(f"{stype} (3rd tone, deviant)")
    ax.set_title("Deviant surprisal across trials")
    ax.legend(frameon=False)

    fig.suptitle(f"Neural Surprisal — {title}",
                 fontsize=12, fontweight="bold", y=0.97)
    sp = Path(fname); sp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(sp))
    plt.close(fig)
    print(f"  Saved: {sp}")


# ══════════════════════════════════════════════════════════════════
#  FIGURE 5: PCA TRAJECTORIES
# ══════════════════════════════════════════════════════════════════

def plot_pca_trajectories(d: dict, fname: str):
    """
    4 panels:
      A: 2D mean trajectories (last 10 trials)
      B: 3D trajectories
      C: Variance explained
      D: Tone-onset clusters in PCA space
    """
    all_st = d["all_states"]
    all_wt = d["all_word_types"]
    all_wc = d["all_word_counters"]
    all_ti = d["all_trial_idx"]
    all_rib = d["all_rep_in_block"]
    n_trials = d["n_trials"]
    WORD_STEPS = d["WORD_STEPS"]

    # Segment into word-level trajectories
    segs = {"ABC": [], "ABD": []}
    prev_wc = -1
    buf = []
    buf_wt = None

    for i in range(len(all_st)):
        wt = all_wt[i]
        wc = int(all_wc[i])
        if wt == "gap":
            if buf and buf_wt in segs:
                segs[buf_wt].append({
                    "s": np.array(buf),
                    "trial": int(all_ti[max(0, i-1)]),
                    "rep": int(all_rib[max(0, i-1)]),
                })
            buf = []; buf_wt = None; prev_wc = -1
            continue
        if wc != prev_wc:
            if buf and buf_wt in segs:
                segs[buf_wt].append({
                    "s": np.array(buf),
                    "trial": int(all_ti[max(0, i-1)]),
                    "rep": int(all_rib[max(0, i-1)]),
                })
            buf = [all_st[i]]; buf_wt = wt; prev_wc = wc
        else:
            buf.append(all_st[i])

    if buf and buf_wt in segs:
        segs[buf_wt].append({
            "s": np.array(buf),
            "trial": int(all_ti[-1]),
            "rep": int(all_rib[-1]),
        })

    # Fit PCA on all segments
    all_pts = np.vstack([s["s"] for wt in segs for s in segs[wt]
                         if len(s["s"]) > 0])
    n_comp = min(10, *all_pts.shape)
    pca = PCA(n_components=n_comp, random_state=0).fit(all_pts)

    fig = plt.figure(figsize=(9.0, 7.5))
    gs = GridSpec(2, 2, hspace=0.40, wspace=0.35,
                  left=0.09, right=0.95, top=0.90, bottom=0.08)

    tone_labels_map = {"ABC": ["A","B","C"], "ABD": ["A","B","D"]}
    tone_onsets_in_word = [0, 100, 200]

    # ── A: 2D Mean Trajectories ────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    _plab(ax, "A")
    for wt, col, ls, lab in [
        ("ABC", COL["C_line"], "-",  "ABC"),
        ("ABD", COL["D_line"], "--", "ABD"),
    ]:
        recent = [s for s in segs[wt] if s["trial"] >= n_trials - 10]
        if not recent: continue
        ml = min(s["s"].shape[0] for s in recent)
        if ml == 0: continue
        aln = np.array([s["s"][:ml] for s in recent])
        mp = pca.transform(aln.mean(0))
        for s in recent:
            pi = pca.transform(s["s"][:ml])
            ax.plot(pi[:,0], pi[:,1], color=col, alpha=0.06, lw=0.4)
        ax.plot(mp[:,0], mp[:,1], color=col, ls=ls, lw=2.0, label=lab)
        for k, to in enumerate(tone_onsets_in_word):
            if to < ml:
                ax.scatter(mp[to,0], mp[to,1], color=col, s=50,
                           zorder=5, edgecolors="white", lw=0.8)
                ax.annotate(tone_labels_map[wt][k], (mp[to,0], mp[to,1]),
                            fontsize=8, fontweight="bold",
                            xytext=(5,5), textcoords="offset points", color=col)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Mean trajectory (last 10 trials)")
    ax.legend(frameon=False)

    # ── B: 3D ──────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 1], projection="3d")
    bbox = ax3.get_position()
    fig.text(bbox.x0-0.01, bbox.y1+0.02, "B",
             fontsize=13, fontweight="bold", va="top")
    for wt, col, ls in [("ABC", COL["C_line"], "-"),
                         ("ABD", COL["D_line"], "--")]:
        recent = [s for s in segs[wt] if s["trial"] >= n_trials - 10]
        if not recent: continue
        ml = min(s["s"].shape[0] for s in recent)
        if ml == 0: continue
        mp = pca.transform(np.array([s["s"][:ml] for s in recent]).mean(0))
        ax3.plot(mp[:,0], mp[:,1], mp[:,2], color=col, ls=ls, lw=1.5, label=wt)
    ax3.set_xlabel("PC1", fontsize=7, labelpad=2)
    ax3.set_ylabel("PC2", fontsize=7, labelpad=2)
    ax3.set_zlabel("PC3", fontsize=7, labelpad=2)
    ax3.tick_params(labelsize=6)
    ax3.legend(frameon=False, fontsize=7)

    # ── C: Variance Explained ──────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    _plab(ax, "C")
    ve = pca.explained_variance_ratio_ * 100
    cv = np.cumsum(ve)
    ax.bar(range(1, n_comp+1), ve, color="#4393C3", edgecolor="white",
           lw=0.5, alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(range(1, n_comp+1), cv, "k-o", ms=4, lw=1.2)
    ax2.set_ylabel("Cumulative %", fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_title("PCA spectrum")
    ax.set_xticks(range(1, n_comp+1))

    # ── D: Onset Clusters ──────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    _plab(ax, "D")
    onset_st = d["onset_states"]
    meta_tone = d["meta_tone"]
    meta_ti = d["meta_trial_idx"]
    pca_on = PCA(n_components=min(10, *onset_st.shape), random_state=0)
    oproj = pca_on.fit_transform(onset_st)
    tc = {"A": "#00B4D8", "B": "#90BE6D", "C": COL["C_line"], "D": COL["D_line"]}
    tm = {"A": "o", "B": "s", "C": "^", "D": "D"}
    for tn in ["A", "B", "C", "D"]:
        idx = np.where((meta_tone == tn) & (meta_ti >= n_trials - 20))[0]
        if len(idx) > 0:
            ax.scatter(oproj[idx,0], oproj[idx,1], c=tc[tn],
                       marker=tm[tn], s=15, alpha=0.5,
                       label=f"Tone {tn}", edgecolors="none")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Tone-onset clusters (last 20 trials)")
    ax.legend(frameon=False, markerscale=2, fontsize=7)

    fig.suptitle("PCA State-Space Analysis",
                 fontsize=12, fontweight="bold", y=0.97)
    sp = Path(fname); sp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(sp))
    plt.close(fig)
    print(f"  Saved: {sp}")


# ══════════════════════════════════════════════════════════════════
#  SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════

def print_summary(d, surps):
    sep = "─" * 80
    print(f"\n{'═'*80}")
    print("  ROVING ODDBALL — RESULTS (3rd Tone: C vs D)")
    print(f"{'═'*80}")
    print(f"  N_E={d['N_E']}  trials={d['n_trials']}  reps={d['n_reps']}  "
          f"plasticity FROZEN in main phase")

    hdr = (f"  {'Metric':<22} {'ABC-Dev':>9} {'ABC-Std':>9} "
           f"{'ABD-Dev':>9} {'ABD-Std':>9} {'Δ(D-S)':>8} {'p':>8}")
    print(f"\n{sep}")
    print(hdr)
    print(f"  {'-'*72}")

    for name, surp in surps.items():
        data = get_condition_data(d, surp)
        v = {}
        for wt in ["ABC", "ABD"]:
            for c in ["dev", "std"]:
                v[(wt, c)] = np.array(data.get((wt, c, 2), [0]))

        delta = ((v[("ABC","dev")].mean() + v[("ABD","dev")].mean()) / 2 -
                 (v[("ABC","std")].mean() + v[("ABD","std")].mean()) / 2)
        all_dev = np.concatenate([v[("ABC","dev")], v[("ABD","dev")]])
        all_std = np.concatenate([v[("ABC","std")], v[("ABD","std")]])
        if len(all_dev) > 1 and len(all_std) > 1:
            _, p = sp_stats.ttest_ind(all_dev, all_std)
        else:
            p = 1.0

        stars = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
        print(f"  {name:<22} "
              f"{v[('ABC','dev')].mean():>9.4f} {v[('ABC','std')].mean():>9.4f} "
              f"{v[('ABD','dev')].mean():>9.4f} {v[('ABD','std')].mean():>9.4f} "
              f"{delta:>+8.4f} {p:>8.4f} {stars}")

    print(f"{'═'*80}\n")


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_path", default="/Users/eminent/Research/task/roving/results/roving/roving_NE200_nostd_20260327_211714.npz")
    ap.add_argument("--outdir", default="plots/roving")
    a = ap.parse_args()

    print(f"\n  Loading: {a.npz_path}")
    d = load_data(a.npz_path)

    print("\n  Computing surprisal definitions...")
    surps = {}
    surps["Readout"]        = compute_readout_surprisal(d)
    surps["SubPop FR"]      = compute_subpop_fr(d)
    surps["Global FR"]      = compute_global_fr(d)
    surps["PCA Deviation"]  = compute_pca_deviation(d)

    print_summary(d, surps)

    print("\n  Generating figures...")
    od = a.outdir
    plot_surprisal_figure(d, surps["Readout"], "Surprisal (bits)",
                          "Readout Surprisal (Def. 1: −log₂ P(tone|X(t-1)))",
                          f"{od}/fig1_readout.png")
    plot_surprisal_figure(d, surps["SubPop FR"], "Sub-Pop FR",
                          "Sub-Population Firing Rate (Def. 2: Targeted MMN)",
                          f"{od}/fig2_subpop_fr.png")
    plot_surprisal_figure(d, surps["Global FR"], "Global FR",
                          "Global Firing Rate (Def. 3: All E Neurons)",
                          f"{od}/fig3_global_fr.png")
    plot_surprisal_figure(d, surps["PCA Deviation"], "PCA Distance",
                          "PCA Attractor Deviation (Def. 4)",
                          f"{od}/fig4_pca_deviation.png")
    plot_pca_trajectories(d, f"{od}/fig5_pca_trajectories.png")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
