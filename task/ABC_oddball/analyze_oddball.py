#!/usr/bin/env python3
"""
task/oddball/analyze_oddball.py
================================
Analysis for the Classic Oddball SORN experiment.

Accepts one or more .npz files (for probability sweep comparison).

Figures generated:
  Fig 1-3:  One per surprisal definition (6-panel each)
  Fig 4:    PCA state-space
  Fig 5:    Summary statistics
  Fig 6:    Deviant probability sweep comparison (if multiple files)

Usage
-----
  python analyze_oddball.py results/oddball/oddball_NE200_20pct_*.npz
  python analyze_oddball.py results/oddball/*.npz    # sweep mode
"""

from __future__ import annotations
import sys, argparse, glob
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
    "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "lines.linewidth": 1.8,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# Tone colours (consistent with reference)
TCOL = {"A": "#92C5DE", "B": "#4393C3", "C": "#2166AC", "D": "#B2182B"}
CCOL = {"standard": "#2166AC", "deviant": "#B2182B"}
DOT  = "#777777"

# Sweep palette (one per probability)
SWEEP_COL = {0.05: "#4DAF4A", 0.10: "#377EB8", 0.20: "#FF7F00", 0.50: "#E41A1C"}


# ══════════════════════════════════════════════════════════════════
#  DATA LOADER
# ══════════════════════════════════════════════════════════════════

def load_data(path: str) -> dict:
    raw = np.load(path, allow_pickle=True)
    d = {k: raw[k] for k in raw.files}
    for k in ("meta_tone", "meta_word_str", "meta_condition", "all_word_str"):
        if k in d:
            v = d[k]
            if v.dtype.kind == "S":
                d[k] = np.array([s.decode() for s in v])
    for k in ("deviant_word", "std_tone", "dev_tone"):
        if k in d:
            d[k] = str(d[k])
    for k in ("N_E", "N_U", "channels_per_tone", "warmup_steps", "n_hab",
              "n_trials", "seed", "dev_pos"):
        if k in d: d[k] = int(d[k])
    for k in ("dev_prob", "dev_prob_actual"):
        if k in d: d[k] = float(d[k])
    return d


# ══════════════════════════════════════════════════════════════════
#  SURPRISAL COMPUTATION  (3 definitions)
# ══════════════════════════════════════════════════════════════════

def compute_readout(d):
    """Def 1: -log₂ P(tone | X(t-1)) via softmax readout with BIAS."""
    X = d["onset_pre_states"];
    y = d["meta_tone_class"]
    T, N = X.shape;
    nc = 5
    # ADD BIAS COLUMN
    X_ext = np.hstack([X, np.ones((T, 1))])
    Y = np.zeros((T, nc))
    for i in range(T): Y[i, int(y[i])] = 1.0

    # Fit with bias
    W_ext = np.linalg.solve(X_ext.T @ X_ext + 1e-3 * np.eye(N + 1), X_ext.T @ Y)
    probs = softmax(X_ext @ W_ext, axis=1)

    s = np.array([-np.log2(np.clip(probs[i, int(y[i])], 1e-12, 1.0))
                  for i in range(T)])
    acc = (probs.argmax(1) == y).mean()
    print(f"    Readout: acc={acc:.3f}  mean={s.mean():.3f}")
    return s


def compute_subpop(d):
    """Def 2: Sub-pop FR. Deviant-position tone → mask_dev_tone neurons."""
    st = d["onset_states"]; tn = d["meta_tone"]
    m_std = d["mask_std_tone"]; m_dev = d["mask_dev_tone"]
    m_ab = m_std | m_dev
    std_t = d["std_tone"]; dev_t = d["dev_tone"]
    s = np.zeros(len(tn))
    for i in range(len(tn)):
        if   tn[i] == dev_t: s[i] = st[i][m_dev].mean()
        elif tn[i] == std_t: s[i] = st[i][m_std].mean()
        else:                 s[i] = st[i][m_ab].mean()
    print(f"    SubPop: mean={s.mean():.4f}")
    return s


def compute_pca_dev(d, nc=10, alpha=0.85):
    """Def 3: PCA attractor deviation from EMA template."""
    st = d["onset_states"]; ti = d["meta_tone_idx"]
    pca = PCA(n_components=min(nc, *st.shape), random_state=0)
    proj = pca.fit_transform(st); npc = proj.shape[1]
    rmean = [np.zeros(npc) for _ in range(3)]
    init = [False]*3; s = np.zeros(len(st))
    for i in range(len(st)):
        p = int(ti[i])
        if not init[p]: rmean[p]=proj[i].copy(); init[p]=True
        else:
            s[i] = np.linalg.norm(proj[i]-rmean[p])
            rmean[p] = alpha*rmean[p] + (1-alpha)*proj[i]
    ve = pca.explained_variance_ratio_.sum()
    print(f"    PCA dev: var={ve:.3f}  mean={s.mean():.3f}")
    return s


# ══════════════════════════════════════════════════════════════════
#  CONDITION BINNING
# ══════════════════════════════════════════════════════════════════

def bin_data(d, surp):
    """
    Bins:
      (condition, tone_idx)         → for bar charts A-B
      ("timecourse", trial_idx, condition, tone_idx) → for panel C
      ("prec_std", n_preceding)     → for panel E
    Returns dict of lists.
    """
    b = defaultdict(list)
    cond = d["meta_condition"]; ti = d["meta_tone_idx"]
    tri = d["meta_trial_idx"]; nps = d["meta_n_preceding_std"]
    dev_pos = d["dev_pos"]

    for i in range(len(surp)):
        c = cond[i]; t = int(ti[i]); tr = int(tri[i])
        b[(c, t)].append(surp[i])
        if t == dev_pos:
            b[("tc", tr, c)].append(surp[i])
        if c == "deviant" and t == dev_pos:
            n = int(nps[i])
            b[("prec", n)].append(surp[i])
    return b


def _mmn_stats(b, dev_pos):
    """Dev-Std difference and p-value at deviant position."""
    dv = np.array(b.get(("deviant", dev_pos), [0]))
    sv = np.array(b.get(("standard", dev_pos), [0]))
    delta = dv.mean() - sv.mean()
    if len(dv) > 1 and len(sv) > 1:
        _, p = sp_stats.ttest_ind(dv, sv)
    else:
        p = 1.0
    return delta, p, dv, sv


# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════

def _plab(ax, lab, x=-0.10, y=1.08):
    ax.text(x, y, lab, transform=ax.transAxes, fontsize=14,
            fontweight="bold", va="top", ha="left")

def _stars(p):
    if p<.001: return "***"
    if p<.01:  return "**"
    if p<.05:  return "*"
    return "n.s."

def _bracket(ax, x1, x2, y, p, h=None):
    if h is None: h = (ax.get_ylim()[1]-ax.get_ylim()[0])*0.03
    ax.plot([x1,x1,x2,x2], [y, y+h, y+h, y], lw=0.8, c="k")
    ax.text((x1+x2)/2, y+h, _stars(p), ha="center", va="bottom", fontsize=9)

def _bar_dots(ax, x, vals, color, width=0.55):
    """Bar + SEM + individual dots."""
    arr = np.array(vals) if len(vals) > 0 else np.array([0.0])
    m = arr.mean(); se = arr.std()/max(np.sqrt(len(arr)),1)
    ax.bar(x, m, width, yerr=se, color=color, edgecolor="white", lw=0.5,
           capsize=4, error_kw={"lw":1.0, "capthick":1.0}, zorder=2, alpha=0.85)
    if len(arr) > 1:
        jit = np.random.RandomState(42).uniform(-0.12, 0.12, len(arr))
        ax.scatter(x+jit, arr, c=DOT, s=10, alpha=0.35, zorder=3,
                   edgecolors="none")
    return m, se


# ══════════════════════════════════════════════════════════════════
#  SURPRISAL FIGURE  (6 panels per definition)
# ══════════════════════════════════════════════════════════════════

def plot_surprisal(d, surp, ylabel, title, fname):
    """
    A: Standard word bars   B: Deviant word bars
    C: Time-course          D: Distribution at dev-position
    E: Preceding-std curve  F: Tone-by-tone Δ(Dev-Std) + significance
    """
    b = bin_data(d, surp)
    dev_pos = d["dev_pos"]
    dev_word = d["deviant_word"]
    std_tones = ["A","B","C"]
    dev_tones = list({"ABC": ["A","B","C"], "ABD": ["A","B","D"],
                      "ADC": ["A","D","C"], "DBC": ["D","B","C"]}[dev_word])

    fig = plt.figure(figsize=(11, 13))
    gs = GridSpec(3, 2, hspace=0.38, wspace=0.30,
                  left=0.09, right=0.96, top=0.94, bottom=0.05)
    fig.suptitle(f"Neural Surprisal — {title}",
                 fontsize=14, fontweight="bold", y=0.98)

    xp = np.arange(3)

    # ── A: Standard word (ABC) ─────────────────────────────
    ax = fig.add_subplot(gs[0,0]); _plab(ax, "A")
    for i, tone in enumerate(std_tones):
        _bar_dots(ax, i, b.get(("standard", i), [0]), TCOL[tone])
    ax.set_xticks(xp); ax.set_xticklabels(std_tones)
    ax.set_ylabel(ylabel); ax.set_title("Standard word (ABC)")

    # ── B: Deviant word ────────────────────────────────────
    ax = fig.add_subplot(gs[0,1]); _plab(ax, "B")
    for i, tone in enumerate(dev_tones):
        _bar_dots(ax, i, b.get(("deviant", i), [0]), TCOL[tone])
    ax.set_xticks(xp); ax.set_xticklabels(dev_tones)
    ax.set_ylabel(ylabel); ax.set_title(f"Deviant word ({dev_word})")

    # ── C: Time-course across all trials ───────────────────
    ax = fig.add_subplot(gs[1,0]); _plab(ax, "C")
    n_trials = d["n_trials"]
    std_x, std_y, dev_x, dev_y = [], [], [], []
    for tr in range(n_trials):
        sv = b.get(("tc", tr, "standard"), None)
        dv = b.get(("tc", tr, "deviant"), None)
        if sv: std_x.append(tr); std_y.append(np.mean(sv))
        if dv: dev_x.append(tr); dev_y.append(np.mean(dv))

    ax.scatter(std_x, std_y, c=CCOL["standard"], s=12, alpha=0.3,
               edgecolors="none", label="Standard", zorder=1)
    ax.scatter(dev_x, dev_y, c=CCOL["deviant"], s=25, alpha=0.6,
               marker="D", edgecolors="white", lw=0.3, label="Deviant", zorder=2)

    # Running averages
    win = max(5, n_trials // 20)
    if len(std_y) >= win:
        k = np.ones(win)/win
        sm = np.convolve(std_y, k, "valid")
        xs = np.array(std_x)[win//2:win//2+len(sm)]
        ax.plot(xs, sm, color=CCOL["standard"], lw=2.0, zorder=3)
    if len(dev_y) >= win:
        k = np.ones(min(5, len(dev_y)))/min(5, len(dev_y))
        sm = np.convolve(dev_y, k, "valid")
        xs = np.array(dev_x)[:len(sm)]
        if len(xs) == len(sm):
            ax.plot(xs, sm, color=CCOL["deviant"], lw=2.0, zorder=3)

    ax.set_xlabel("Trial"); ax.set_ylabel(ylabel)
    tone_name = dev_tones[dev_pos]
    ax.set_title(f"Tone {tone_name} (pos {dev_pos+1}) across trials")
    ax.legend(frameon=False, fontsize=8, markerscale=1.5)

    # ── D: Distribution at deviant position ────────────────
    ax = fig.add_subplot(gs[1,1]); _plab(ax, "D")
    sv = np.array(b.get(("standard", dev_pos), []))
    dv = np.array(b.get(("deviant", dev_pos), []))

    # Box + strip plot
    bp_data = []
    bp_pos = []
    bp_col = []
    if len(sv) > 0:
        bp_data.append(sv); bp_pos.append(0); bp_col.append(CCOL["standard"])
    if len(dv) > 0:
        bp_data.append(dv); bp_pos.append(1); bp_col.append(CCOL["deviant"])

    bplot = ax.boxplot(bp_data, positions=bp_pos, widths=0.45,
                       patch_artist=True, showfliers=False,
                       medianprops=dict(color="white", lw=1.5),
                       whiskerprops=dict(color="grey"),
                       capprops=dict(color="grey"))
    for patch, col in zip(bplot["boxes"], bp_col):
        patch.set_facecolor(col); patch.set_alpha(0.6)

    # Strip (individual dots)
    for data, pos, col in zip(bp_data, bp_pos, bp_col):
        jit = np.random.RandomState(7).uniform(-0.12, 0.12, len(data))
        ax.scatter(pos+jit, data, c=col, s=12, alpha=0.35,
                   edgecolors="none", zorder=3)

    # Stats
    if len(sv) > 1 and len(dv) > 1:
        _, p = sp_stats.ttest_ind(dv, sv)
        ym = max(sv.max(), dv.max()) if len(sv)>0 and len(dv)>0 else 1
        _bracket(ax, 0, 1, ym*1.02, p)

    ax.set_xticks([0,1])
    ax.set_xticklabels([f"Standard\n({std_tones[dev_pos]})",
                         f"Deviant\n({dev_tones[dev_pos]})"])
    ax.set_ylabel(ylabel)
    ax.set_title(f"Distribution at position {dev_pos+1}")

    # ── E: Preceding-standards effect ──────────────────────
    ax = fig.add_subplot(gs[2,0]); _plab(ax, "E")
    prec_keys = sorted([k[1] for k in b if k[0] == "prec"])
    if prec_keys:
        max_prec = min(max(prec_keys), 20)
        xs, ys, es = [], [], []
        for n in range(max_prec+1):
            v = np.array(b.get(("prec", n), []))
            if len(v) > 0:
                xs.append(n); ys.append(v.mean())
                es.append(v.std()/max(np.sqrt(len(v)),1))
        if xs:
            ax.errorbar(xs, ys, yerr=es, color=CCOL["deviant"],
                        marker="o", ms=6, capsize=3, lw=1.8)
            # Fit trend
            if len(xs) >= 3:
                z = np.polyfit(xs, ys, 1)
                xfit = np.linspace(min(xs), max(xs), 100)
                ax.plot(xfit, np.polyval(z, xfit), "--", color=CCOL["deviant"],
                        alpha=0.4, lw=1.0)
                r, rp = sp_stats.pearsonr(xs, ys)
                ax.text(0.95, 0.95, f"r={r:.2f}, p={rp:.3f}",
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=8, bbox=dict(boxstyle="round,pad=0.3",
                                              fc="white", ec="grey", alpha=0.8))
    ax.set_xlabel("# preceding standards")
    ax.set_ylabel(f"{ylabel} (deviant)")
    ax.set_title("Effect of preceding standard count")

    # ── F: Tone-by-tone Dev−Std difference ─────────────────
    ax = fig.add_subplot(gs[2,1]); _plab(ax, "F")
    deltas, sems_d, ps = [], [], []
    for t in range(3):
        sv = np.array(b.get(("standard", t), [0]))
        dv = np.array(b.get(("deviant", t), [0]))
        d_val = dv.mean() - sv.mean()
        # SEM of difference via pooled variance
        se = np.sqrt(sv.var()/max(len(sv),1) + dv.var()/max(len(dv),1))
        deltas.append(d_val); sems_d.append(se)
        if len(dv)>1 and len(sv)>1:
            _, p = sp_stats.ttest_ind(dv, sv); ps.append(p)
        else: ps.append(1.0)

    tone_labels = [dev_tones[i] if dev_tones[i] != std_tones[i]
                   else std_tones[i] for i in range(3)]
    colors_f = [CCOL["deviant"] if i == dev_pos else "#888888" for i in range(3)]
    bars = ax.bar(xp, deltas, 0.55, yerr=sems_d, color=colors_f,
                  edgecolor="white", lw=0.5, capsize=4, alpha=0.85,
                  error_kw={"lw":1.0, "capthick":1.0})
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.set_xticks(xp)
    ax.set_xticklabels([f"Pos {i+1}\n({tone_labels[i]})" for i in range(3)])
    ax.set_ylabel(f"Δ{ylabel} (Dev − Std)")
    ax.set_title("Mismatch by tone position")

    # Stars
    for i, p in enumerate(ps):
        y_top = deltas[i] + sems_d[i] if deltas[i] > 0 else deltas[i] - sems_d[i]
        offset = abs(y_top) * 0.08 + 0.01
        y_txt = y_top + offset if deltas[i] >= 0 else y_top - offset
        ax.text(i, y_txt, _stars(p), ha="center", fontsize=9, fontweight="bold")

    sp = Path(fname); sp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(sp)); plt.close(fig)
    print(f"  Saved: {sp}")


# ══════════════════════════════════════════════════════════════════
#  PCA FIGURE (4 panels)
# ══════════════════════════════════════════════════════════════════

def plot_pca(d, fname):
    fig = plt.figure(figsize=(10, 9))
    gs = GridSpec(2, 2, hspace=0.38, wspace=0.35,
                  left=0.09, right=0.95, top=0.92, bottom=0.07)
    fig.suptitle("PCA State-Space Analysis",
                 fontsize=14, fontweight="bold", y=0.98)

    ost = d["onset_states"]; tones = d["meta_tone"]
    cond = d["meta_condition"]
    nc = min(10, *ost.shape)
    pca = PCA(n_components=nc, random_state=0).fit(ost)
    proj = pca.transform(ost)

    # A: Point clouds by tone
    ax = fig.add_subplot(gs[0,0]); _plab(ax, "A")
    tmk = {"A":"o","B":"s","C":"^","D":"D"}
    for tn in ["A","B","C","D"]:
        idx = np.where(tones==tn)[0]
        if len(idx)>0:
            ax.scatter(proj[idx,0], proj[idx,1], c=TCOL[tn],
                       marker=tmk[tn], s=18, alpha=0.4,
                       label=f"{tn}", edgecolors="none")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("Tone-onset clusters"); ax.legend(frameon=False, fontsize=8)

    # B: Standard vs Deviant at deviant position
    ax = fig.add_subplot(gs[0,1]); _plab(ax, "B")
    dp = d["dev_pos"]
    for c, col, mk, lab in [("standard", CCOL["standard"], "o", "Standard"),
                              ("deviant", CCOL["deviant"], "D", "Deviant")]:
        idx = np.where((cond==c) & (d["meta_tone_idx"]==dp))[0]
        if len(idx)>0:
            ax.scatter(proj[idx,0], proj[idx,1], c=col, marker=mk,
                       s=25, alpha=0.5, label=lab, edgecolors="white", lw=0.3)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title(f"Std vs Dev at position {dp+1}")
    ax.legend(frameon=False)

    # C: Variance explained
    ax = fig.add_subplot(gs[1,0]); _plab(ax, "C")
    ve = pca.explained_variance_ratio_*100; cv = np.cumsum(ve)
    ax.bar(range(1,nc+1), ve, color="#4393C3", edgecolor="white", lw=0.5, alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(range(1,nc+1), cv, "k-o", ms=4, lw=1.2)
    ax2.set_ylabel("Cumulative %"); ax2.spines["top"].set_visible(False)
    ax.set_xlabel("PC"); ax.set_ylabel("Var explained (%)")
    ax.set_title("PCA spectrum"); ax.set_xticks(range(1,nc+1))

    # D: 3D by condition at deviant position
    ax3 = fig.add_subplot(gs[1,1], projection="3d")
    bbox = ax3.get_position()
    fig.text(bbox.x0-0.01, bbox.y1+0.02, "D",
             fontsize=14, fontweight="bold", va="top")
    for c, col, mk in [("standard", CCOL["standard"], "o"),
                         ("deviant", CCOL["deviant"], "D")]:
        idx = np.where((cond==c) & (d["meta_tone_idx"]==dp))[0]
        if len(idx)>0:
            ax3.scatter(proj[idx,0], proj[idx,1], proj[idx,2],
                        c=col, marker=mk, s=20, alpha=0.5, label=c.title())
    ax3.set_xlabel("PC1",fontsize=7); ax3.set_ylabel("PC2",fontsize=7)
    ax3.set_zlabel("PC3",fontsize=7); ax3.tick_params(labelsize=6)
    ax3.legend(frameon=False, fontsize=7)

    sp = Path(fname); sp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(sp)); plt.close(fig)
    print(f"  Saved: {sp}")


# ══════════════════════════════════════════════════════════════════
#  SUMMARY FIGURE (3 panels)
# ══════════════════════════════════════════════════════════════════

def plot_summary(d, surps, fname):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Summary Statistics", fontsize=13, fontweight="bold", y=1.02)
    colours = ["#2166AC", "#B2182B", "#984EA3"]
    names = list(surps.keys())
    dev_pos = d["dev_pos"]

    # A: MMN magnitude
    ax = axes[0]; _plab(ax, "A")
    for si, (name, surp) in enumerate(surps.items()):
        b = bin_data(d, surp)
        delta, p, _, _ = _mmn_stats(b, dev_pos)
        bar = ax.bar(si, delta, 0.6, color=colours[si], edgecolor="white",
                     lw=0.5, alpha=0.85)
        ax.text(si, delta + (0.01 if delta>=0 else -0.01),
                _stars(p), ha="center", va="bottom" if delta>=0 else "top",
                fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8, rotation=15)
    ax.set_ylabel("Δ (Dev − Std)")
    ax.set_title("MMN effect at deviant position")
    ax.axhline(0, color="grey", lw=0.5, ls="--")

    # B: Effect size by tone position
    ax = axes[1]; _plab(ax, "B")
    for si, (name, surp) in enumerate(surps.items()):
        b = bin_data(d, surp)
        ds = []
        for t in range(3):
            dv = np.array(b.get(("deviant",t), [0]))
            sv = np.array(b.get(("standard",t), [0]))
            ps = np.sqrt((dv.var()+sv.var())/2+1e-12)
            ds.append((dv.mean()-sv.mean())/ps)
        ax.plot([1,2,3], ds, "o-", color=colours[si], ms=6, lw=1.5, label=name)
    ax.set_xticks([1,2,3]); ax.set_xticklabels(["Pos 1","Pos 2","Pos 3"])
    ax.set_ylabel("Cohen's d"); ax.set_title("Effect size by position")
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.legend(frameon=False, fontsize=7)

    # C: Correlation between metrics
    ax = axes[2]; _plab(ax, "C")
    vals = list(surps.values())
    corr = np.corrcoef(np.array(vals))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8, rotation=30, ha="right")
    ax.set_yticklabels(names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if abs(corr[i,j])>0.5 else "black")
    ax.set_title("Metric correlation")
    fig.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    sp = Path(fname); sp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(sp)); plt.close(fig)
    print(f"  Saved: {sp}")


# ══════════════════════════════════════════════════════════════════
#  SWEEP COMPARISON FIGURE
# ══════════════════════════════════════════════════════════════════

def plot_sweep(all_d, all_surps, fname):
    """
    Compare across deviant probabilities.
    A: MMN magnitude vs prob     B: Effect size vs prob
    C: Preceding-std curves      D: Time-courses
    """
    probs = sorted(all_d.keys())
    metric_names = list(next(iter(all_surps.values())).keys())
    mc = ["#2166AC", "#B2182B", "#984EA3"]

    fig = plt.figure(figsize=(12, 10))
    gs = GridSpec(2, 2, hspace=0.38, wspace=0.30,
                  left=0.09, right=0.95, top=0.92, bottom=0.07)
    fig.suptitle("Deviant Probability Sweep",
                 fontsize=14, fontweight="bold", y=0.98)

    # A: MMN magnitude vs probability
    ax = fig.add_subplot(gs[0,0]); _plab(ax, "A")
    for mi, mname in enumerate(metric_names):
        xs, ys, es = [], [], []
        for p in probs:
            d = all_d[p]; surp = all_surps[p][mname]
            b = bin_data(d, surp); dp = d["dev_pos"]
            dv = np.array(b.get(("deviant",dp), [0]))
            sv = np.array(b.get(("standard",dp), [0]))
            xs.append(p*100); ys.append(dv.mean()-sv.mean())
            se = np.sqrt(dv.var()/max(len(dv),1)+sv.var()/max(len(sv),1))
            es.append(se)
        ax.errorbar(xs, ys, yerr=es, color=mc[mi], marker="o", ms=7,
                    capsize=4, lw=1.8, label=mname)
    ax.set_xlabel("Deviant probability (%)")
    ax.set_ylabel("Δ (Dev − Std)")
    ax.set_title("MMN magnitude vs deviant probability")
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.legend(frameon=False, fontsize=8)

    # B: Effect size (Cohen's d) at deviant position
    ax = fig.add_subplot(gs[0,1]); _plab(ax, "B")
    for mi, mname in enumerate(metric_names):
        xs, ds = [], []
        for p in probs:
            d = all_d[p]; surp = all_surps[p][mname]
            b = bin_data(d, surp); dp = d["dev_pos"]
            dv = np.array(b.get(("deviant",dp), [0]))
            sv = np.array(b.get(("standard",dp), [0]))
            ps = np.sqrt((dv.var()+sv.var())/2+1e-12)
            xs.append(p*100); ds.append((dv.mean()-sv.mean())/ps)
        ax.plot(xs, ds, "s-", color=mc[mi], ms=7, lw=1.8, label=mname)
    ax.set_xlabel("Deviant probability (%)")
    ax.set_ylabel("Cohen's d")
    ax.set_title("Effect size vs deviant probability")
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.legend(frameon=False, fontsize=8)

    # C: Preceding-standards effect at each probability (PCA metric)
    ax = fig.add_subplot(gs[1,0]); _plab(ax, "C")
    pca_name = metric_names[-1]   # PCA is last
    for p in probs:
        d = all_d[p]; surp = all_surps[p][pca_name]
        b = bin_data(d, surp)
        prec_keys = sorted([k[1] for k in b if k[0]=="prec"])
        if not prec_keys: continue
        xs, ys = [], []
        for n in range(min(max(prec_keys)+1, 15)):
            v = np.array(b.get(("prec",n), []))
            if len(v)>0: xs.append(n); ys.append(v.mean())
        col = SWEEP_COL.get(p, "#333333")
        ax.plot(xs, ys, "o-", color=col, ms=5, lw=1.5, alpha=0.8,
                label=f"{p:.0%}")
    ax.set_xlabel("# preceding standards")
    ax.set_ylabel(f"Deviant {pca_name}")
    ax.set_title(f"Preceding-std effect ({pca_name})")
    ax.legend(frameon=False, fontsize=8, title="Dev prob")

    # D: Time-course comparison (readout at deviant position)
    ax = fig.add_subplot(gs[1,1]); _plab(ax, "D")
    read_name = metric_names[0]
    for p in probs:
        d = all_d[p]; surp = all_surps[p][read_name]
        b = bin_data(d, surp); dp = d["dev_pos"]
        dev_x, dev_y = [], []
        for tr in range(d["n_trials"]):
            v = b.get(("tc", tr, "deviant"), None)
            if v: dev_x.append(tr); dev_y.append(np.mean(v))
        if len(dev_y) >= 3:
            col = SWEEP_COL.get(p, "#333333")
            ax.scatter(dev_x, dev_y, c=col, s=10, alpha=0.2, edgecolors="none")
            if len(dev_y) >= 5:
                k = np.ones(min(5,len(dev_y)))/min(5,len(dev_y))
                sm = np.convolve(dev_y, k, "valid")
                xs = np.array(dev_x)[:len(sm)]
                if len(xs)==len(sm):
                    ax.plot(xs, sm, color=col, lw=2, label=f"{p:.0%}")
    ax.set_xlabel("Trial"); ax.set_ylabel(f"Deviant {read_name}")
    ax.set_title(f"Deviant time-course ({read_name})")
    ax.legend(frameon=False, fontsize=8, title="Dev prob")

    sp = Path(fname); sp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(sp)); plt.close(fig)
    print(f"  Saved: {sp}")


# ══════════════════════════════════════════════════════════════════
#  RESULTS TABLE
# ══════════════════════════════════════════════════════════════════

def print_results(d, surps):
    dp = d["dev_pos"]; dw = d["deviant_word"]
    sep = "─"*85
    print(f"\n{'═'*85}")
    print(f"  ODDBALL RESULTS — Dev={dw} at pos {dp+1}  "
          f"P(dev)={d['dev_prob_actual']:.1%}")
    print(f"{'═'*85}")
    hdr = (f"  {'Metric':<18} {'Std':>9} {'Dev':>9} "
           f"{'Δ':>9} {'Cohen d':>9} {'p':>9}")
    print(f"\n{sep}\n{hdr}\n  {'-'*75}")
    for name, surp in surps.items():
        b = bin_data(d, surp)
        sv = np.array(b.get(("standard",dp), [0]))
        dv = np.array(b.get(("deviant",dp), [0]))
        delta = dv.mean()-sv.mean()
        cd = delta/np.sqrt((dv.var()+sv.var())/2+1e-12)
        _, p = sp_stats.ttest_ind(dv,sv) if len(dv)>1 and len(sv)>1 else (0,1.0)
        print(f"  {name:<18} {sv.mean():>9.4f} {dv.mean():>9.4f} "
              f"{delta:>+9.4f} {cd:>9.3f} {p:>9.4f} {_stars(p)}")
    print(f"{'═'*85}\n")


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_paths", nargs="+",
                    default=["D:/SORN_Vanilla/task/ABC_oddball/results/oddball/oddball_NE400_20pct_20260306_145058.npz"])
    ap.add_argument("--outdir", default="plots/oddball")
    a = ap.parse_args()

    # Expand globs
    paths = []
    for p in a.npz_paths:
        paths.extend(sorted(glob.glob(p)))
    if not paths:
        print("No files found!"); return

    # Load all files
    all_d, all_surps = {}, {}
    for path in paths:
        print(f"\n  Loading: {path}")
        d = load_data(path)
        prob = d["dev_prob"]

        print(f"  Computing surprisal (dev_prob={prob:.0%}) ...")
        surps = {}
        surps["Readout"]       = compute_readout(d)
        surps["SubPop FR"]     = compute_subpop(d)
        surps["PCA Deviation"] = compute_pca_dev(d)

        print_results(d, surps)
        all_d[prob] = d
        all_surps[prob] = surps

    # For the primary plots, use the first file (or 20% if available)
    primary_prob = 0.20 if 0.20 in all_d else sorted(all_d.keys())[0]
    d0 = all_d[primary_prob]; s0 = all_surps[primary_prob]

    print("\n  Generating figures ...")
    od = a.outdir
    plot_surprisal(d0, s0["Readout"], "Surprisal (bits)",
                   "Readout Surprisal", f"{od}/fig1_readout.png")
    plot_surprisal(d0, s0["SubPop FR"], "Sub-Pop FR",
                   "Sub-Population FR (Targeted MMN)", f"{od}/fig2_subpop.png")
    plot_surprisal(d0, s0["PCA Deviation"], "PCA Distance",
                   "PCA Attractor Deviation", f"{od}/fig3_pca_dev.png")
    plot_pca(d0, f"{od}/fig4_pca_space.png")
    plot_summary(d0, s0, f"{od}/fig5_summary.png")

    if len(all_d) > 1:
        plot_sweep(all_d, all_surps, f"{od}/fig6_sweep.png")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
