#!/usr/bin/env python3
"""
SORN Roving Oddball — Neural Surprisal Analysis
=================================================
Paradigm: Two 3-tone words (ABC vs ABD) in a roving oddball design.
  - Tone duration:  50 timesteps (50 ms)
  - Inter-tone gap: 50 timesteps
  - Inter-word gap: 500 timesteps

  Phase 1 (Habituation): 10 presentations of ABC
  Phase 2 (Main):        50 trials x 5 repetitions, alternating ABC/ABD

Three surprisal definitions:
  1. Readout:    -log2 P(tone | preceding state)  via softmax readout
  2. Population:  L2 distance from position-wise running-mean template
  3. PCA:         L2 distance in 10-PC subspace from running-mean template

Based on: Lazar, Pipa & Triesch (2009), Frontiers in Computational Neuroscience.
"""
import os

import numpy as np
from sklearn.decomposition import PCA
from scipy.special import softmax
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

# Publication defaults
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "lines.linewidth": 1.5,
})
COL = {
    "ABC_dev": "#2166AC", "ABC_std": "#92C5DE",
    "ABD_dev": "#B2182B", "ABD_std": "#F4A582",
    "C_line": "#2166AC",  "D_line": "#B2182B",
}

# ================================================================
#  SORN Core  (Lazar et al., 2009)
# ================================================================
# ================================================================
#  SORN Core  (Lazar et al., 2009) + Multi-timescale STD
# ================================================================
class SORN:
    def __init__(self, N_E=1000, N_I=None, N_U=None, lambda_W=10,
                 T_E_max=0.5, T_I_max=1.0, eta_stdp=0.001, eta_ip=0.001,
                 H_IP=None, enable_std=False, std_tau=[50, 500, 5000],
                 std_weights=[0.5, 0.3, 0.2], std_U=0.1, dt=1.0, seed=42):
        self.rng = np.random.RandomState(seed)
        self.N_E = N_E
        self.N_U = N_U or max(1, int(0.05 * N_E))
        self.N_I = N_I or int(0.2 * N_E)
        self.eta_stdp = eta_stdp
        self.eta_ip = eta_ip
        self.H_IP = H_IP if H_IP is not None else 2.0 * self.N_U / N_E

        # --- NEW: Short-Term Depression (STD) Parameters ---
        self.enable_std = enable_std
        if self.enable_std:
            self.std_U = std_U
            self.std_weights = np.array(std_weights).reshape(3, 1)
            # Precompute decay factors: exp(-dt / tau)
            self.std_decay = np.exp(-dt / np.array(std_tau)).reshape(3, 1)
            # D tracks the depression state for 3 timescales across all N_E neurons
            self.D = np.zeros((3, N_E))

            # W^EE sparse
        p_ee = lambda_W / N_E
        mask = (self.rng.rand(N_E, N_E) < p_ee).astype(np.float64)
        np.fill_diagonal(mask, 0.0)
        W = self.rng.rand(N_E, N_E) * mask
        self.W_EE = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
        self.mask_EE = (self.W_EE > 0).astype(np.float64)
        # W^EI, W^IE
        W = self.rng.rand(N_E, self.N_I)
        self.W_EI = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
        W = self.rng.rand(self.N_I, N_E)
        self.W_IE = W / np.maximum(W.sum(1, keepdims=True), 1e-12)

        # Thresholds & state
        self.T_E = self.rng.rand(N_E) * T_E_max
        self.T_I = self.rng.rand(self.N_I) * T_I_max
        self.x = np.zeros(N_E)
        self.y = np.zeros(self.N_I)
        self.x_prev = np.zeros(N_E)
        self.t = 0

    def _get_effective_x(self):
        """Calculates the available synaptic resources (Presynaptic Modulation)"""
        if not self.enable_std:
            return self.x
        # Weighted sum of depression across the 3 timescales
        D_total = np.sum(self.D * self.std_weights, axis=0)
        # Availability is 1.0 minus total depression (bounded at 0)
        x_avail = np.maximum(0.0, 1.0 - D_total)
        # Effective spikes sent through the network
        return self.x * x_avail

    def step(self, u):
        self.x_prev[:] = self.x

        # 1. Modulate Excitatory Spikes with STD
        x_eff = self._get_effective_x()

        # 2. Network Dynamics
        self.x = ((self.W_EE @ x_eff - self.W_EI @ self.y + u - self.T_E) > 0).astype(np.float64)
        self.y = ((self.W_IE @ self.x_prev - self.T_I) > 0).astype(np.float64)

        # 3. Update STD tracking matrix based on spikes that just fired
        if self.enable_std:
            self.D = self.D * self.std_decay + self.std_U * self.x_prev

        self.t += 1

    def pseudo_state(self):
        # Pseudo state must also "see" the STD-modulated network to be accurate for Readout
        x_eff = self._get_effective_x()
        return ((self.W_EE @ x_eff - self.W_EI @ self.y - self.T_E) > 0).astype(np.float64)

    def apply_plasticity(self):
        dW = self.eta_stdp * (np.outer(self.x, self.x_prev) - np.outer(self.x_prev, self.x))
        self.W_EE = np.maximum(self.W_EE + dW * self.mask_EE, 0.0)
        self.W_EE /= np.maximum(self.W_EE.sum(1, keepdims=True), 1e-12)
        self.T_E += self.eta_ip * (self.x - self.H_IP)

    def forward(self, u, plastic=True):
        self.step(u)
        if plastic:
            self.apply_plasticity()
        return self.pseudo_state()


# ================================================================
#  Softmax Readout
# ================================================================
class SoftmaxReadout:
    def __init__(self, n_classes, alpha=1e-3):
        self.nc = n_classes
        self.alpha = alpha
        self.W = None
        self.b = None

    def fit(self, X, y):
        T, N = X.shape
        # Add a column of 1s to act as the Bias term
        X_ext = np.hstack([X, np.ones((T, 1))])
        Y = np.zeros((T, self.nc))
        for i in range(T):
            Y[i, int(y[i])] = 1.0

        # Fit with bias
        W_ext = np.linalg.solve(X_ext.T @ X_ext + self.alpha * np.eye(N + 1), X_ext.T @ Y)
        self.W = W_ext[:-1, :]
        self.b = W_ext[-1, :]
        return self

    def predict_proba(self, X):
        return softmax(X @ self.W + self.b, axis=1)

    def surprisal(self, X, y):
        probs = self.predict_proba(X)
        return np.array([-np.log2(np.clip(probs[i, int(y[i])], 1e-12, 1.0))
                         for i in range(len(y))])

# ================================================================
#  Roving Oddball Task
# ================================================================
class RovingOddballTask:
    TONE_DUR = 50
    GAP_TONE = 50
    GAP_WORD = 500
    TONE_IDS = {"A": 0, "B": 1, "C": 2, "D": 3, "silence": 4}
    N_CLASSES = 4  # BUG FIX: Was 5, but we only predict the 4 tones (A,B,C,D) at onset

    def __init__(self, N_E=200, N_U=10):
        self.N_E = N_E
        self.N_U = N_U
        self.words = {"ABC": ["A", "B", "C"], "ABD": ["A", "B", "D"]}

    def encode(self, tone):
        u = np.zeros(self.N_E)
        if tone != "silence":
            idx = self.TONE_IDS[tone]
            s = idx * self.N_U
            e = min(s + self.N_U, self.N_E)
            u[s:e] = 1.0
        return u

    def gen_word(self, word_type):
        tones = self.words[word_type]
        inputs = []
        events = []
        t = 0
        for ti, tone in enumerate(tones):
            events.append({"t_local": t, "tone": tone, "tone_idx": ti,
                           "tone_class": self.TONE_IDS[tone], "word_type": word_type})
            for _ in range(self.TONE_DUR):
                inputs.append(self.encode(tone))
                t += 1
            if ti < len(tones) - 1:
                for _ in range(self.GAP_TONE):
                    inputs.append(self.encode("silence"))
                    t += 1
        return inputs, events

    def gen_gap(self):
        return [self.encode("silence") for _ in range(self.GAP_WORD)]


# ================================================================
#  Experiment Engine
# ================================================================
class RovingExperiment:
    def __init__(self, N_E=1000, pre_steps=50000, n_hab=10,
                 n_trials=50, n_reps=5, plastic_main=True, seed=42):
        self.N_E = N_E
        self.N_U = max(1, int(0.05 * N_E))
        self.pre_steps = pre_steps
        self.n_hab = n_hab
        self.n_trials = n_trials
        self.n_reps = n_reps
        self.plastic_main = plastic_main
        self.seed = seed
        # self.sorn = SORN(N_E=N_E, N_U=self.N_U, seed=seed)
        # self.task = RovingOddballTask(N_E=N_E, N_U=self.N_U)
        self.sorn = SORN(N_E=N_E, N_U=self.N_U, enable_std=True, seed=seed)
        self.task = RovingOddballTask(N_E=N_E, N_U=self.N_U)
        self.rng = np.random.RandomState(seed)
        self.onset_states = []
        self.onset_pre_states = []
        self.onset_meta = []
        self.all_states = []
        self.all_meta = []

    def run(self):
        print("=" * 70)
        print(f"  SORN Roving Oddball | N_E={self.N_E} seed={self.seed}")
        print(f"  Plasticity main phase: {self.plastic_main}")
        print("=" * 70)
        self._warmup()
        self._habituation()
        self._main()
        self.onset_states = np.array(self.onset_states)
        self.onset_pre_states = np.array(self.onset_pre_states)
        self.all_states = np.array(self.all_states)
        return self

    def _warmup(self):
        """Present ABC words to establish sequence structure, not random tones."""
        print(f"\n[Phase 0] Warm-up ({self.pre_steps:,} steps of ABC sequences)...")
        t_total = 0
        while t_total < self.pre_steps:
            inputs, _ = self.task.gen_word("ABC")
            for u in inputs:
                self.sorn.forward(u, plastic=True)
                t_total += 1
                if t_total >= self.pre_steps:
                    break
            if t_total < self.pre_steps:
                for u in self.task.gen_gap():
                    self.sorn.forward(u, plastic=True)
                    t_total += 1
                    if t_total >= self.pre_steps:
                        break
            if t_total % 10000 < 800:
                print(f"  t={t_total:>7,}  rate={self.sorn.x.mean():.4f}")

    def _habituation(self):
        print(f"\n[Phase 1] Habituation ({self.n_hab}x ABC)...")
        for r in range(self.n_hab):
            inputs, _ = self.task.gen_word("ABC")
            for u in inputs:
                self.sorn.forward(u, plastic=True)
            if r < self.n_hab - 1:
                for u in self.task.gen_gap():
                    self.sorn.forward(u, plastic=True)

    def _main(self):
        print(f"\n[Phase 2] Main ({self.n_trials} trials x {self.n_reps} reps)...")
        # BUG FIX: Alternate starting with ABC so trial 0 connects smoothly from habituation
        trial_words = ["ABC" if i % 2 == 0 else "ABD" for i in range(self.n_trials)]
        gt = 0
        wc = 0
        for ti, wt in enumerate(trial_words):
            for rib in range(self.n_reps):
                inputs, events = self.task.gen_word(wt)
                for ev in events:
                    ev["trial_idx"] = ti
                    ev["rep_in_block"] = rib
                    ev["word_counter"] = wc
                    ev["is_deviant"] = (rib == 0)
                    ev["is_standard"] = (rib == self.n_reps - 1)
                onset_ts = {ev["t_local"] for ev in events}
                ev_map = {ev["t_local"]: ev for ev in events}
                for tl, u in enumerate(inputs):
                    pre = self.sorn.pseudo_state().copy()
                    state = self.sorn.forward(u, plastic=self.plastic_main)
                    if tl in onset_ts:
                        ev = ev_map[tl]
                        ev["global_t"] = gt
                        self.onset_states.append(state.copy())
                        self.onset_pre_states.append(pre.copy())
                        self.onset_meta.append(ev)
                    self.all_states.append(state.copy())
                    self.all_meta.append({
                        "global_t": gt, "word_type": wt,
                        "t_in_word": tl, "trial_idx": ti,
                        "rep_in_block": rib, "word_counter": wc
                    })
                    gt += 1
                is_last = (ti == self.n_trials - 1 and rib == self.n_reps - 1)
                if not is_last:
                    for u in self.task.gen_gap():
                        state = self.sorn.forward(u, plastic=self.plastic_main)
                        self.all_states.append(state.copy())
                        self.all_meta.append({
                            "global_t": gt, "word_type": "gap",
                            "t_in_word": -1, "trial_idx": ti,
                            "rep_in_block": rib, "word_counter": wc
                        })
                        gt += 1
                wc += 1
            if (ti + 1) % 10 == 0:
                print(f"  Trial {ti+1}/{self.n_trials}  (t={gt:,})")
        print(f"  Done. {gt:,} steps, {len(self.onset_meta)} onsets.")


# ================================================================
#  Surprisal Computation
# ================================================================
class SurprisalAnalyzer:
    def __init__(self, exp):
        self.exp = exp
        self.meta = exp.onset_meta
        n = len(self.meta)
        self.surprisal_readout = np.zeros(n)
        self.surprisal_pop = np.zeros(n)
        self.surprisal_pca = np.zeros(n)

    def compute_all(self):
        print("\n" + "=" * 70)
        print("  Computing Surprisal")
        print("=" * 70)
        self._readout()
        self._population()
        self._pca()
        return self

    def _readout(self):
        print("\n[Def 1] Readout surprisal...")
        X = self.exp.onset_pre_states
        y = np.array([m["tone_class"] for m in self.meta])
        ro = SoftmaxReadout(RovingOddballTask.N_CLASSES, alpha=1e-3).fit(X, y)
        self.surprisal_readout = ro.surprisal(X, y)
        acc = (ro.predict_proba(X).argmax(1) == y).mean()
        print(f"  Accuracy: {acc:.4f}  Mean surprisal: {self.surprisal_readout.mean():.3f} bits")

    def _population(self, alpha=0.85):
        print("\n[Def 2] Population surprisal (EMA distance)...")
        states = self.exp.onset_states
        N_E = self.exp.N_E
        rmean = [np.zeros(N_E) for _ in range(3)]
        init = [False] * 3
        for i, (s, m) in enumerate(zip(states, self.meta)):
            p = m["tone_idx"]
            if not init[p]:
                rmean[p] = s.copy()
                init[p] = True
                self.surprisal_pop[i] = 0.0
            else:
                self.surprisal_pop[i] = np.linalg.norm(s - rmean[p])
                rmean[p] = alpha * rmean[p] + (1 - alpha) * s
        print(f"  Mean: {self.surprisal_pop.mean():.3f}")

    def _pca(self, nc=10, alpha=0.85):
        print(f"\n[Def 3] PCA surprisal ({nc}-PC)...")
        pca = PCA(n_components=nc, random_state=0)
        spc = pca.fit_transform(self.exp.onset_states)
        print(f"  Var explained: {pca.explained_variance_ratio_.sum():.3f}")
        rmean = [np.zeros(nc) for _ in range(3)]
        init = [False] * 3
        for i, (s, m) in enumerate(zip(spc, self.meta)):
            p = m["tone_idx"]
            if not init[p]:
                rmean[p] = s.copy()
                init[p] = True
                self.surprisal_pca[i] = 0.0
            else:
                self.surprisal_pca[i] = np.linalg.norm(s - rmean[p])
                rmean[p] = alpha * rmean[p] + (1 - alpha) * s
        print(f"  Mean: {self.surprisal_pca.mean():.3f}")

    def get_condition_data(self, stype="readout"):
        surp = getattr(self, f"surprisal_{stype}")
        data = defaultdict(list)
        for i, m in enumerate(self.meta):
            wt = m["word_type"]
            ti = m["tone_idx"]
            rib = m["rep_in_block"]
            if m["is_deviant"]:
                data[(wt, "dev", ti)].append(surp[i])
            if m["is_standard"]:
                data[(wt, "std", ti)].append(surp[i])
            if ti == 2:
                data[(wt, "pos", rib)].append(surp[i])
            if ti == 2 and rib == 0:
                data[(wt, "dev_trial", m["trial_idx"])].append(surp[i])
        return data


# ================================================================
#  Plotting
# ================================================================
def _plab(ax, lab, x=-0.12, y=1.08):
    ax.text(x, y, lab, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left")

def _sig_bracket(ax, x1, x2, y, p, h=0.02):
    star = "n.s."
    if p < 0.001:
        star = "***"
    elif p < 0.01:
        star = "**"
    elif p < 0.05:
        star = "*"
    yr = ax.get_ylim()[1] - ax.get_ylim()[0]
    dy = h * yr
    ax.plot([x1, x1, x2, x2], [y, y + dy, y + dy, y], lw=0.8, c="k")
    ax.text((x1 + x2) / 2, y + dy, star, ha="center", va="bottom", fontsize=7)


def plot_first_vs_last_blocks(exp, ana, fname):
    print("\n[Extension] Plotting 3rd tone surprisal for first vs. last blocks...")

    trials_abc = sorted(list(set([m["trial_idx"] for m in exp.onset_meta if m["word_type"] == "ABC"])))
    trials_abd = sorted(list(set([m["trial_idx"] for m in exp.onset_meta if m["word_type"] == "ABD"])))

    first_abc, last_abc = trials_abc[0], trials_abc[-1]
    first_abd, last_abd = trials_abd[0], trials_abd[-1]

    metrics = [
        ("readout", "Readout Surprisal (Def 1)"),
        ("pop", "Population Distance (Def 2)"),
        ("pca", "PCA Distance (Def 3)")
    ]

    # Create a 2x3 grid. Top row = First blocks, Bottom row = Last blocks
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), sharex=True, sharey='col')
    reps = np.arange(1, 6)

    for col_idx, (m_key, m_name) in enumerate(metrics):
        ax_first = axes[0, col_idx]
        ax_last = axes[1, col_idx]
        surp = getattr(ana, f"surprisal_{m_key}")

        def get_block_surprisal(t_idx):
            vals = []
            for i, m in enumerate(exp.onset_meta):
                if m["trial_idx"] == t_idx and m["tone_idx"] == 2:
                    vals.append((m["rep_in_block"], surp[i]))
            vals.sort(key=lambda x: x[0])
            return [v[1] for v in vals]

        v_first_abc = get_block_surprisal(first_abc)
        v_first_abd = get_block_surprisal(first_abd)
        v_last_abc = get_block_surprisal(last_abc)
        v_last_abd = get_block_surprisal(last_abd)

        # Plot Top Row (First Blocks)
        ax_first.plot(reps, v_first_abc, color=COL["C_line"], marker="o", ls="-", lw=2.0, label="First ABC block")
        ax_first.plot(reps, v_first_abd, color=COL["D_line"], marker="s", ls="-", lw=2.0, label="First ABD block")
        ax_first.set_title(m_name, fontsize=10, fontweight="bold")

        # Plot Bottom Row (Last Blocks)
        ax_last.plot(reps, v_last_abc, color=COL["C_line"], marker="o", ls="--", lw=2.0, label="Last ABC block")
        ax_last.plot(reps, v_last_abd, color=COL["D_line"], marker="s", ls="--", lw=2.0, label="Last ABD block")
        ax_last.set_xlabel("Repetition within block", fontsize=9)
        ax_last.set_xticks(reps)

        # Add Y-labels and legends only to the first column to keep it clean
        if col_idx == 0:
            ax_first.set_ylabel("Surprisal (First Blocks)", fontsize=9)
            ax_last.set_ylabel("Surprisal (Last Blocks)", fontsize=9)
            ax_first.legend(frameon=False, fontsize=8)
            ax_last.legend(frameon=False, fontsize=8)

    fig.suptitle("Adaptation of 3rd Tone: Initial vs. Final Blocks", fontweight="bold", fontsize=13, y=0.98)
    plt.tight_layout()
    plt.savefig(fname, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_surprisal_figure(ana, stype, title_sfx, fname):
    data = ana.get_condition_data(stype)
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = GridSpec(2, 2, hspace=0.40, wspace=0.35,
                  left=0.10, right=0.95, top=0.90, bottom=0.08)
    xp = np.arange(3)
    w = 0.35

    # A: ABC dev vs std
    ax = fig.add_subplot(gs[0, 0])
    _plab(ax, "A")
    for ci, (cond, col, lab) in enumerate([
        ("dev", COL["ABC_dev"], "Deviant (1st)"),
        ("std", COL["ABC_std"], "Standard (5th)")
    ]):
        m_arr = []
        se_arr = []
        for ti in range(3):
            v = np.array(data.get(("ABC", cond, ti), [0]))
            m_arr.append(v.mean())
            se_arr.append(v.std() / max(np.sqrt(len(v)), 1))
        offset = -w / 2 if ci == 0 else w / 2
        ax.bar(xp + offset, m_arr, w, yerr=se_arr, color=col,
               edgecolor="white", lw=0.5, capsize=3, label=lab,
               error_kw={"lw": 0.8})
    dv = np.array(data.get(("ABC", "dev", 2), []))
    sv = np.array(data.get(("ABC", "std", 2), []))
    if len(dv) > 1 and len(sv) > 1:
        _, p = stats.ttest_ind(dv, sv)
        ymax = max(dv.mean() + dv.std() / np.sqrt(len(dv)),
                   sv.mean() + sv.std() / np.sqrt(len(sv)))
        _sig_bracket(ax, 2 - w / 2, 2 + w / 2, ymax * 1.02, p)
    ax.set_xticks(xp)
    ax.set_xticklabels(["A", "B", "C"])
    ax.set_xlabel("Tone")
    ax.set_ylabel("Surprisal")
    ax.set_title("ABC: Deviant vs Standard")
    ax.legend(frameon=False, fontsize=7)

    # B: ABD dev vs std
    ax = fig.add_subplot(gs[0, 1])
    _plab(ax, "B")
    for ci, (cond, col, lab) in enumerate([
        ("dev", COL["ABD_dev"], "Deviant (1st)"),
        ("std", COL["ABD_std"], "Standard (5th)")
    ]):
        m_arr = []
        se_arr = []
        for ti in range(3):
            v = np.array(data.get(("ABD", cond, ti), [0]))
            m_arr.append(v.mean())
            se_arr.append(v.std() / max(np.sqrt(len(v)), 1))
        offset = -w / 2 if ci == 0 else w / 2
        ax.bar(xp + offset, m_arr, w, yerr=se_arr, color=col,
               edgecolor="white", lw=0.5, capsize=3, label=lab,
               error_kw={"lw": 0.8})
    dv = np.array(data.get(("ABD", "dev", 2), []))
    sv = np.array(data.get(("ABD", "std", 2), []))
    if len(dv) > 1 and len(sv) > 1:
        _, p = stats.ttest_ind(dv, sv)
        ymax = max(dv.mean() + dv.std() / np.sqrt(len(dv)),
                   sv.mean() + sv.std() / np.sqrt(len(sv)))
        _sig_bracket(ax, 2 - w / 2, 2 + w / 2, ymax * 1.02, p)
    ax.set_xticks(xp)
    ax.set_xticklabels(["A", "B", "D"])
    ax.set_xlabel("Tone")
    ax.set_ylabel("Surprisal")
    ax.set_title("ABD: Deviant vs Standard")
    ax.legend(frameon=False, fontsize=7)

    # C: Adaptation within block
    ax = fig.add_subplot(gs[1, 0])
    _plab(ax, "C")
    positions = np.arange(1, 6)
    for wt, col, mk, tl in [
        ("ABC", COL["C_line"], "o", "Tone C (ABC)"),
        ("ABD", COL["D_line"], "s", "Tone D (ABD)")
    ]:
        m_arr = []
        se_arr = []
        for p in range(5):
            v = np.array(data.get((wt, "pos", p), [0]))
            m_arr.append(v.mean())
            se_arr.append(v.std() / max(np.sqrt(len(v)), 1))
        ax.errorbar(positions, m_arr, yerr=se_arr, color=col,
                    marker=mk, ms=5, capsize=3, label=tl, lw=1.5)
    ax.set_xlabel("Position in block")
    ax.set_ylabel("Surprisal (3rd tone)")
    ax.set_title("Adaptation within block")
    ax.set_xticks(positions)
    ax.legend(frameon=False)

    # D: Deviant across trials
    ax = fig.add_subplot(gs[1, 1])
    _plab(ax, "D")
    for wt, col, mk, tl in [
        ("ABC", COL["C_line"], "o", "Tone C deviant"),
        ("ABD", COL["D_line"], "s", "Tone D deviant")
    ]:
        ts = {}
        for k, v in data.items():
            if k[0] == wt and k[1] == "dev_trial":
                ts[k[2]] = np.mean(v)
        if ts:
            tx = sorted(ts)
            ty = [ts[t] for t in tx]
            ax.plot(tx, ty, color=col, alpha=0.25, lw=0.8)
            if len(ty) >= 5:
                k5 = np.ones(5) / 5
                ys = np.convolve(ty, k5, "valid")
                xs = tx[2:2 + len(ys)]
                ax.plot(xs, ys, color=col, marker=mk, ms=3,
                        lw=1.5, label=tl)
            else:
                ax.plot(tx, ty, color=col, marker=mk, ms=3,
                        lw=1.5, label=tl)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Surprisal (3rd tone, deviant)")
    ax.set_title("Deviant surprisal across trials")
    ax.legend(frameon=False)

    fig.suptitle(f"Neural Surprisal \u2014 {title_sfx}",
                 fontsize=11, fontweight="bold", y=0.97)
    plt.savefig(fname)
    plt.close()
    print(f"  Saved: {fname}")


def plot_pca_trajectories(exp, fname):
    print("\n[Figure 4] PCA trajectories...")
    meta = exp.all_meta
    states = exp.all_states

    # Segment words
    segs = {"ABC": [], "ABD": []}
    buf = []
    bwt = None
    bwc = None
    for i, m in enumerate(meta):
        if m["word_type"] == "gap":
            if buf and bwt in segs:
                segs[bwt].append({
                    "s": np.array(buf),
                    "trial": meta[max(0, i - 1)].get("trial_idx", 0),
                    "rep": meta[max(0, i - 1)].get("rep_in_block", 0),
                })
            buf = []
            bwt = None
            bwc = None
            continue
        wc = m["word_counter"]
        if wc != bwc:
            if buf and bwt in segs:
                segs[bwt].append({
                    "s": np.array(buf),
                    "trial": meta[max(0, i - 1)].get("trial_idx", 0),
                    "rep": meta[max(0, i - 1)].get("rep_in_block", 0),
                })
            buf = [states[i]]
            bwt = m["word_type"]
            bwc = wc
        else:
            buf.append(states[i])
    if buf and bwt in segs:
        segs[bwt].append({
            "s": np.array(buf),
            "trial": meta[-1].get("trial_idx", 0),
            "rep": meta[-1].get("rep_in_block", 0),
        })

    # Fit PCA on all word segments
    all_pts = np.vstack([s["s"] for wt in segs for s in segs[wt]])
    pca = PCA(n_components=10, random_state=0).fit(all_pts)

    fig = plt.figure(figsize=(7.2, 6.0))
    gs = GridSpec(2, 2, hspace=0.40, wspace=0.35,
                  left=0.10, right=0.95, top=0.90, bottom=0.08)

    # A: 2D mean trajectories (last 10 trials)
    ax = fig.add_subplot(gs[0, 0])
    _plab(ax, "A")
    nt = exp.n_trials
    tone_labels_map = {"ABC": ["A", "B", "C"], "ABD": ["A", "B", "D"]}
    for wt, col, ls, lab in [
        ("ABC", COL["C_line"], "-", "ABC"),
        ("ABD", COL["D_line"], "--", "ABD")
    ]:
        recent = [s for s in segs[wt] if s["trial"] >= nt - 10]
        if not recent:
            continue
        ml = min(s["s"].shape[0] for s in recent)
        aln = np.array([s["s"][:ml] for s in recent])
        mp = pca.transform(aln.mean(0))
        # Individual trials (faint)
        for s in recent:
            pi = pca.transform(s["s"][:ml])
            ax.plot(pi[:, 0], pi[:, 1], color=col, alpha=0.06, lw=0.4)
        # Mean
        ax.plot(mp[:, 0], mp[:, 1], color=col, ls=ls, lw=2.0, label=lab)
        # Tone onsets
        for k, to in enumerate([0, 100, 200]):
            if to < ml:
                ax.scatter(mp[to, 0], mp[to, 1], color=col, s=50,
                           zorder=5, edgecolors="white", lw=0.8)
                ax.annotate(tone_labels_map[wt][k],
                            (mp[to, 0], mp[to, 1]),
                            fontsize=7, fontweight="bold",
                            xytext=(5, 5), textcoords="offset points",
                            color=col)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Mean trajectory (last 10 trials)")
    ax.legend(frameon=False)

    # B: 3D
    ax3 = fig.add_subplot(gs[0, 1], projection="3d")
    bbox = ax3.get_position()
    fig.text(bbox.x0 - 0.01, bbox.y1 + 0.02, "B",
             fontsize=12, fontweight="bold", va="top")
    for wt, col, ls in [("ABC", COL["C_line"], "-"),
                         ("ABD", COL["D_line"], "--")]:
        recent = [s for s in segs[wt] if s["trial"] >= nt - 10]
        if not recent:
            continue
        ml = min(s["s"].shape[0] for s in recent)
        mp = pca.transform(np.array([s["s"][:ml] for s in recent]).mean(0))
        ax3.plot(mp[:, 0], mp[:, 1], mp[:, 2], color=col, ls=ls,
                 lw=1.5, label=wt)
    ax3.set_xlabel("PC1", fontsize=7, labelpad=2)
    ax3.set_ylabel("PC2", fontsize=7, labelpad=2)
    ax3.set_zlabel("PC3", fontsize=7, labelpad=2)
    ax3.tick_params(labelsize=6)
    ax3.legend(frameon=False, fontsize=7)

    # C: Variance explained
    ax = fig.add_subplot(gs[1, 0])
    _plab(ax, "C")
    ve = pca.explained_variance_ratio_ * 100
    cv = np.cumsum(ve)
    ax.bar(range(1, 11), ve, color="#4393C3", edgecolor="white",
           lw=0.5, alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(range(1, 11), cv, "k-o", ms=4, lw=1.2)
    ax2.set_ylabel("Cumulative %", fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_title("PCA spectrum")
    ax.set_xticks(range(1, 11))

    # D: Onset clusters
    ax = fig.add_subplot(gs[1, 1])
    _plab(ax, "D")
    pca_on = PCA(n_components=10, random_state=0).fit(exp.onset_states)
    oproj = pca_on.transform(exp.onset_states)
    tc = {"A": "#00B4D8", "B": "#90BE6D", "C": COL["C_line"], "D": COL["D_line"]}
    tm = {"A": "o", "B": "s", "C": "^", "D": "D"}
    for tn in ["A", "B", "C", "D"]:
        idx = np.array([i for i, m in enumerate(exp.onset_meta)
                        if m["tone"] == tn and m["trial_idx"] >= nt - 20])
        if len(idx) > 0:
            ax.scatter(oproj[idx, 0], oproj[idx, 1], c=tc[tn],
                       marker=tm[tn], s=15, alpha=0.5,
                       label=f"Tone {tn}", edgecolors="none")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Tone-onset clusters (last 20 trials)")
    ax.legend(frameon=False, markerscale=2, fontsize=7)

    fig.suptitle("PCA State-Space Analysis",
                 fontsize=11, fontweight="bold", y=0.97)
    plt.savefig(fname)
    plt.close()
    print(f"  Saved: {fname}")


def plot_summary(exp, ana, fname):
    print("\n[Figure 5] Summary statistics...")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    c3 = ["#2166AC", "#B2182B", "#4DAF4A"]
    l3 = ["Readout", "Population", "PCA"]

    # A: Distribution
    ax = axes[0]
    _plab(ax, "A")
    for s, lab, col in zip(
        [ana.surprisal_readout, ana.surprisal_pop, ana.surprisal_pca], l3, c3
    ):
        ax.hist(s[s > 0], bins=30, alpha=0.5, color=col, label=lab,
                density=True, edgecolor="white", lw=0.3)
    ax.set_xlabel("Surprisal")
    ax.set_ylabel("Density")
    ax.set_title("Distributions")
    ax.legend(frameon=False, fontsize=6)

    # B: MMN effect
    ax = axes[1]
    _plab(ax, "B")
    xp = np.arange(3)
    w = 0.25
    for si, (st, col) in enumerate(zip(["readout", "pop", "pca"], c3)):
        d = ana.get_condition_data(st)
        diffs = []
        for wt in ["ABC", "ABD"]:
            dv = np.array(d.get((wt, "dev", 2), [0]))
            sv = np.array(d.get((wt, "std", 2), [0]))
            diffs.append(dv.mean() - sv.mean())
        ad = []
        asd = []
        for wt in ["ABC", "ABD"]:
            ad.extend(d.get((wt, "dev", 2), []))
            asd.extend(d.get((wt, "std", 2), []))
        diffs.append(np.mean(ad) - np.mean(asd))
        ax.bar(xp + si * w, diffs, w, color=col, edgecolor="white",
               lw=0.5, label=l3[si])
    ax.set_xticks(xp + w)
    ax.set_xticklabels(["ABC\n(C)", "ABD\n(D)", "Overall"])
    ax.set_ylabel(r"$\Delta$ Surprisal" + "\n(Dev \u2212 Std)")
    ax.set_title("MMN-like effect (3rd tone)")
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.legend(frameon=False, fontsize=6)

    # C: Effect size
    ax = axes[2]
    _plab(ax, "C")
    for si, (st, col, lab) in enumerate(zip(["readout", "pop", "pca"], c3, l3)):
        d = ana.get_condition_data(st)
        ds = []
        for ti in range(3):
            dv = []
            sv = []
            for wt in ["ABC", "ABD"]:
                dv.extend(d.get((wt, "dev", ti), []))
                sv.extend(d.get((wt, "std", ti), []))
            if dv and sv:
                ps = np.sqrt((np.var(dv) + np.var(sv)) / 2 + 1e-12)
                ds.append((np.mean(dv) - np.mean(sv)) / ps)
            else:
                ds.append(0)
        ax.plot([1, 2, 3], ds, "o-", color=col, ms=5, label=lab, lw=1.5)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["Tone 1", "Tone 2", "Tone 3"])
    ax.set_ylabel("Effect size (Cohen's d)")
    ax.set_title("Dev\u2212Std by tone position")
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.legend(frameon=False, fontsize=7)

    plt.tight_layout()
    plt.savefig(fname)
    plt.close()
    print(f"  Saved: {fname}")


# ================================================================
#  Main
# ================================================================
def main():
    out = "./plots/roving"
    print("=" * 70)
    print("  SORN Roving Oddball - Neural Surprisal Analysis")
    print("=" * 70)

    exp = RovingExperiment(
        N_E=200,
        pre_steps=50000,
        n_hab=10,
        n_trials=50,
        n_reps=5,
        plastic_main=True,   # set False to disable plasticity in main phase
        seed=42,
    ).run()

    ana = SurprisalAnalyzer(exp).compute_all()

    print("\n" + "=" * 70)
    print("  Generating Figures")
    print("=" * 70)
    os.makedirs(out, exist_ok=True)
    plot_surprisal_figure(ana, "readout", "Readout-Based (Def. 1)",
                          f"{out}/fig1_surprisal_readout.png")
    plot_surprisal_figure(ana, "pop", "Population Distance (Def. 2)",
                          f"{out}/fig2_surprisal_population.png")
    plot_surprisal_figure(ana, "pca", "PCA Distance (Def. 3)",
                          f"{out}/fig3_surprisal_pca.png")
    plot_pca_trajectories(exp, f"{out}/fig4_pca_trajectories.png")
    plot_summary(exp, ana, f"{out}/fig5_summary_statistics.png")

    plot_first_vs_last_blocks(exp, ana, f"{out}/fig6_first_vs_last_blocks.png")

    # Results table
    print("\n" + "=" * 70)
    print("  RESULTS - 3rd Tone (C vs D)")
    print("=" * 70)
    hdr = f"  {'Measure':<14} {'ABC-Dev':>9} {'ABC-Std':>9} {'ABD-Dev':>9} {'ABD-Std':>9} {'Delta':>8} {'p-val':>8}"
    print(hdr)
    print("  " + "-" * 62)
    for st, lab in [("readout", "Readout"), ("pop", "Population"), ("pca", "PCA")]:
        d = ana.get_condition_data(st)
        v = {}
        for wt in ["ABC", "ABD"]:
            for c in ["dev", "std"]:
                v[(wt, c)] = np.array(d.get((wt, c, 2), [0]))
        delta = (v[("ABC", "dev")].mean() + v[("ABD", "dev")].mean()) / 2 - \
                (v[("ABC", "std")].mean() + v[("ABD", "std")].mean()) / 2
        all_dev = np.concatenate([v[("ABC", "dev")], v[("ABD", "dev")]])
        all_std = np.concatenate([v[("ABC", "std")], v[("ABD", "std")]])
        if len(all_dev) > 1 and len(all_std) > 1:
            _, p = stats.ttest_ind(all_dev, all_std)
        else:
            p = 1.0
        print(f"  {lab:<14} {v[('ABC','dev')].mean():>9.3f} {v[('ABC','std')].mean():>9.3f} "
              f"{v[('ABD','dev')].mean():>9.3f} {v[('ABD','std')].mean():>9.3f} "
              f"{delta:>+8.3f} {p:>8.4f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
