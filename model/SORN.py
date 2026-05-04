"""
SORN: A Self-Organizing Recurrent Neural Network
==================================================
Exact replication of:
    Lazar, A., Pipa, G., & Triesch, J. (2009).
    "SORN: a self-organizing recurrent neural network."
    Frontiers in Computational Neuroscience, 3, 23.

Implementation uses NumPy for all computation.
"""

from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


# ──────────────────────────────────────────────────────────────────────
#  SORN Classic — Core Network
# ──────────────────────────────────────────────────────────────────────

class SORN_Classic:
    """
    Self-Organizing Recurrent Neural Network (2009 vanilla model).

    Architecture (Section "Network definition"):
        N_E excitatory + N_I = 0.2*N_E inhibitory binary threshold neurons
        W^EE: sparse random, W^EI/W^IE: all-to-all, no W^II

    Plasticity (Section "Plasticity mechanisms"):
        1. STDP on W^EE (Eq. 5)
        2. SN  on W^EE (Eq. 6)
        3. IP  on T^E  (Eq. 7)
        4. SP (optional, not in 2009 paper)
    """

    def __init__(self, N_E=200, N_I=None, N_U=None, lambda_W=10,
                 T_E_max=0.5, T_I_max=1.0, eta_stdp=0.001, eta_ip=0.001,
                 H_IP=None, sp_enable=False, sp_T=1000,
                 sp_prune_threshold=1e-4, seed=None):

        self._rng = np.random.RandomState(seed)
        self.N_E = N_E
        self.N_I = N_I if N_I is not None else int(0.2 * N_E)
        self.N_U = N_U if N_U is not None else max(1, int(0.05 * N_E))
        self.eta_stdp = eta_stdp
        self.eta_ip = eta_ip
        self.H_IP = H_IP if H_IP is not None else 2.0 * self.N_U / self.N_E
        self.sp_enable = sp_enable
        self.sp_T = sp_T
        self.sp_prune_threshold = sp_prune_threshold
        self.lambda_W = lambda_W
        self.T_E_max = T_E_max
        self.T_I_max = T_I_max

        self._init_weights()
        self._init_thresholds()
        self._init_state()
        self.t = 0

    def _init_weights(self):
        """Paper: weights from U[0,1], normalized so incoming sum = 1."""
        N_E, N_I, rng = self.N_E, self.N_I, self._rng

        # W^EE: sparse Erdos-Renyi, no self-connections
        p_ee = self.lambda_W / N_E
        mask = (rng.rand(N_E, N_E) < p_ee).astype(np.float64)
        np.fill_diagonal(mask, 0.0)
        W = rng.rand(N_E, N_E) * mask
        rs = np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        self.W_EE = W / rs
        self.mask_EE = (self.W_EE > 0).astype(np.float64)

        # W^EI: inhibitory -> excitatory (all-to-all), shape (N_E, N_I)
        W = rng.rand(N_E, N_I)
        self.W_EI = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

        # W^IE: excitatory -> inhibitory (all-to-all), shape (N_I, N_E)
        W = rng.rand(N_I, N_E)
        self.W_IE = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

    def _init_thresholds(self):
        """Paper: T drawn from U[0, T_max]."""
        self.T_E = self._rng.rand(self.N_E) * self.T_E_max
        self.T_I = self._rng.rand(self.N_I) * self.T_I_max

    def _init_state(self):
        self.x = np.zeros(self.N_E)
        self.y = np.zeros(self.N_I)
        self.x_prev = np.zeros(self.N_E)

    # ── State update: Eqs. (1) and (2) ──

    def step(self, u):
        """
        Eq(1): x_i(t+1) = Theta(Sum W^EE x - Sum W^EI y + u - T^E)
        Eq(2): y_k(t+1) = Theta(Sum W^IE x - T^I)
        Note: y uses x(t), not x(t+1).
        """
        self.x_prev = self.x.copy()
        pot_E = self.W_EE @ self.x - self.W_EI @ self.y + u - self.T_E
        x_new = (pot_E > 0).astype(np.float64)
        pot_I = self.W_IE @ self.x - self.T_I
        y_new = (pot_I > 0).astype(np.float64)
        self.x = x_new
        self.y = y_new
        self.t += 1
        return self.x, self.y

    def pseudo_state(self):
        """Eq(3-4): x'_i = Theta(R_i) where R excludes input drive."""
        R = self.W_EE @ self.x - self.W_EI @ self.y - self.T_E
        return (R > 0).astype(np.float64)

    # ── Plasticity ──

    def apply_stdp(self):
        """Eq(5): dW_ij = eta*(x_i(t)*x_j(t-1) - x_i(t-1)*x_j(t))"""
        dW = self.eta_stdp * (
            np.outer(self.x, self.x_prev) - np.outer(self.x_prev, self.x)
        )
        self.W_EE = self.W_EE + dW * self.mask_EE
        self.W_EE = np.maximum(self.W_EE, 0.0)

    def apply_sn(self):
        """Eq(6): W_ij <- W_ij / sum_j W_ij  (incoming weights sum to 1)"""
        rs = np.maximum(self.W_EE.sum(axis=1, keepdims=True), 1e-12)
        self.W_EE = self.W_EE / rs

    def apply_ip(self):
        """Eq(7): T_i(t+1) = T_i(t) + eta_IP*(x_i(t) - H_IP)"""
        self.T_E = self.T_E + self.eta_ip * (self.x - self.H_IP)

    def apply_sp(self):
        """Structural Plasticity (optional, not in 2009 paper)."""
        if not self.sp_enable or self.t % self.sp_T != 0:
            return
        target = self.mask_EE.sum()
        prune = (self.W_EE < self.sp_prune_threshold) & (self.mask_EE > 0)
        self.W_EE[prune] = 0.0
        self.mask_EE[prune] = 0.0
        np.fill_diagonal(self.mask_EE, 0.0)
        np.fill_diagonal(self.W_EE, 0.0)
        deficit = int(target - self.mask_EE.sum())
        if deficit > 0:
            cands = np.argwhere(self.mask_EE == 0)
            cands = cands[cands[:, 0] != cands[:, 1]]
            if len(cands) > 0:
                chosen = self._rng.choice(len(cands), min(deficit, len(cands)),
                                          replace=False)
                for idx in chosen:
                    i, j = cands[idx]
                    self.mask_EE[i, j] = 1.0
                    self.W_EE[i, j] = 1e-3

    def plasticity(self):
        """Apply all rules in order: STDP -> SN -> IP -> SP."""
        self.apply_stdp()
        self.apply_sn()
        self.apply_ip()
        self.apply_sp()

    def forward(self, u, plastic=True):
        """Full step: dynamics + optional plasticity. Returns pseudo-state."""
        self.step(u)
        if plastic:
            self.plasticity()
        return self.pseudo_state()

    def firing_rate(self):
        return float(self.x.mean())

    def weight_stats(self):
        a = self.W_EE[self.mask_EE > 0]
        if len(a) == 0:
            return {"mean": 0, "std": 0, "sparsity": 1.0, "n_syn": 0}
        return {"mean": float(a.mean()), "std": float(a.std()),
                "sparsity": 1.0 - self.mask_EE.mean(),
                "n_syn": float(self.mask_EE.sum())}


# ──────────────────────────────────────────────────────────────────────
#  Counting Task
# ──────────────────────────────────────────────────────────────────────

class CountingTask:
    """
    Section "Results": random alternation of:
        S1: a b^n c
        S2: e d^n f
    """

    def __init__(self, n, N_E, N_U, rng=None):
        self.n = n
        self.N_E = N_E
        self.N_U = N_U
        self.rng = rng or np.random.RandomState()
        self.word1 = ["a"] + ["b"] * n + ["c"]
        self.word2 = ["e"] + ["d"] * n + ["f"]
        self.n_conditions = 2 * (n + 2)
        self.sym2idx = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5}

    def generate_sequence(self, length):
        symbols, inputs = [], []
        while len(symbols) < length:
            word, wn = (self.word1, "S1") if self.rng.rand() < 0.5 else (self.word2, "S2")
            for pos, ch in enumerate(word):
                if len(symbols) >= length:
                    break
                symbols.append((ch, pos, wn))
                inputs.append(self._encode(ch))
        return symbols, inputs

    def _encode(self, ch):
        u = np.zeros(self.N_E)
        idx = self.sym2idx[ch]
        s, e = idx * self.N_U, min((idx + 1) * self.N_U, self.N_E)
        if s < self.N_E:
            u[s:e] = 1.0
        return u

    def label(self, info):
        _, pos, wn = info
        return pos if wn == "S1" else (self.n + 2) + pos

    def optimal_perf(self):
        return (self.n + 1) / (self.n + 2)


# ──────────────────────────────────────────────────────────────────────
#  Readout
# ──────────────────────────────────────────────────────────────────────

class LinearReadout:
    """Moore-Penrose pseudoinverse / Ridge Regression readout."""

    def __init__(self, n_classes, alpha=1e-4):
        self.nc = n_classes
        self.alpha = alpha
        self.W = None

    def train(self, X, y):
        T, N = X.shape
        Y = np.zeros((T, self.nc))
        for i in range(T):
            Y[i, int(y[i])] = 1.0
        XtX = X.T @ X + self.alpha * np.eye(N)
        self.W = np.linalg.solve(XtX, X.T @ Y)

    def predict(self, X):
        return (X @ self.W).argmax(axis=1)

    def accuracy(self, X, y):
        return float((self.predict(X) == y.astype(int)).mean())


# ──────────────────────────────────────────────────────────────────────
#  Experiment runner
# ──────────────────────────────────────────────────────────────────────

def run_experiment(N_E=200, n=8, pl_steps=50_000, tr_steps=5_000,
                   te_steps=5_000, verbose=True, sp=False, seed=42):
    """Full counting task protocol as in the paper."""
    N_U = max(1, int(0.05 * N_E))
    results = {}

    if verbose:
        print(f"\n{'='*65}")
        print(f"  SORN Counting Task  |  N_E={N_E}, n={n}, N_U={N_U}")
        print(f"  H_IP={2*N_U/N_E:.4f}, lambda_W=10")
        opt = (n+1)/(n+2)
        print(f"  Optimal absolute performance: {opt:.4f}")
        print(f"{'='*65}")

    # === SORN ===
    sorn = SORN_Classic(N_E=N_E, N_U=N_U, sp_enable=sp, seed=seed)

    # Phase 1: Plasticity
    if verbose:
        print(f"\n[SORN] Plasticity phase ({pl_steps:,} steps)...")
    task_pl = CountingTask(n, N_E, N_U, np.random.RandomState(seed+1))
    syms_pl, inp_pl = task_pl.generate_sequence(pl_steps)
    for i in range(pl_steps):
        sorn.forward(inp_pl[i], plastic=True)
        if verbose and (i+1) % 10_000 == 0:
            ws = sorn.weight_stats()
            print(f"  t={i+1:>6,}  rate={sorn.firing_rate():.4f}  "
                  f"W_mean={ws['mean']:.4f}  syn={ws['n_syn']:.0f}")

    # Phase 2: Train readout
    if verbose:
        print(f"\n[SORN] Training readout ({tr_steps:,} steps)...")
    task_tr = CountingTask(n, N_E, N_U, np.random.RandomState(seed+2))
    syms_tr, inp_tr = task_tr.generate_sequence(tr_steps)
    S_tr = np.zeros((tr_steps, N_E))
    L_tr = np.zeros(tr_steps, dtype=int)
    for i in range(tr_steps):
        S_tr[i] = sorn.forward(inp_tr[i], plastic=False)
        L_tr[i] = task_tr.label(syms_tr[i])
    ro_sorn = LinearReadout(task_tr.n_conditions)
    ro_sorn.train(S_tr, L_tr)
    if verbose:
        print(f"  Train acc: {ro_sorn.accuracy(S_tr, L_tr):.4f}")

    # Phase 3: Test
    if verbose:
        print(f"\n[SORN] Testing ({te_steps:,} steps)...")
    task_te = CountingTask(n, N_E, N_U, np.random.RandomState(seed+3))
    syms_te, inp_te = task_te.generate_sequence(te_steps)
    S_te = np.zeros((te_steps, N_E))
    L_te = np.zeros(te_steps, dtype=int)
    for i in range(te_steps):
        S_te[i] = sorn.forward(inp_te[i], plastic=False)
        L_te[i] = task_te.label(syms_te[i])
    acc_sorn = ro_sorn.accuracy(S_te, L_te)
    ch = 1.0 / task_te.n_conditions
    opt = task_te.optimal_perf()
    np_sorn = max(0, min(1, (acc_sorn - ch) / (opt - ch))) if opt > ch else 0
    if verbose:
        print(f"  Test acc:   {acc_sorn:.4f}")
        print(f"  Norm perf:  {np_sorn:.4f}")
    results["sorn_acc"] = acc_sorn
    results["sorn_np"] = np_sorn
    results["sorn"] = sorn

    # === Static Reservoir ===
    if verbose:
        print(f"\n{'─'*65}")
        print(f"[Static] Control (no plasticity)...")
    st = SORN_Classic(N_E=N_E, N_U=N_U, seed=seed+100)
    S_tr_st = np.zeros((tr_steps, N_E))
    for i in range(tr_steps):
        S_tr_st[i] = st.forward(inp_tr[i], plastic=False)
    ro_st = LinearReadout(task_te.n_conditions)
    ro_st.train(S_tr_st, L_tr)
    st2 = SORN_Classic(N_E=N_E, N_U=N_U, seed=seed+100)
    S_te_st = np.zeros((te_steps, N_E))
    for i in range(te_steps):
        S_te_st[i] = st2.forward(inp_te[i], plastic=False)
    acc_st = ro_st.accuracy(S_te_st, L_te)
    np_st = max(0, min(1, (acc_st - ch) / (opt - ch))) if opt > ch else 0
    if verbose:
        print(f"  Test acc:   {acc_st:.4f}")
        print(f"  Norm perf:  {np_st:.4f}")
    results["static_acc"] = acc_st
    results["static_np"] = np_st

    if verbose:
        print(f"\n{'='*65}")
        print(f"  RESULT:  SORN {np_sorn:.4f}  vs  Static {np_st:.4f}")
        r = np_sorn / max(np_st, 1e-8)
        print(f"  SORN advantage: {r:.2f}x")
        print(f"{'='*65}")

    return results


# ──────────────────────────────────────────────────────────────────────
#  Plotting
# ──────────────────────────────────────────────────────────────────────

def plot_analysis(sorn, task, n_steps=2000, path="/home/claude/sorn_analysis.png"):
    syms, inp = task.generate_sequence(n_steps)
    raster = np.zeros((n_steps, sorn.N_E))
    rates = np.zeros(sorn.N_E)
    for i in range(n_steps):
        sorn.forward(inp[i], plastic=False)
        raster[i] = sorn.x.copy()
        rates += sorn.x
    rates /= n_steps

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"SORN Analysis (n={task.n}, N_E={sorn.N_E})",
                 fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    sub = raster[-500:, :50].T
    ax.imshow(sub, aspect="auto", cmap="binary", interpolation="none")
    ax.set_xlabel("Time"); ax.set_ylabel("Neuron")
    ax.set_title("A) Raster Plot (last 500 steps, 50 neurons)")

    ax = axes[0, 1]
    w = sorn.W_EE[sorn.mask_EE > 0]
    if len(w) > 0:
        ax.hist(w, bins=50, color="steelblue", edgecolor="white", alpha=0.85)
        ax.axvline(w.mean(), color="red", ls="--", label=f"mean={w.mean():.4f}")
    ax.set_xlabel("Weight"); ax.set_ylabel("Count")
    ax.set_title("B) W^EE Distribution"); ax.legend()

    ax = axes[1, 0]
    ax.hist(rates, bins=30, color="coral", edgecolor="white", alpha=0.85)
    ax.axvline(sorn.H_IP, color="green", ls="--", label=f"H_IP={sorn.H_IP:.3f}")
    ax.set_xlabel("Rate"); ax.set_ylabel("# Neurons")
    ax.set_title("C) Firing Rates (cf. Fig 5E)"); ax.legend()

    ax = axes[1, 1]
    ax.hist(sorn.T_E, bins=30, color="mediumpurple", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Threshold T^E"); ax.set_ylabel("# Neurons")
    ax.set_title("D) Threshold Distribution")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Saved {path}]")


# ──────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  SORN: Self-Organizing Recurrent Neural Network             ║")
    print("║  Replication of Lazar, Pipa & Triesch (2009)                ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    # 1. Main experiment
    res = run_experiment(N_E=200, n=8, seed=42)

    # 2. Analysis plots
    print("\nGenerating analysis plots...")
    sorn = res["sorn"]
    task = CountingTask(8, 200, 10, np.random.RandomState(99))
    plot_analysis(sorn, task, path="../plots/sorn_analysis.png")

    # 3. Scaling (Fig 2A replication)
    print(f"\n{'='*65}")
    print(f"  Scaling: varying n  (cf. Figure 2A)")
    print(f"{'='*65}")
    ns = [4, 6, 8, 10, 12, 14]
    sp, stp = [], []
    for nv in ns:
        r = run_experiment(N_E=200, n=nv, verbose=False, seed=42+nv)
        sp.append(r["sorn_np"]); stp.append(r["static_np"])
        print(f"  n={nv:>2}  SORN={r['sorn_np']:.4f}  Static={r['static_np']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, sp, "go-", lw=2, ms=8, label="SORN")
    ax.plot(ns, stp, "bs-", lw=2, ms=8, label="Static Reservoir")
    ax.set_xlabel("Task difficulty n", fontsize=12)
    ax.set_ylabel("Normalized Performance", fontsize=12)
    ax.set_title("SORN vs Static — Counting Task (cf. Fig. 2A)", fontsize=13)
    ax.legend(fontsize=11); ax.set_ylim(0, 1.1); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("D:/SORN/plots/sorn_scaling.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Saved sorn_scaling.png]")

    print("\n✓ All experiments complete.")