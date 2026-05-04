"""
experiments/lesion_study.py
===========================
Lesion Study for SORN Population Coding.
Compares Targeted vs. Random representation ablation and visualizes
the collapse of the temporal state-space manifold.
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.decomposition import PCA


def run_lesion_study(npz_path: str):
    npz_path_obj = Path(npz_path)
    if not npz_path_obj.exists():
        print(f"Error: File not found at '{npz_path}'")
        return

    print(f"Loading data from {npz_path}...")
    data = np.load(npz_path, allow_pickle=True)

    states = data["states"]
    sym_letters = data["sym_letters"]
    sym_positions = data["sym_positions"]
    sym_words = data["sym_words"]
    n = int(data["n"])

    # Isolate 'b' in 'S1'
    b_mask = (sym_letters == 'b') & (sym_words == 'S1')
    X_b = states[b_mask]
    y_b = sym_positions[b_mask].astype(int)

    unique_positions = sorted(np.unique(y_b))
    n_length = len(unique_positions)
    N_E = X_b.shape[1]
    print(f"Analyzing {len(X_b)} samples across {n_length} indices. Network size: {N_E}")

    # Compute Mean States to find the most "Time-Tuned" Neurons
    mean_states = np.zeros((n_length, N_E))
    for i, pos in enumerate(unique_positions):
        mean_states[i] = X_b[y_b == pos].mean(axis=0)

    # Variance across time defines how "tuned" a neuron is to specific indices
    neuron_variance = mean_states.var(axis=0)
    top_neurons = np.argsort(neuron_variance)[::-1]  # Sorted highest to lowest

    # =========================================================
    # Experiment 1: Progressive Lesioning (Targeted vs Random)
    # =========================================================
    print("Running Progressive Lesioning Experiment...")
    clf = LogisticRegression(max_iter=2000)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lesion_steps = np.arange(0, min(80, N_E), 2)  # Lesion 0, 2, 4... up to 80 neurons
    targeted_acc = []
    random_acc_mean = []
    random_acc_std = []

    for k in lesion_steps:
        # 1. Targeted Lesion
        X_target = X_b.copy()
        if k > 0:
            X_target[:, top_neurons[:k]] = 0.0  # Silence the top k neurons
        score_target = cross_val_score(clf, X_target, y_b, cv=cv).mean()
        targeted_acc.append(score_target)

        # 2. Random Lesion (averaged over 5 random seeds)
        if k > 0:
            rand_scores = []
            for seed in range(5):
                rng = np.random.RandomState(seed + k)
                rand_idx = rng.choice(N_E, k, replace=False)
                X_rand = X_b.copy()
                X_rand[:, rand_idx] = 0.0
                rand_scores.append(cross_val_score(clf, X_rand, y_b, cv=cv).mean())
            random_acc_mean.append(np.mean(rand_scores))
            random_acc_std.append(np.std(rand_scores))
        else:
            random_acc_mean.append(score_target)
            random_acc_std.append(0.0)

    # =========================================================
    # Experiment 2: State-Space Collapse Visualization
    # =========================================================
    print("Projecting Trajectories for Collapse Visualization...")
    lesion_amount = 15  # Visualize the network after killing the top 15 neurons

    X_heavy_lesion = X_b.copy()
    X_heavy_lesion[:, top_neurons[:lesion_amount]] = 0.0

    mean_states_lesioned = np.zeros((n_length, N_E))
    for i, pos in enumerate(unique_positions):
        mean_states_lesioned[i] = X_heavy_lesion[y_b == pos].mean(axis=0)

    # PCA Projection
    pca_base = PCA(n_components=2, random_state=42).fit_transform(mean_states)
    pca_lesioned = PCA(n_components=2, random_state=42).fit_transform(mean_states_lesioned)

    # =========================================================
    # Aesthetic Plotting
    # =========================================================
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor='#0B0C10')
    fig.suptitle(f"Network Lesion Study: Robustness & Memory Collapse (n={n})",
                 color='white', fontsize=20, fontweight='bold', y=0.95)

    # --- Panel A: Progressive Lesion Curve ---
    axA = axes[0, 0]
    axA.plot(lesion_steps, targeted_acc, color='#FF0055', marker='o', linewidth=2.5,
             label='Targeted Lesion (Top Neurons)')
    axA.plot(lesion_steps, random_acc_mean, color='#00FFAA', marker='s', linewidth=2.5, label='Random Lesion (Control)')
    axA.fill_between(lesion_steps,
                     np.array(random_acc_mean) - np.array(random_acc_std),
                     np.array(random_acc_mean) + np.array(random_acc_std),
                     color='#00FFAA', alpha=0.2)

    axA.axhline(1.0 / n_length, color='#888888', linestyle='dashed', label='Random Chance')
    axA.set_title("A) Accuracy Degradation vs. Lesion Size", color='#45A29E', pad=15, fontsize=14)
    axA.set_xlabel("Number of Lesioned Neurons", color='#888888')
    axA.set_ylabel("Decoding Accuracy", color='#888888')
    axA.set_ylim(0, 1.05)
    axA.legend(facecolor='#0B0C10', edgecolor='#1F2833', labelcolor='white')

    # --- Panel B: Neuron Importance Distribution ---
    axB = axes[0, 1]
    top_k_plot = 20
    axB.bar(range(top_k_plot), neuron_variance[top_neurons[:top_k_plot]], color='#0088FF', alpha=0.8)
    axB.set_title(f"B) Tuning Variance of Top {top_k_plot} Neurons", color='#45A29E', pad=15, fontsize=14)
    axB.set_xlabel("Neuron Rank (Most to Least Tuned)", color='#888888')
    axB.set_ylabel("Activity Variance Across Time", color='#888888')
    axB.set_xticks(range(0, top_k_plot, 2))

    # --- Panel C: Baseline Trajectory ---
    axC = axes[1, 0]
    axC.plot(pca_base[:, 0], pca_base[:, 1], color='#1F2833', linestyle='dashed', zorder=1)
    scatter_C = axC.scatter(pca_base[:, 0], pca_base[:, 1], c=unique_positions, cmap='cool', s=200, edgecolor='white',
                            zorder=2)
    for i, txt in enumerate(unique_positions):
        axC.annotate(f"{txt}", (pca_base[i, 0], pca_base[i, 1]), xytext=(0, 10), textcoords='offset points',
                     ha='center', color='white', fontweight='bold')
    axC.set_title("C) Healthy Network State-Space Trajectory", color='#45A29E', pad=15, fontsize=14)
    axC.set_xlabel("PC 1", color='#888888')
    axC.set_ylabel("PC 2", color='#888888')

    # --- Panel D: Lesioned Trajectory ---
    axD = axes[1, 1]
    axD.plot(pca_lesioned[:, 0], pca_lesioned[:, 1], color='#1F2833', linestyle='dashed', zorder=1)
    scatter_D = axD.scatter(pca_lesioned[:, 0], pca_lesioned[:, 1], c=unique_positions, cmap='cool', s=200,
                            edgecolor='#FF0055', zorder=2)
    for i, txt in enumerate(unique_positions):
        axD.annotate(f"{txt}", (pca_lesioned[i, 0], pca_lesioned[i, 1]), xytext=(0, 10), textcoords='offset points',
                     ha='center', color='white', fontweight='bold')
    axD.set_title(f"D) State-Space Collapse (Top {lesion_amount} Neurons Lesioned)", color='#45A29E', pad=15,
                  fontsize=14)
    axD.set_xlabel("PC 1", color='#888888')
    axD.set_ylabel("PC 2", color='#888888')

    # Formatting
    for ax in axes.flatten():
        ax.set_facecolor('#0B0C10')
        ax.tick_params(colors='#888888')
        for spine in ax.spines.values():
            spine.set_color('#1F2833')

    plt.tight_layout()
    save_path = npz_path_obj.with_name(f"lesion_study_n{n}.png")
    plt.savefig(save_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight')
    print(f"\nSaved Lesion Study figure to -> {save_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz_file",
                        default="plots/trajectory/states_n8_NE800_seed42_20260221_032647.npz",
                        type=str, help="Absolute or relative path to the .npz trajectory file")
    args = parser.parse_args()
    run_lesion_study(args.npz_file)