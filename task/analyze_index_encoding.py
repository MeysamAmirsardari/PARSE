"""
experiments/nature_level_proof.py
=================================
A publication-quality analysis suite for SORN population coding.
Combines RSA, Topological Decoding, Permutation Testing, Trajectory Projection,
and Single-Neuron Tuning into a single comprehensive figure.
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, permutation_test_score, StratifiedKFold
from sklearn.metrics import confusion_matrix, pairwise_distances
from sklearn.decomposition import PCA

def nature_level_proof(npz_path: str):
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

    # Isolate the intermediate repetitive states ('b' in 'S1')
    b_mask = (sym_letters == 'b') & (sym_words == 'S1')
    X_b = states[b_mask]
    y_b = sym_positions[b_mask].astype(int)

    if len(X_b) == 0:
        print("Error: Could not find any states for letter 'b' in 'S1'.")
        return

    unique_positions = sorted(np.unique(y_b))
    n_length = len(unique_positions)
    print(f"Analyzing {len(X_b)} samples across {n_length} indices...")

    # Compute Mean States (Centroids) for each Index
    mean_states = np.zeros((n_length, X_b.shape[1]))
    for i, pos in enumerate(unique_positions):
        mean_states[i] = X_b[y_b == pos].mean(axis=0)

    # =========================================================
    # 1. RSA (Representational Similarity Analysis)
    # =========================================================
    print("Computing RSA Distance Matrix...")
    dist_matrix = pairwise_distances(mean_states, metric='euclidean')

    # =========================================================
    # 2. Confusion Matrix (Topological Proof)
    # =========================================================
    print("Training Linear Decoder & Computing Confusion Matrix...")
    clf = LogisticRegression(max_iter=2000)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    y_pred = cross_val_predict(clf, X_b, y_b, cv=cv)
    cm = confusion_matrix(y_b, y_pred, labels=unique_positions)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # =========================================================
    # 3. Permutation Testing (Statistical Significance)
    # =========================================================
    print("Running Permutation Test (100 permutations) for p-value...")
    score, perm_scores, pvalue = permutation_test_score(
        clf, X_b, y_b, scoring="accuracy", cv=cv, n_permutations=100, n_jobs=-1, random_state=42
    )

    # =========================================================
    # 4. State-Space Trajectory (PCA of Mean States)
    # =========================================================
    print("Projecting chronological trajectory via PCA...")
    pca = PCA(n_components=2, random_state=42)
    pca_states = pca.fit_transform(mean_states)

    # =========================================================
    # 5. Single-Neuron Tuning Curves
    # =========================================================
    print("Extracting highest-variance tuned neurons...")
    neuron_variance = mean_states.var(axis=0)
    top_neurons = np.argsort(neuron_variance)[-4:][::-1]

    # =========================================================
    # Aesthetic Plotting (The "Nature-Level" Figure)
    # =========================================================
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(20, 12), facecolor='#0B0C10')
    fig.suptitle(f"Comprehensive Proof of Sequence Encoding (n={n})", color='white', fontsize=22, fontweight='bold', y=0.96)

    # Define Grid Layout
    gs = fig.add_gridspec(2, 3, wspace=0.3, hspace=0.35)

    # --- Panel A: RSA Heatmap ---
    axA = fig.add_subplot(gs[0, 0])
    im = axA.imshow(dist_matrix, cmap='magma', origin='upper')
    axA.set_title("A) Representational Similarity (RSA)", color='#45A29E', pad=15, fontsize=14)
    axA.set_xlabel("Sequence Index", color='#888888')
    axA.set_ylabel("Sequence Index", color='#888888')
    axA.set_xticks(range(n_length)); axA.set_yticks(range(n_length))
    axA.set_xticklabels(unique_positions); axA.set_yticklabels(unique_positions)
    cbar = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.04)
    cbar.set_label('Euclidean Distance', color='#888888')
    cbar.ax.yaxis.set_tick_params(color='#888888')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#888888')

    # --- Panel B: Confusion Matrix ---
    axB = fig.add_subplot(gs[0, 1])
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="mako", cbar=False, ax=axB,
                xticklabels=unique_positions, yticklabels=unique_positions)
    axB.set_title("B) Decoder Confusion Matrix", color='#45A29E', pad=15, fontsize=14)
    axB.set_xlabel("Predicted Index", color='#888888')
    axB.set_ylabel("True Index", color='#888888')

    # --- Panel C: Mean State Trajectory (PCA) ---
    axC = fig.add_subplot(gs[0, 2])
    # Draw path connecting the points
    axC.plot(pca_states[:, 0], pca_states[:, 1], color='#1F2833', linestyle='dashed', zorder=1)
    # Scatter points with a color gradient
    scatter = axC.scatter(pca_states[:, 0], pca_states[:, 1], c=unique_positions, cmap='cool', s=200, edgecolor='white', zorder=2)
    # Annotate points
    for i, txt in enumerate(unique_positions):
        axC.annotate(f"{txt}", (pca_states[i, 0], pca_states[i, 1]), xytext=(0, 10),
                     textcoords='offset points', ha='center', color='white', fontweight='bold')
    axC.set_title("C) Sequence Trajectory in State-Space", color='#45A29E', pad=15, fontsize=14)
    axC.set_xlabel("Principal Component 1", color='#888888')
    axC.set_ylabel("Principal Component 2", color='#888888')
    cbarC = fig.colorbar(scatter, ax=axC, fraction=0.046, pad=0.04)
    cbarC.set_label('Sequence Index', color='#888888')
    cbarC.ax.yaxis.set_tick_params(color='#888888')
    plt.setp(plt.getp(cbarC.ax.axes, 'yticklabels'), color='#888888')

    # --- Panel D: Statistical Significance (Permutation) ---
    axD = fig.add_subplot(gs[1, 0])
    axD.hist(perm_scores, bins=20, color='#FF0055', alpha=0.7, edgecolor='white', label='Null Distribution')
    axD.axvline(score, color='#00FFAA', linestyle='dashed', linewidth=2.5, label=f'True Accuracy: {score*100:.1f}%')
    axD.set_title("D) Statistical Proof of Encoding", color='#45A29E', pad=15, fontsize=14)
    axD.set_xlabel("Decoding Accuracy", color='#888888')
    axD.set_ylabel("Frequency", color='#888888')

    # Calculate y-position dynamically based on max bin height
    hist_counts, _ = np.histogram(perm_scores, bins=20)
    max_height = max(hist_counts) if len(hist_counts) > 0 else 10

    # Safe text placement
    text_x = min(score * 0.8, score - 0.05)
    axD.text(text_x, max_height * 0.8, f"p < {max(pvalue, 0.001):.3f}", color='white', fontsize=14, fontweight='bold')
    axD.legend(facecolor='#0B0C10', edgecolor='#1F2833', labelcolor='white')

    # --- Panel E: Single-Neuron Tuning Profiles ---
    axE = fig.add_subplot(gs[1, 1:])
    colors = ['#00FFAA', '#0088FF', '#FF0055', '#FFFF00']
    for idx, n_idx in enumerate(top_neurons):
        axE.plot(unique_positions, mean_states[:, n_idx], marker='o', markersize=10,
                color=colors[idx], linewidth=3, label=f'Neuron {n_idx}')

    axE.set_title("E) Emergence of Time-Tuned Neurons", color='#45A29E', pad=15, fontsize=14)
    axE.set_xlabel("Sequence Index", color='#888888')
    axE.set_ylabel("Mean Firing Probability", color='#888888')
    axE.set_xticks(unique_positions)
    axE.legend(facecolor='#0B0C10', edgecolor='#1F2833', labelcolor='white', fontsize=12)

    # General Formatting
    for ax in [axA, axB, axC, axD, axE]:
        ax.set_facecolor('#0B0C10')
        ax.tick_params(colors='#888888')
        for spine in ax.spines.values():
            spine.set_color('#1F2833')

    # Save and Show
    save_path = npz_path_obj.with_name(f"nature_level_proof_n{n}.png")
    plt.savefig(save_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight')
    print(f"\nSaved Nature-level figure to -> {save_path}")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz_file",
                        default="plots/trajectory/states_n8_NE800_seed42_20260221_032647.npz",
                        type=str, help="Absolute or relative path to the .npz trajectory file")
    args = parser.parse_args()
    nature_level_proof(args.npz_file)