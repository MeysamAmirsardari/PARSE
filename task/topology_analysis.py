"""
experiments/topology_analysis.py
================================
Nature-level Topological Analysis of SORN.
Analyzes the structural connectivity matrix (W_EE) functionally sorted by
temporal tuning, extracting eigenvalues, temporal asymmetry, and sub-graphs.
"""

import argparse
import pickle
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from scipy.linalg import eigvals

# Ensure package is in path
_PROJECT = Path(__file__).resolve().parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from sorn.tasks import CountingTask
from sorn.model import SORN

def analyze_topology(ckpt_path: str, n: int):
    ckpt_file = Path(ckpt_path)
    if not ckpt_file.exists():
        print(f"Error: File not found -> {ckpt_path}")
        return

    print(f"Loading SORN Checkpoint from {ckpt_path}...")

    # Use the built-in loader!
    sorn = SORN.from_checkpoint(ckpt_file)

    N_E = sorn.N_E
    N_U = sorn.N_U
    W_EE = sorn.W_EE.copy()

    # =========================================================
    # Step 1: Discover Functional Tuning of Neurons
    # =========================================================
    print(f"Running Task (n={n}) to discover temporal tuning of neurons...")
    task = CountingTask(n=n, N_E=N_E, N_U=N_U, seed=99)
    eval_steps = 5000
    syms, inputs = task.generate_sequence(eval_steps)

    states = np.zeros((eval_steps, N_E))
    sym_letters = np.array([s[0] for s in syms])
    sym_positions = np.array([s[1] for s in syms])
    sym_words = np.array([s[2] for s in syms])

    for i in range(eval_steps):
        states[i] = sorn.forward(inputs[i], plastic=False)

    # Find the preferred 'b' index for each neuron
    b_mask = (sym_letters == 'b') & (sym_words == 'S1')
    X_b = states[b_mask]
    y_b = sym_positions[b_mask].astype(int)
    unique_indices = sorted(np.unique(y_b))
    n_length = len(unique_indices)

    mean_activations = np.zeros((n_length, N_E))
    for i, pos in enumerate(unique_indices):
        mean_activations[i] = X_b[y_b == pos].mean(axis=0)

    # Preferred index is the time step where the neuron fires maximally
    preferred_indices = np.argmax(mean_activations, axis=0)
    tuning_strength = np.max(mean_activations, axis=0) - np.mean(mean_activations, axis=0)

    # Sort neurons: First by their preferred index, then by tuning strength
    active_neurons = np.where(tuning_strength > 0.05)[0]
    sorted_active_neurons = sorted(active_neurons, key=lambda x: (preferred_indices[x], -tuning_strength[x]))

    W_sorted = W_EE[np.ix_(sorted_active_neurons, sorted_active_neurons)]

    # =========================================================
    # Step 2: Temporal Connectivity Profile (Asymmetry)
    # =========================================================
    print("Computing Asymmetric Temporal Connectivity...")
    delta_t_weights = {dt: [] for dt in range(-n_length+1, n_length)}

    for i in active_neurons:
        for j in active_neurons:
            if i != j and W_EE[i, j] > 0:
                dt = preferred_indices[j] - preferred_indices[i]
                delta_t_weights[dt].append(W_EE[i, j])

    dt_keys = sorted(list(delta_t_weights.keys()))
    mean_weights_dt = [np.mean(delta_t_weights[dt]) if len(delta_t_weights[dt])>0 else 0 for dt in dt_keys]

    # =========================================================
    # Step 3: Spectral Analysis (Eigenvalues)
    # =========================================================
    print("Computing Eigenvalue Spectrum...")
    eigenvalues = eigvals(W_EE)

    # =========================================================
    # Step 4: Directed Sub-Graph Topology (NetworkX)
    # =========================================================
    print("Extracting Topological Graph Layout...")
    G = nx.DiGraph()
    threshold = np.percentile(W_sorted[W_sorted > 0], 98)

    for idx_i, orig_i in enumerate(sorted_active_neurons):
        G.add_node(idx_i, pref=preferred_indices[orig_i])
        for idx_j, orig_j in enumerate(sorted_active_neurons):
            w = W_sorted[idx_i, idx_j]
            if w > threshold:
                G.add_edge(idx_i, idx_j, weight=w)

    # =========================================================
    # Aesthetic Plotting
    # =========================================================
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(18, 14), facecolor='#0B0C10')
    fig.suptitle(f"Structural Topology & Synfire Chains (n={n})", color='white', fontsize=22, fontweight='bold')

    gs = fig.add_gridspec(2, 2, wspace=0.3, hspace=0.3)

    # --- Panel A: Functionally Sorted Weight Matrix ---
    axA = fig.add_subplot(gs[0, 0])
    W_vis = np.log1p(W_sorted * 100)
    imA = axA.imshow(W_vis, cmap='inferno', aspect='auto', interpolation='nearest')
    axA.set_title("A) Functionally Sorted $W_{EE}$ Matrix", color='#45A29E', pad=15, fontsize=15)
    axA.set_xlabel("Post-Synaptic Neuron (Sorted by Time)", color='#888888')
    axA.set_ylabel("Pre-Synaptic Neuron (Sorted by Time)", color='#888888')
    cbarA = fig.colorbar(imA, ax=axA, fraction=0.046, pad=0.04)
    cbarA.set_label('Synaptic Weight (log scale)', color='#888888')

    group_boundaries = [0]
    if len(sorted_active_neurons) > 0:
        curr_idx = preferred_indices[sorted_active_neurons[0]]
        for i, orig_idx in enumerate(sorted_active_neurons):
            if preferred_indices[orig_idx] != curr_idx:
                group_boundaries.append(i)
                curr_idx = preferred_indices[orig_idx]

        for b in group_boundaries:
            axA.axhline(b, color='white', alpha=0.3, linestyle='--', linewidth=0.5)
            axA.axvline(b, color='white', alpha=0.3, linestyle='--', linewidth=0.5)

    # --- Panel B: Temporal Connectivity Asymmetry ---
    # FIX 2: Added 'r' before the string to make it a raw string for LaTeX
    axB = fig.add_subplot(gs[0, 1])
    axB.bar(dt_keys, mean_weights_dt, color='#FF0055', alpha=0.85, width=0.6)
    axB.axvline(0, color='white', linestyle='dotted', linewidth=1.5)
    axB.set_title("B) STDP Symmetry Breaking", color='#45A29E', pad=15, fontsize=15)
    axB.set_xlabel(r"Temporal Tuning Difference ($\Delta t = t_{post} - t_{pre}$)", color='#888888')
    axB.set_ylabel("Mean Synaptic Weight", color='#888888')
    axB.annotate("Feedforward\n(Causal)", xy=(2, np.max(mean_weights_dt)*0.8), color='#00FFAA', fontsize=12, fontweight='bold')
    axB.annotate("Recurrent\n(Anti-Causal)", xy=(-n_length//2, np.max(mean_weights_dt)*0.8), color='#888888', fontsize=12)

    # --- Panel C: Eigenspectrum ---
    # FIX 2: Added 'r' before the strings for \lambda
    axC = fig.add_subplot(gs[1, 0])
    axC.scatter(np.real(eigenvalues), np.imag(eigenvalues), color='#00FFAA', s=30, alpha=0.7, edgecolor='none')
    axC.axhline(0, color='#333333', linewidth=1)
    axC.axvline(0, color='#333333', linewidth=1)
    axC.set_title("C) Complex Eigenspectrum of $W_{EE}$", color='#45A29E', pad=15, fontsize=15)
    axC.set_xlabel(r"Real Part ($\lambda$)", color='#888888')
    axC.set_ylabel(r"Imaginary Part ($\lambda$)", color='#888888')

    radius = np.sqrt(N_E * np.var(W_EE))
    circle = plt.Circle((0, 0), radius, color='#1F2833', fill=False, linestyle='dashed', linewidth=2)
    axC.add_patch(circle)

    # --- Panel D: Network Graph Layout ---
    axD = fig.add_subplot(gs[1, 1])
    if len(G.nodes) > 0:
        pos = nx.kamada_kawai_layout(G)
        node_colors = [G.nodes[n]['pref'] for n in G.nodes()]
        edges = G.edges(data=True)
        weights = [e[2]['weight'] * 100 for e in edges]

        nodes = nx.draw_networkx_nodes(G, pos, ax=axD, node_color=node_colors, cmap='cool', node_size=50, edgecolors='white', linewidths=0.5)
        nx.draw_networkx_edges(G, pos, ax=axD, edge_color='#444444', width=weights, arrowsize=8, arrowstyle='->', connectionstyle='arc3,rad=0.1')
        cbarD = fig.colorbar(nodes, ax=axD, fraction=0.046, pad=0.04)
        cbarD.set_label('Preferred Sequence Index', color='#888888')

    axD.set_title("D) Core Network Graph (Top 2% Synapses)", color='#45A29E', pad=15, fontsize=15)
    axD.axis('off')

    for ax in [axA, axB, axC]:
        ax.set_facecolor('#0B0C10')
        ax.tick_params(colors='#888888')
        for spine in ax.spines.values():
            spine.set_color('#1F2833')

    plt.tight_layout()
    save_path = ckpt_file.with_name(f"topology_analysis_n{n}.png")
    plt.savefig(save_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight')
    print(f"\nSaved Nature-level topology figure to -> {save_path}")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt_file", type=str, help="Path to the .pkl SORN checkpoint")
    parser.add_argument("--n", type=int, default=8, help="Counting task difficulty (n)")
    args = parser.parse_args()
    analyze_topology(args.ckpt_file, args.n)