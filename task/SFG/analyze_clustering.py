"""
task/SFG/analyze_clustering.py
==============================
Topological Graph Analysis of Temporal Binding.

Reads the saved synaptic weight matrices (Baseline vs Peak) and computes
the Weighted Clustering Coefficient to prove that coherent stimulus features
cause the network to self-organize into highly interconnected sub-graphs (Cliques).
"""

import argparse
from pathlib import Path
import numpy as np
import networkx as nx

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_graph_from_matrix(W: np.ndarray, nodes: np.ndarray, threshold: float = 0.0) -> nx.DiGraph:
    """
    Extracts a directed sub-graph for a specific set of neurons.
    Only includes synapses stronger than the threshold.
    """
    G = nx.DiGraph()
    sub_W = W[np.ix_(nodes, nodes)]

    # Add nodes
    for i in range(len(nodes)):
        G.add_node(i)

    # Add edges
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j and sub_W[i, j] > threshold:
                G.add_edge(i, j, weight=sub_W[i, j])
    return G


def run_topology_analysis(npz_path: str):
    file_path = Path(npz_path)
    if not file_path.exists():
        print(f"Error: Could not find {file_path}")
        return

    print(f"Loading computation backup from {file_path}...")
    data = np.load(file_path)

    W_base = data["W_baseline"]
    W_peak = data["W_peak"]
    fig_neurons = data["fig_neurons"]
    bg_neurons = data["bg_neurons"]

    print(f"Analyzing Topology for {len(fig_neurons)} Figure neurons and {len(bg_neurons)} Background neurons...")

    # =====================================================================
    # 1. Compute Clustering Coefficients
    # =====================================================================
    print("Computing Weighted Clustering Coefficients...")

    # Threshold to ignore very weak connections and focus on the core topology
    threshold_val = np.percentile(W_base[W_base > 0], 50)

    # Build graphs
    G_fig_base = build_graph_from_matrix(W_base, fig_neurons, threshold_val)
    G_fig_peak = build_graph_from_matrix(W_peak, fig_neurons, threshold_val)

    G_bg_base = build_graph_from_matrix(W_base, bg_neurons, threshold_val)
    G_bg_peak = build_graph_from_matrix(W_peak, bg_neurons, threshold_val)

    # Calculate average clustering (Weighted)
    cc_fig_base = nx.average_clustering(G_fig_base, weight='weight')
    cc_fig_peak = nx.average_clustering(G_fig_peak, weight='weight')

    cc_bg_base = nx.average_clustering(G_bg_base, weight='weight')
    cc_bg_peak = nx.average_clustering(G_bg_peak, weight='weight')

    print(
        f"  Figure     CC: {cc_fig_base:.4f} -> {cc_fig_peak:.4f} (+{(cc_fig_peak - cc_fig_base) / cc_fig_base * 100:.1f}%)")
    print(
        f"  Background CC: {cc_bg_base:.4f} -> {cc_bg_peak:.4f} (+{(cc_bg_peak - cc_bg_base) / max(cc_bg_base, 1e-9) * 100:.1f}%)")

    # =====================================================================
    # 2. Aesthetic Professional Visualization
    # =====================================================================
    print("Rendering topology figure...")
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(16, 6), facecolor="#0B0C10")
    fig.suptitle("Topological Segregation: Emergence of a Neural Clique", color="white", fontsize=18, fontweight="bold",
                 y=1.02)

    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1], wspace=0.3)

    # --- Panel A: Clustering Coefficient Bar Chart ---
    axA = fig.add_subplot(gs[0])
    labels = ['Before Figure\n(Baseline)', 'End of Figure\n(Bound State)']
    x = np.arange(len(labels))
    width = 0.35

    axA.bar(x - width / 2, [cc_fig_base, cc_fig_peak], width, color='#00FFAA', label='Figure Assembly',
            edgecolor='white', linewidth=1.5)
    axA.bar(x + width / 2, [cc_bg_base, cc_bg_peak], width, color='#0088FF', alpha=0.6, label='Background Assembly')

    axA.set_title("A) Weighted Clustering Coefficient ($C_w$)", color="#45A29E", pad=15, fontsize=14)
    axA.set_ylabel("Network Clustering Coefficient", color="#888888")
    axA.set_xticks(x)
    axA.set_xticklabels(labels, color="white", fontsize=11)
    axA.legend(facecolor="#0B0C10", edgecolor="#1F2833", labelcolor="white")

    # Annotate the dramatic increase
    percent_increase = (cc_fig_peak - cc_fig_base) / cc_fig_base * 100
    axA.annotate(f"+{percent_increase:.1f}% Clique Formation!",
                 xy=(1 - width / 2, cc_fig_peak),
                 xytext=(1 - width / 2, cc_fig_peak * 1.15),
                 ha='center', color='#FF0055', fontweight='bold',
                 arrowprops=dict(facecolor='#FF0055', arrowstyle='->', lw=2))

    # --- Panel B & C Graph Layout Prep ---
    # Use Kamada-Kawai layout for an aesthetic physical topology representation
    # We use the peak graph's layout for BOTH so the nodes don't randomly jump around
    pos = nx.kamada_kawai_layout(G_fig_peak)

    def draw_graph(G, ax, title, color):
        edges = G.edges(data=True)
        # Scale weights for edge thickness
        weights = [e[2]['weight'] * 50 for e in edges]

        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=color, node_size=60, edgecolors='white', linewidths=0.5)
        nx.draw_networkx_edges(G, pos, ax=ax, width=weights, edge_color='white', alpha=0.3, arrowsize=5)
        ax.set_title(title, color="#45A29E", pad=15, fontsize=14)
        ax.axis('off')

    # --- Panel B: Graph Before ---
    axB = fig.add_subplot(gs[1])
    draw_graph(G_fig_base, axB, "B) Topology Before Figure", "#222222")

    # --- Panel C: Graph After ---
    axC = fig.add_subplot(gs[2])
    draw_graph(G_fig_peak, axC, "C) Topology End of Figure", "#00FFAA")

    # Formatting
    axA.set_facecolor("#0B0C10")
    for spine in axA.spines.values():
        spine.set_color("#1F2833")

    save_path = file_path.parent / "sfg_clustering_topology.png"
    plt.savefig(save_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"\n✓ Saved Topology Analysis to -> {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=str, default="plots/SFG/sfg_computations_backup.npz",
                        help="Path to the backup file")
    args = parser.parse_args()

    run_topology_analysis(args.npz)