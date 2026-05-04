#!/usr/bin/env python3
"""
run_experiment.py — Full SORN replication of Lazar et al. (2009).
=================================================================

Demonstrates the refactored package API:

    1. Single counting-task experiment (n=8) with PopulationMonitor
       → network backup saved after plasticity for later analysis
    2. Post-hoc network analysis plots
    3. Scaling sweep across task difficulties (Figure 2A replication)

All outputs are written to ``./results/``.  Figures and CSVs are
timestamped automatically so re-runs never overwrite previous results.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path

# ── Import from the sorn package ──
from sorn import (
    SornParams,
    ExperimentConfig,
    SORN,
    CountingTask,
    Experiment,
    PopulationMonitor,
    plot_network_analysis,
    plot_scaling_comparison,
    unique_path,
)


def main() -> None:
    np.random.seed(42)

    # Output directory
    out = Path("results")
    out.mkdir(exist_ok=True)

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  SORN — Self-Organizing Recurrent Neural Network            ║")
    print("║  Replication of Lazar, Pipa & Triesch (2009)                ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    # ──────────────────────────────────────────────────────────
    #  1.  Main experiment: n=8, N_E=200
    #      → backup_dir saves a .pkl checkpoint after plasticity
    # ──────────────────────────────────────────────────────────

    params = SornParams(N_E=200, seed=42)
    config = ExperimentConfig(
        plasticity_steps=50_000,
        train_steps=5_000,
        test_steps=5_000,
        monitor_interval=100,   # record every 100 steps
        verbose=True,
        seed=42,
        backup_dir=out / "checkpoints",   # ← NEW: saves network backup
    )

    exp = Experiment(
        task_cls=CountingTask,
        task_kwargs={"n": 8},
        sorn_params=params,
        config=config,
    )
    result = exp.run()

    # Show where the checkpoint was saved
    if result.checkpoint_path is not None:
        print(f"\n  ✓ Network checkpoint: {result.checkpoint_path}")
        print(f"    Load it later with:  SORN.from_checkpoint('{result.checkpoint_path}')")

    # ──────────────────────────────────────────────────────────
    #  2.  Population Monitor — export & plot
    # ──────────────────────────────────────────────────────────

    print("\n[Monitor] Generating population-dynamics summary…")
    monitor = result.monitor
    assert monitor is not None
    print(f"  Recorded {monitor.n_recordings} snapshots during plasticity.")

    # Save the time-series to CSV (via pandas if available)
    try:
        df = monitor.to_dataframe()
        csv_path = unique_path(out / "monitor_timeseries.csv")
        df.to_csv(csv_path, index=False)
        print(f"  Saved monitor CSV → {csv_path}")
    except ImportError:
        print("  (pandas not installed — skipping CSV export)")

    # Plot the 6-panel summary (auto-timestamped if file exists)
    monitor.plot_summary(save_path=out / "monitor_summary.png")

    # ──────────────────────────────────────────────────────────
    #  3.  Post-hoc network analysis plots
    # ──────────────────────────────────────────────────────────

    print("\n[Plots] Generating network-analysis figure…")
    sorn = result.sorn_model
    assert sorn is not None
    task_viz = CountingTask(n=8, N_E=200, N_U=params.n_input, seed=99)
    plot_network_analysis(
        sorn, task_viz, n_steps=2000,
        save_path=out / "network_analysis.png",
    )

    # ──────────────────────────────────────────────────────────
    #  4.  Scaling sweep: vary n (Figure 2A replication)
    # ──────────────────────────────────────────────────────────

    print(f"\n{'='*65}")
    print("  Scaling sweep: varying task difficulty n")
    print("  (Replicating Figure 2A of the paper)")
    print(f"{'='*65}")

    n_values = [4, 6, 8, 10, 12, 14]
    sorn_perfs = []
    static_perfs = []

    for n_val in n_values:
        exp_n = Experiment(
            task_cls=CountingTask,
            task_kwargs={"n": n_val},
            sorn_params=SornParams(N_E=200, seed=42 + n_val),
            config=ExperimentConfig(
                plasticity_steps=50_000,
                train_steps=5_000,
                test_steps=5_000,
                verbose=False,
                monitor_interval=0,  # skip monitoring for speed
                seed=42 + n_val,
                backup_dir=out / "checkpoints",  # ← backups for each n
            ),
        )
        res_n = exp_n.run()
        sorn_perfs.append(res_n.sorn_norm_perf)
        static_perfs.append(res_n.static_norm_perf)
        print(
            f"  n={n_val:>2}  │  SORN = {res_n.sorn_norm_perf:.4f}  "
            f"│  Static = {res_n.static_norm_perf:.4f}"
        )

    plot_scaling_comparison(
        n_values, sorn_perfs, static_perfs,
        save_path=out / "scaling_fig2a.png",
    )

    # ──────────────────────────────────────────────────────────
    #  Done
    # ──────────────────────────────────────────────────────────

    print(f"\n✓ All experiments complete.  Results in ./{out}/")


if __name__ == "__main__":
    main()