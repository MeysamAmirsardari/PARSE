#!/usr/bin/env python3
"""
experiments/counting_task_dynamic.py
====================================

Train a SORN on the counting task, save a full network backup for later
analysis, record the state-space trajectory, and render an animated GIF.

Outputs (all auto-timestamped so re-runs never overwrite)
---------------------------------------------------------
1. ``checkpoints/sorn_n{n}_NE{n_e}_{timestamp}.pkl``
       Full network checkpoint (weights, thresholds, state, params).
       Reload with ``SORN.from_checkpoint(path)``.

2. ``trajectory/states_n{n}_NE{n_e}_{timestamp}.npz``
       Recorded trajectory for offline analysis.  Contains:
       - ``states``  : (T, N_E)  pseudo-state matrix
       - ``labels``  : (T,)      base-letter label per step
       - ``symbols`` : (T, 3)    full (letter, position, word) tuples

3. ``sorn_dynamics.gif``   — animated state-space trajectory
4. ``sorn_static_poster.png`` — high-res single-frame poster

Usage
-----
::

    python experiments/counting_task_dynamic.py                    # defaults
    python experiments/counting_task_dynamic.py --n 12 --n_e 500  # harder / larger
    python experiments/counting_task_dynamic.py --method umap      # UMAP embedding
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# ── Ensure the package root is on sys.path ─────────────────────────
_PROJECT = Path(__file__).resolve().parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from sorn.config import SornParams
from sorn.model import SORN
from sorn.tasks import CountingTask
from sorn.plotting import unique_path
from sorn.visualization_g import DynamicsVisualizer, VisConfig


# ──────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────

def _symbol_label(info: tuple, task: CountingTask) -> str:
    """Turn a CountingTask info-tuple into a short, human-readable string.

    Returns e.g. ``'a'``, ``'b3'``, ``'c'``, ``'d5'``, ``'e'``, ``'f'``.
    """
    ch, pos, wn = info
    if ch in ("b", "d") and task.n > 1:
        return f"{ch}{pos}"
    return ch


def _letter_base(info: tuple) -> str:
    """Return just the base letter (for colour grouping)."""
    return info[0]


# ──────────────────────────────────────────────────────────────────────
#  Main experiment
# ──────────────────────────────────────────────────────────────────────

def run(
    n: int = 8,
    n_e: int = 2000,
    plasticity_steps: int = 100_000,
    vis_steps: int = 500,
    trail: int = 50,
    fps: int = 15,
    method: str = "umap",
    seed: int = 42,
    out_dir: str = "plots",
) -> Path:
    """Full pipeline: train -> backup -> collect -> save trajectory -> render.

    Parameters
    ----------
    n : int
        Counting-task difficulty.
    n_e : int
        Number of excitatory neurons.
    plasticity_steps : int
        Self-organisation phase length.
    vis_steps : int
        Number of steps to record for the GIF.
    trail : int
        Fading-wake length in the animation.
    fps : int
        GIF frame rate.
    method : str
        ``"pca"`` or ``"umap"``.
    seed : int
        Random seed.
    out_dir : str
        Base directory for all outputs.

    Returns
    -------
    gif_path : Path
        Path to the saved GIF.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    n_u = max(1, int(0.05 * n_e))

    # ── 1.  Build SORN and run plasticity phase ──────────────
    print(f"\n{'='*65}")
    print(f"  Counting Task Dynamics Visualiser")
    print(f"  N_E={n_e}  n={n}  N_U={n_u}  method={method.upper()}")
    print(f"{'='*65}")

    params = SornParams(N_E=n_e, N_U=n_u, seed=seed)
    sorn = SORN(params)

    task_pl = CountingTask(n=n, N_E=n_e, N_U=n_u, seed=seed + 1)
    syms_pl, inp_pl = task_pl.generate_sequence(plasticity_steps)

    print(f"\n[1/4] Plasticity phase ({plasticity_steps:,} steps) ...")
    for i in range(plasticity_steps):
        sorn.forward(inp_pl[i], plastic=True)
        if (i + 1) % 10_000 == 0:
            r = float(sorn.x.mean())
            ws = sorn.weight_stats()
            print(f"      t = {i+1:>7,}   rate = {r:.4f}  "
                  f"W_mean = {ws['mean']:.4f}  synapses = {ws['n_synapses']:.0f}")

    # ── 2.  Save network backup ──────────────────────────────
    print(f"\n[2/4] Saving network checkpoint ...")
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"sorn_n{n}_NE{n_e}_seed{seed}_{ts}.pkl"
    ckpt_path = sorn.save_checkpoint(ckpt_dir / ckpt_name)
    print(f"       Reload later:  SORN.from_checkpoint('{ckpt_path}')")

    # ── 3.  Collect reservoir states (plasticity frozen) ─────
    print(f"\n[3/4] Collecting {vis_steps} pseudo-states (plasticity OFF) ...")
    task_vis = CountingTask(n=n, N_E=n_e, N_U=n_u, seed=seed + 99)
    syms_vis, inp_vis = task_vis.generate_sequence(vis_steps)

    states = np.zeros((vis_steps, n_e), dtype=np.float64)
    colour_labels: list[str] = []
    detail_labels: list[str] = []

    for i in range(vis_steps):
        ps = sorn.forward(inp_vis[i], plastic=False)
        states[i] = ps
        colour_labels.append(_letter_base(syms_vis[i]))
        detail_labels.append(_symbol_label(syms_vis[i], task_vis))

    # Save trajectory for offline analysis
    traj_dir = out / "trajectory"
    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_name = f"states_n{n}_NE{n_e}_seed{seed}_{ts}.npz"
    traj_path = traj_dir / traj_name
    sym_letters = np.array([s[0] for s in syms_vis])
    sym_positions = np.array([s[1] for s in syms_vis])
    sym_words = np.array([s[2] for s in syms_vis])
    np.savez_compressed(
        traj_path,
        states=states,
        labels=np.array(colour_labels),
        detail_labels=np.array(detail_labels),
        sym_letters=sym_letters,
        sym_positions=sym_positions,
        sym_words=sym_words,
        n=n, n_e=n_e, seed=seed,
        plasticity_steps=plasticity_steps,
    )
    size_kb = traj_path.stat().st_size / 1024
    print(f"  [Trajectory] Saved -> {traj_path}  ({size_kb:.0f} KB)")
    print(f"       Reload:  data = np.load('{traj_path}')")

    # ── 4.  Render GIF ───────────────────────────────────────
    print(f"\n[4/4] Rendering animated GIF ...")
    cfg = VisConfig(
        method=method,
        n_components=3,
        trail_length=trail,
        fps=fps,
        dpi=120,
        title=f"SORN Counting-Task Dynamics  (n = {n}, N_E = {n_e})",
    )

    viz = DynamicsVisualizer(states=states, labels=colour_labels, config=cfg)

    gif_path = unique_path(out / "sorn_dynamics.gif")
    viz.render_gif(gif_path)

    poster_path = unique_path(out / "sorn_static_poster.png")
    viz.plot_static(poster_path)

    # ── Summary ──────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  Done!  Checkpoint -> {ckpt_path}")
    print(f"         Trajectory -> {traj_path}")
    print(f"         GIF        -> {gif_path}")
    print(f"         Poster     -> {poster_path}")
    print(f"{'='*65}\n")

    return gif_path


# ──────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────

def _cli() -> None:
    ap = argparse.ArgumentParser(
        description="SORN counting-task dynamics: backup + trajectory + GIF"
    )
    ap.add_argument("--n", type=int, default=8, help="Counting-task n")
    ap.add_argument("--n_e", type=int, default=800, help="# excitatory neurons")
    ap.add_argument("--plasticity", type=int, default=100_000, help="Plasticity steps")
    ap.add_argument("--vis_steps", type=int, default=500, help="Steps to visualise")
    ap.add_argument("--trail", type=int, default=50, help="Trail length")
    ap.add_argument("--fps", type=int, default=15, help="GIF FPS")
    ap.add_argument("--method", type=str, default="umap", help="pca or umap")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--out", type=str, default="plots", help="Output directory")
    args = ap.parse_args()

    run(
        n=args.n, n_e=args.n_e,
        plasticity_steps=args.plasticity,
        vis_steps=args.vis_steps,
        trail=args.trail, fps=args.fps,
        method=args.method, seed=args.seed,
        out_dir=args.out,
    )


if __name__ == "__main__":
    _cli()