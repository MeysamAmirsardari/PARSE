"""
sorn.visualization_g — Cinematic animation of reservoir state-space trajectories.
==================================================================================

A production-quality engine that reduces high-dimensional SORN population
activity (T × N_E binary vectors) into a 3-D embedding via PCA or UMAP,
then renders an animated GIF with a deep dark-neon aesthetic.

Visual language
---------------
* **Fixed camera bounds** — axes limits are locked globally so the view
  never jumps between frames.
* **Slow cinematic pan** — the camera azimuth rotates gently over time.
* **Exponential-fade comet trails** — the last *k* time-steps are drawn
  with squared alpha decay, giving a natural phosphorescent wake.
* **Bright comet head** — a white-ringed marker at the leading edge.
* **Faint filament** — a thin white line connects the trail for continuity.

File-saving policy
------------------
All save methods use :func:`sorn.plotting.unique_path` so that re-runs
never overwrite previous outputs.  E.g. ``plots/sorn_dynamics.gif`` on
the second run becomes ``plots/sorn_dynamics_20260221_153012.gif``.

Usage
-----
::

    from sorn.visualization_g import DynamicsVisualizer, VisConfig

    viz = DynamicsVisualizer(
        states=states_array,       # (T, N_E) float64
        labels=label_strings,      # length-T list of str
        config=VisConfig(method="umap", trail_length=50),
    )
    viz.render_gif("plots/sorn_dynamics.gif")

Dependencies: numpy, matplotlib (with PillowWriter), scikit-learn.
Optional: ``umap-learn`` for non-linear embedding (graceful PCA fallback).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import to_rgba

from .plotting import unique_path

try:
    import umap  # type: ignore[import-untyped]
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

from sklearn.decomposition import PCA


# ──────────────────────────────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────────────────────────────

# Vibrant neon palette designed for #0B0C10 backgrounds.
_NEON_PALETTE: List[str] = [
    "#FF0055",  # Neon Pink      — 'a'
    "#00FFAA",  # Cyber Green    — 'b'
    "#0088FF",  # Electric Blue  — 'c'
    "#FFFF00",  # Laser Yellow   — 'd'
    "#B200FF",  # Deep Purple    — 'e'
    "#FF8800",  # Neon Orange    — 'f'
    "#00FFFF",  # Cyan
    "#FFFFFF",  # Pure White
]


@dataclass
class VisConfig:
    """All rendering knobs for the cinematic dynamics visualiser.

    Attributes
    ----------
    method : str
        Dimensionality-reduction backend: ``"pca"`` or ``"umap"``.
    n_components : int
        Target dimensionality (keep at 3 for the cinematic 3-D effect).
    trail_length : int
        Number of past time-steps rendered as the fading comet wake.
    fps : int
        Frames per second in the output GIF.
    dpi : int
        Dots per inch for each frame.
    title : str
        Title string rendered above the axes.
    show_grid : bool
        Draw faint 3-D grid lines.
    palette : list[str] | None
        Override colour palette.  ``None`` → built-in neon set.
    umap_n_neighbors : int
        UMAP hyper-parameter (only used when method="umap").
    umap_min_dist : float
        UMAP hyper-parameter (only used when method="umap").
    camera_elev : float
        Fixed camera elevation angle (degrees).
    camera_rotation_speed : float
        Azimuth degrees per frame for the cinematic pan.
    """

    method: str = "pca"
    n_components: int = 3
    trail_length: int = 50
    fps: int = 20
    dpi: int = 150
    title: str = "Reservoir State Dynamics"
    show_grid: bool = True
    palette: Optional[List[str]] = None
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    camera_elev: float = 20.0
    camera_rotation_speed: float = 0.2


# ──────────────────────────────────────────────────────────────────────
#  Core visualiser
# ──────────────────────────────────────────────────────────────────────

class DynamicsVisualizer:
    """Render cinematic animated GIFs of SORN population trajectories.

    Parameters
    ----------
    states : ndarray, shape (T, N_E)
        Binary reservoir states (or pseudo-states) collected at each step.
    labels : sequence of str, length T
        Human-readable label for each time-step (e.g. ``"a"``, ``"b"``).
        Used to assign colour and for the legend.
    config : VisConfig
        Rendering parameters.
    """

    _BG_COLOR = "#0B0C10"

    def __init__(
        self,
        states: NDArray[np.float64],
        labels: Sequence[str],
        config: Optional[VisConfig] = None,
    ) -> None:
        if states.ndim != 2:
            raise ValueError(f"states must be 2-D (T, N_E), got shape {states.shape}")
        if len(labels) != states.shape[0]:
            raise ValueError(
                f"labels length ({len(labels)}) ≠ states rows ({states.shape[0]})"
            )

        self.cfg = config or VisConfig()
        self._raw_states = states
        self._labels = np.array(list(labels))
        self._T = states.shape[0]

        # Build colour mapping
        self._unique_labels = sorted(set(labels))
        palette = self.cfg.palette or _NEON_PALETTE
        self._cmap: Dict[str, tuple] = {
            lbl: to_rgba(palette[i % len(palette)])
            for i, lbl in enumerate(self._unique_labels)
        }

        # Lazy embedding (computed once, reused)
        self._embedding: Optional[NDArray[np.float64]] = None

    # ── Embedding ────────────────────────────────────────────

    def _compute_embedding(self) -> NDArray[np.float64]:
        """Reduce states to low-D using the configured method."""
        print(f"  [Visualizer] Computing {self.cfg.method.upper()} embedding "
              f"({self._T} × {self._raw_states.shape[1]}) → {self.cfg.n_components}D ...")

        method = self.cfg.method.lower().strip()

        if method == "umap":
            if not HAS_UMAP:
                warnings.warn(
                    "umap-learn not installed — falling back to PCA.  "
                    "Install with:  pip install umap-learn",
                    stacklevel=2,
                )
                reducer = PCA(n_components=self.cfg.n_components)
            else:
                reducer = umap.UMAP(
                    n_components=self.cfg.n_components,
                    metric="euclidean",
                    min_dist=self.cfg.umap_min_dist,
                    n_neighbors=self.cfg.umap_n_neighbors,
                    random_state=42,
                )
        elif method == "pca":
            reducer = PCA(n_components=self.cfg.n_components)
        else:
            raise ValueError(
                f"Unknown method '{method}'. Choose 'pca' or 'umap'."
            )

        emb = reducer.fit_transform(self._raw_states).astype(np.float64)
        print(f"  [Visualizer] Embedding complete.")
        return emb

    @property
    def embedding(self) -> NDArray[np.float64]:
        """Lazily computed low-D embedding (T × n_components)."""
        if self._embedding is None:
            self._embedding = self._compute_embedding()
        return self._embedding

    # ── Axis bounds (global, fixed) ──────────────────────────

    def _global_bounds(self) -> tuple:
        """Pre-compute fixed axis limits with 10 % margin."""
        emb = self.embedding
        emb_min = emb.min(axis=0)
        emb_max = emb.max(axis=0)
        margin = (emb_max - emb_min) * 0.1 + 1e-6
        return (
            emb_min[0] - margin[0], emb_max[0] + margin[0],
            emb_min[1] - margin[1], emb_max[1] + margin[1],
            emb_min[2] - margin[2], emb_max[2] + margin[2],
        )

    # ── Dark-neon axis styling ───────────────────────────────

    def _style_3d_axes(self, ax: plt.Axes, bounds: tuple) -> None:
        """Apply the dark-neon theme and lock camera bounds."""
        xmin, xmax, ymin, ymax, zmin, zmax = bounds

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_zlim(zmin, zmax)

        ax.set_facecolor(self._BG_COLOR)

        # Transparent 3-D panes
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.set_pane_color((0.0, 0.0, 0.0, 0.0))
            pane.line.set_color((1.0, 1.0, 1.0, 0.0))

        # Faint grid
        if self.cfg.show_grid:
            ax.grid(True, color="#1F2833", linestyle=":", linewidth=0.5, alpha=0.5)
        else:
            ax.grid(False)

        ax.tick_params(colors="#45A29E", labelsize=7, pad=0)

        tag = self.cfg.method.upper()
        ax.set_xlabel(f"{tag} 1", color="#45A29E", labelpad=0)
        ax.set_ylabel(f"{tag} 2", color="#45A29E", labelpad=0)
        ax.set_zlabel(f"{tag} 3", color="#45A29E", labelpad=0)

    # ── Legend (shared across static / animated) ─────────────

    def _make_legend_handles(self) -> list:
        return [
            plt.Line2D(
                [0], [0], marker="o", color="w",
                markerfacecolor=self._cmap[l][:3],
                markersize=8, linestyle="None", label=l,
            )
            for l in self._unique_labels
        ]

    # ── Static poster frame ──────────────────────────────────

    def plot_static(self, save_path: str | Path) -> Path:
        """Render a single high-resolution poster of the full trajectory.

        Parameters
        ----------
        save_path : path-like
            Destination file.  Auto-timestamped if it already exists.

        Returns
        -------
        Path
            Resolved path to the saved file.
        """
        save_path = unique_path(Path(save_path))
        save_path.parent.mkdir(parents=True, exist_ok=True)

        emb = self.embedding
        bounds = self._global_bounds()
        rgba_colors = np.array([self._cmap[l] for l in self._labels])

        plt.style.use("dark_background")
        fig = plt.figure(figsize=(10, 8), facecolor=self._BG_COLOR, edgecolor="none")
        ax = fig.add_subplot(111, projection="3d")

        self._style_3d_axes(ax, bounds)
        ax.view_init(elev=self.cfg.camera_elev, azim=45)

        # Faint connecting filament
        ax.plot(
            emb[:, 0], emb[:, 1], emb[:, 2],
            color="white", alpha=0.15, linewidth=0.5,
        )
        # Scatter points
        ax.scatter(
            emb[:, 0], emb[:, 1], emb[:, 2],
            c=rgba_colors, s=20, alpha=0.7, edgecolors="none", depthshade=True,
        )

        fig.legend(
            handles=self._make_legend_handles(), loc="upper right",
            facecolor=self._BG_COLOR, edgecolor="#45A29E", labelcolor="white",
        )
        fig.suptitle(
            f"{self.cfg.title} (Complete Trajectory)",
            color="white", fontsize=16, fontweight="bold", y=0.95,
        )

        fig.savefig(
            str(save_path), dpi=self.cfg.dpi,
            bbox_inches="tight", facecolor=fig.get_facecolor(),
        )
        plt.close(fig)
        print(f"  [Visualizer] Static poster → {save_path}")
        return save_path.resolve()

    # ── Animated GIF ─────────────────────────────────────────

    def render_gif(self, save_path: str | Path, progress: bool = True) -> Path:
        """Render the full animated trajectory as a GIF.

        Parameters
        ----------
        save_path : path-like
            Destination file.  Auto-timestamped if it already exists.
        progress : bool
            Print progress every 25 % of frames.

        Returns
        -------
        Path
            Resolved path to the saved GIF.
        """
        save_path = unique_path(Path(save_path))
        save_path.parent.mkdir(parents=True, exist_ok=True)

        emb = self.embedding
        T = self._T
        bounds = self._global_bounds()
        trail = self.cfg.trail_length

        # ── Figure setup ─────────────────────────────────────
        plt.style.use("dark_background")
        fig = plt.figure(figsize=(10, 8), facecolor=self._BG_COLOR, edgecolor="none")
        ax = fig.add_subplot(111, projection="3d")

        fig.legend(
            handles=self._make_legend_handles(), loc="upper right",
            facecolor=self._BG_COLOR, edgecolor="#45A29E", labelcolor="white",
        )
        fig.suptitle(
            self.cfg.title, color="white", fontsize=16, fontweight="bold", y=0.95,
        )

        milestones = {int(T * f) for f in (0.25, 0.50, 0.75, 1.0)}

        print(f"  [Visualizer] Rendering {T} frames @ {self.cfg.fps} fps → {save_path}")

        # ── Frame update ─────────────────────────────────────
        def _update(frame: int):
            ax.clear()
            self._style_3d_axes(ax, bounds)

            # Slow cinematic camera rotation
            ax.view_init(
                elev=self.cfg.camera_elev,
                azim=frame * self.cfg.camera_rotation_speed,
            )

            # Trail window
            start = max(0, frame - trail)
            pts = emb[start: frame + 1]
            lbls = self._labels[start: frame + 1]
            n = len(pts)
            if n == 0:
                return (ax,)

            # Exponential alpha fade (squared for natural phosphorescence)
            fade = np.linspace(0.01, 1.0, n) ** 2

            # Build RGBA per point
            rgba = np.zeros((n, 4))
            for i in range(n):
                base = self._cmap[lbls[i]]
                rgba[i] = (base[0], base[1], base[2], fade[i])

            # Sizes: tail small → head large
            sizes = np.linspace(10, 60, n)

            # 1. Faint connecting filament
            if n > 1:
                ax.plot(
                    pts[:, 0], pts[:, 1], pts[:, 2],
                    color="white", alpha=0.15, linewidth=1.0,
                )

            # 2. Comet tail
            ax.scatter(
                pts[:, 0], pts[:, 1], pts[:, 2],
                c=rgba, s=sizes, edgecolors="none", depthshade=False,
            )

            # 3. Comet head (bright core with white ring)
            head_pos = pts[-1:]
            head_rgba = rgba[-1:].copy()
            head_rgba[0, 3] = 1.0
            ax.scatter(
                head_pos[:, 0], head_pos[:, 1], head_pos[:, 2],
                c=head_rgba, s=120, edgecolors="white",
                linewidths=1.5, depthshade=False,
            )

            if progress and frame in milestones:
                pct = int(100 * (frame + 1) / T)
                print(f"  [Rendering] {pct:>3d}% — frame {frame + 1}/{T}")

            return (ax,)

        # ── Build and save ───────────────────────────────────
        ani = animation.FuncAnimation(fig, _update, frames=T, blit=False)
        writer = animation.PillowWriter(fps=self.cfg.fps)
        ani.save(str(save_path), writer=writer, dpi=self.cfg.dpi)
        plt.close(fig)

        size_mb = save_path.stat().st_size / (1024 * 1024)
        print(f"  [Visualizer] GIF saved → {save_path}  ({size_mb:.1f} MB)")
        return save_path.resolve()