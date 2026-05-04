"""
sorn.visualization — Artistic animation of reservoir state-space trajectories.
================================================================================

Provides :class:`DynamicsVisualizer`, a self-contained engine that reduces
high-dimensional SORN population activity (T × N_E binary vectors) into a
3-D embedding via PCA or UMAP, then renders a publication-quality animated
GIF showing how the network's internal representation evolves over time.

Visual language
---------------
* **Dark background** — emphasises the glowing trajectory.
* **Colour** — each input symbol/state maps to a distinct hue so that
  cluster separation is immediately visible.
* **Trailing wake** — the last *k* time-steps are drawn with fading
  transparency, conveying velocity and direction at a glance.
* **Glow** — two overlaid scatter layers (broad/transparent + narrow/bright)
  simulate a neon-bloom effect.

Usage
-----
::

    from sorn.visualization import DynamicsVisualizer, VisConfig

    viz = DynamicsVisualizer(
        states=states_array,       # (T, N_E) float64
        labels=label_strings,      # length-T list of str
        config=VisConfig(method="pca", trail_length=40),
    )
    viz.render_gif("plots/sorn_dynamics.gif")

Dependencies: numpy, matplotlib (with PillowWriter), scikit-learn.
Optional: ``umap-learn`` for non-linear embedding.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from numpy.typing import NDArray

matplotlib.use("Agg")


# ──────────────────────────────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────────────────────────────

# A curated neon palette designed for dark backgrounds.
# Order: a, b, c, d, e, f, then overflow colours for other tasks.
_DEFAULT_PALETTE: List[str] = [
    "#00F0FF",  # cyan          — 'a'  (S1 start)
    "#7B61FF",  # violet        — 'b'  (S1 repeat)
    "#FF3CAC",  # hot-pink      — 'c'  (S1 end)
    "#FFD93D",  # gold          — 'd'  (S2 repeat)
    "#39FF14",  # neon-green    — 'e'  (S2 start)
    "#FF6F3C",  # tangerine     — 'f'  (S2 end)
    "#A8DADC",  # powder-blue
    "#FF85A1",  # salmon
    "#FFC857",  # marigold
    "#B5EAD7",  # mint
]


@dataclass
class VisConfig:
    """All rendering knobs for the dynamics visualiser.

    Attributes
    ----------
    method : str
        Dimensionality-reduction backend: ``"pca"`` or ``"umap"``.
    n_components : int
        Target embedding dimensionality (2 or 3).
    trail_length : int
        Number of past time-steps rendered as the fading "wake".
    fps : int
        Frames per second in the output GIF.
    dpi : int
        Dots per inch for each frame.
    fig_size : tuple[float, float]
        Figure size in inches (width, height).
    glow_radius : float
        Size (in scatter-point units) of the outer "bloom" layer.
    marker_size : float
        Size of the bright inner marker.
    bg_color : str
        Background colour string.
    title : str
        Title string rendered above the axes.
    palette : list[str] | None
        Override colour palette.  ``None`` → use the built-in neon set.
    umap_n_neighbors : int
        UMAP hyper-parameter (only used when method="umap").
    umap_min_dist : float
        UMAP hyper-parameter (only used when method="umap").
    show_grid : bool
        Draw faint grid lines on the axes.
    label_fontsize : int
        Axis-label font size.
    """

    method: str = "pca"
    n_components: int = 3
    trail_length: int = 40
    fps: int = 20
    dpi: int = 100
    fig_size: Tuple[float, float] = (10, 8)
    glow_radius: float = 220.0
    marker_size: float = 50.0
    bg_color: str = "#0D0D0D"
    title: str = "SORN State-Space Dynamics"
    palette: Optional[List[str]] = None
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    show_grid: bool = True
    label_fontsize: int = 11


# ──────────────────────────────────────────────────────────────────────
#  Dimensionality reduction helpers
# ──────────────────────────────────────────────────────────────────────

def _reduce_pca(
    states: NDArray[np.float64],
    n_components: int = 3,
) -> NDArray[np.float64]:
    """Fast linear projection via sklearn PCA."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_components, random_state=0)
    return pca.fit_transform(states).astype(np.float64)


def _reduce_umap(
    states: NDArray[np.float64],
    n_components: int = 3,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> NDArray[np.float64]:
    """Non-linear manifold embedding via UMAP.

    Falls back to PCA with a warning if ``umap-learn`` is not installed.
    """
    try:
        import umap  # type: ignore[import-untyped]
    except ImportError:
        warnings.warn(
            "umap-learn is not installed — falling back to PCA.  "
            "Install it with:  pip install umap-learn",
            stacklevel=2,
        )
        return _reduce_pca(states, n_components)

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=0,
        metric="hamming",      # natural for binary spike vectors
    )
    return reducer.fit_transform(states).astype(np.float64)


# ──────────────────────────────────────────────────────────────────────
#  Core visualiser
# ──────────────────────────────────────────────────────────────────────

class DynamicsVisualizer:
    """Render an animated GIF of SORN population trajectories in state space.

    Parameters
    ----------
    states : ndarray, shape (T, N_E)
        Binary reservoir states (or pseudo-states) collected at each step.
    labels : sequence of str, length T
        Human-readable label for each time-step (e.g. ``"b₃"``, ``"d₇"``).
        Used to assign colour and for the live legend.
    config : VisConfig
        Rendering parameters.
    """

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
                f"labels length ({len(labels)}) must match states rows ({states.shape[0]})"
            )

        self.cfg = config or VisConfig()
        self._raw_states = states
        self._labels = list(labels)
        self._T = states.shape[0]

        # Build colour mapping
        self._unique_labels = sorted(set(self._labels))
        palette = self.cfg.palette or _DEFAULT_PALETTE
        self._cmap: Dict[str, str] = {
            lbl: palette[i % len(palette)]
            for i, lbl in enumerate(self._unique_labels)
        }

        # Pre-compute embedding
        print(f"  [Computing {self.cfg.method.upper()} embedding "
              f"({self._T} × {states.shape[1]}) → {self.cfg.n_components}D ...]")
        self._embedding = self._compute_embedding()
        print(f"  [Embedding complete.]")

    # ── Embedding ────────────────────────────────────────────

    def _compute_embedding(self) -> NDArray[np.float64]:
        """Reduce states to low-D using the configured method."""
        method = self.cfg.method.lower().strip()

        if method == "pca":
            return _reduce_pca(self._raw_states, self.cfg.n_components)
        elif method == "umap":
            return _reduce_umap(
                self._raw_states,
                self.cfg.n_components,
                self.cfg.umap_n_neighbors,
                self.cfg.umap_min_dist,
            )
        else:
            raise ValueError(
                f"Unknown reduction method '{method}'. Choose 'pca' or 'umap'."
            )

    # ── Static poster frame ──────────────────────────────────

    def plot_static(self, save_path: Optional[str | Path] = None) -> plt.Figure:
        """Render a single high-resolution poster of the full trajectory.

        Parameters
        ----------
        save_path : path-like or None
            If given, save the figure to this path and close it.

        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        emb = self._embedding
        is_3d = self.cfg.n_components >= 3

        with plt.style.context("dark_background"):
            fig = plt.figure(figsize=self.cfg.fig_size, dpi=self.cfg.dpi)
            fig.patch.set_facecolor(self.cfg.bg_color)

            if is_3d:
                ax = fig.add_subplot(111, projection="3d", facecolor=self.cfg.bg_color)
            else:
                ax = fig.add_subplot(111, facecolor=self.cfg.bg_color)

            colours = [self._cmap[l] for l in self._labels]

            # Outer glow
            scatter_args = dict(c=colours, edgecolors="none")
            if is_3d:
                ax.scatter(emb[:, 0], emb[:, 1], emb[:, 2],
                           s=self.cfg.glow_radius, alpha=0.08, **scatter_args)
                ax.scatter(emb[:, 0], emb[:, 1], emb[:, 2],
                           s=self.cfg.marker_size, alpha=0.6, **scatter_args)
            else:
                ax.scatter(emb[:, 0], emb[:, 1],
                           s=self.cfg.glow_radius, alpha=0.08, **scatter_args)
                ax.scatter(emb[:, 0], emb[:, 1],
                           s=self.cfg.marker_size, alpha=0.6, **scatter_args)

            self._style_axes(ax, is_3d)
            self._add_legend(ax)
            plt.tight_layout()

            if save_path is not None:
                fig.savefig(
                    str(save_path), dpi=self.cfg.dpi,
                    facecolor=fig.get_facecolor(), bbox_inches="tight",
                )
                plt.close(fig)
                print(f"  [Static plot saved → {save_path}]")
            return fig

    # ── Animated GIF ─────────────────────────────────────────

    def render_gif(self, save_path: str | Path, progress: bool = True) -> Path:
        """Render the full animated trajectory as a GIF.

        Parameters
        ----------
        save_path : path-like
            Destination file (should end in ``.gif``).
        progress : bool
            Print a progress message every 25 % of frames.

        Returns
        -------
        Path
            Resolved path to the saved GIF.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        emb = self._embedding
        is_3d = self.cfg.n_components >= 3
        trail = self.cfg.trail_length

        # Pre-compute RGBA arrays for every frame to avoid per-frame alloc
        all_colours_rgb = np.array(
            [mcolors.to_rgb(self._cmap[l]) for l in self._labels]
        )  # (T, 3)

        # ── Figure setup ─────────────────────────────────────
        with plt.style.context("dark_background"):
            fig = plt.figure(figsize=self.cfg.fig_size, dpi=self.cfg.dpi)
            fig.patch.set_facecolor(self.cfg.bg_color)

            if is_3d:
                ax = fig.add_subplot(111, projection="3d", facecolor=self.cfg.bg_color)
            else:
                ax = fig.add_subplot(111, facecolor=self.cfg.bg_color)

            self._style_axes(ax, is_3d)
            self._add_legend(ax)

            # Time indicator
            if is_3d:
                time_txt = ax.text2D(
                    0.02, 0.02, "", transform=ax.transAxes,
                    fontsize=10, color="#888888", family="monospace",
                )
            else:
                time_txt = ax.text(
                    0.02, 0.02, "", transform=ax.transAxes,
                    fontsize=10, color="#888888", family="monospace",
                )

            # Placeholder scatter objects
            _empty2 = np.empty((0, 2))
            if is_3d:
                scat_glow = ax.scatter([], [], [], s=0, alpha=0, edgecolors="none")
                scat_core = ax.scatter([], [], [], s=0, alpha=0, edgecolors="none")
                scat_head = ax.scatter([], [], [], s=0, alpha=0, edgecolors="none")
            else:
                scat_glow = ax.scatter([], [], s=0, alpha=0, edgecolors="none")
                scat_core = ax.scatter([], [], s=0, alpha=0, edgecolors="none")
                scat_head = ax.scatter([], [], s=0, alpha=0, edgecolors="none")

            # Axis limits with 5 % padding
            mins = emb.min(axis=0)
            maxs = emb.max(axis=0)
            pads = (maxs - mins) * 0.05 + 1e-6
            ax.set_xlim(mins[0] - pads[0], maxs[0] + pads[0])
            ax.set_ylim(mins[1] - pads[1], maxs[1] + pads[1])
            if is_3d:
                ax.set_zlim(mins[2] - pads[2], maxs[2] + pads[2])

        # ── Frame update function ────────────────────────────
        milestones = {int(self._T * f) for f in (0.25, 0.50, 0.75, 1.0)}

        def _update(frame: int) -> list:
            start = max(0, frame - trail)
            n_pts = frame - start + 1
            pts = emb[start: frame + 1]

            # Alpha ramp: oldest → faint, newest → bright
            alphas = np.linspace(0.03, 1.0, n_pts)

            # Build RGBA arrays
            rgb = all_colours_rgb[start: frame + 1]  # (n_pts, 3)
            rgba_glow = np.column_stack([rgb, alphas * 0.12])
            rgba_core = np.column_stack([rgb, alphas * 0.70])

            head_rgb = all_colours_rgb[frame]
            rgba_head = np.array([[head_rgb[0], head_rgb[1], head_rgb[2], 1.0]])

            # Size ramps
            sizes_glow = np.linspace(
                self.cfg.glow_radius * 0.3, self.cfg.glow_radius, n_pts,
            )
            sizes_core = np.linspace(
                self.cfg.marker_size * 0.3, self.cfg.marker_size, n_pts,
            )

            # Update scatter data
            if is_3d:
                scat_glow._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
                scat_core._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
                scat_head._offsets3d = (pts[-1:, 0], pts[-1:, 1], pts[-1:, 2])
            else:
                scat_glow.set_offsets(pts[:, :2])
                scat_core.set_offsets(pts[:, :2])
                scat_head.set_offsets(pts[-1:, :2])

            scat_glow.set_facecolor(rgba_glow)
            scat_glow.set_sizes(sizes_glow)
            scat_core.set_facecolor(rgba_core)
            scat_core.set_sizes(sizes_core)
            scat_head.set_facecolor(rgba_head)
            scat_head.set_sizes([self.cfg.marker_size * 2.5])

            head_lbl = self._labels[frame]
            time_txt.set_text(f"t = {frame:>4d} / {self._T}  |  {head_lbl}")

            if progress and frame in milestones:
                pct = int(100 * (frame + 1) / self._T)
                print(f"  [Rendering] {pct:>3d}% — frame {frame + 1}/{self._T}")

            return [scat_glow, scat_core, scat_head, time_txt]

        # ── Build and save animation ─────────────────────────
        anim = FuncAnimation(
            fig, _update, frames=self._T,
            interval=1000 // self.cfg.fps, blit=False,
        )

        writer = PillowWriter(fps=self.cfg.fps)
        print(f"  [Rendering {self._T} frames @ {self.cfg.fps} fps → {save_path}]")
        anim.save(str(save_path), writer=writer, dpi=self.cfg.dpi)
        plt.close(fig)

        size_mb = save_path.stat().st_size / (1024 * 1024)
        print(f"  [GIF saved → {save_path}  ({size_mb:.1f} MB)]")
        return save_path.resolve()

    # ── Styling helpers ──────────────────────────────────────

    def _add_legend(self, ax: plt.Axes) -> None:
        """Attach a compact legend to the axes."""
        handles = [
            plt.Line2D(
                [0], [0], marker="o", color="w",
                markerfacecolor=self._cmap[l],
                markersize=8, linestyle="None", label=l,
            )
            for l in self._unique_labels
        ]
        ax.legend(
            handles=handles, loc="upper right", fontsize=9,
            framealpha=0.3, facecolor="#1a1a2e", edgecolor="#333",
            labelcolor="white",
        )

    def _style_axes(self, ax: plt.Axes, is_3d: bool) -> None:
        """Apply the dark-neon aesthetic to an axes object."""
        cfg = self.cfg
        method_tag = cfg.method.upper()

        ax.set_title(
            cfg.title,
            fontsize=14, fontweight="bold", color="white", pad=16,
        )

        ax.set_xlabel(f"{method_tag} 1", fontsize=cfg.label_fontsize, color="#888888")
        ax.set_ylabel(f"{method_tag} 2", fontsize=cfg.label_fontsize, color="#888888")
        if is_3d:
            ax.set_zlabel(f"{method_tag} 3", fontsize=cfg.label_fontsize, color="#888888")

        ax.tick_params(colors="#555555", labelsize=8)

        if cfg.show_grid:
            ax.grid(True, alpha=0.08, color="#444444")

        if is_3d:
            ax.xaxis.pane.set_facecolor(cfg.bg_color)
            ax.yaxis.pane.set_facecolor(cfg.bg_color)
            ax.zaxis.pane.set_facecolor(cfg.bg_color)
            ax.xaxis.pane.set_edgecolor("#222222")
            ax.yaxis.pane.set_edgecolor("#222222")
            ax.zaxis.pane.set_edgecolor("#222222")
