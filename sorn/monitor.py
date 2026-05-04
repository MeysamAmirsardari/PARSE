"""
sorn.monitor — Population-level observability for SORN dynamics.
=================================================================

The :class:`PopulationMonitor` implements the **Observer pattern**:
the experiment loop calls ``monitor.record(model)`` at regular
intervals, and the monitor silently accumulates time-series of
every tracked metric.  Analysis can happen *after* the simulation
through ``.to_dict()``, ``.to_dataframe()``, or ``.plot_summary()``.

Tracked metrics (per recording step)
-------------------------------------
 ● t                — simulation clock
 ● rate_E           — mean excitatory firing rate
 ● rate_I           — mean inhibitory firing rate
 ● active_E_count   — number of active excitatory neurons
 ● sse              — Spike Source Entropy (Eq. 8 of the paper)
 ● W_EE_mean        — mean of active W^{EE} weights
 ● W_EE_std         — std  of active W^{EE} weights
 ● n_synapses       — total number of E→E synapses (structural)
 ● T_E_mean         — mean excitatory threshold
 ● T_E_std          — std  excitatory threshold
 ● ip_error         — |mean firing rate − H_IP|  (homeostatic error)

Design note: the monitor holds *no reference* to the model — it
receives a snapshot on each call to ``record()``, keeping the coupling
minimal and the monitor re-usable across different model instances.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field
from typing import Dict, List, Optional, TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    from .model import SORN

from .plotting import unique_path


# ──────────────────────────────────────────────────────────────────────
#  Single-snapshot dataclass
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Snapshot:
    """One recording of population-level statistics."""

    t: int
    rate_E: float
    rate_I: float
    active_E_count: int
    sse: float
    W_EE_mean: float
    W_EE_std: float
    n_synapses: int
    T_E_mean: float
    T_E_std: float
    ip_error: float


# ──────────────────────────────────────────────────────────────────────
#  Monitor
# ──────────────────────────────────────────────────────────────────────

class PopulationMonitor:
    """Observer that accumulates population-level time-series.

    Parameters
    ----------
    rate_window : int
        Number of most-recent steps over which to compute a running
        average of per-neuron firing rates for the SSE calculation.
        If 0, SSE is computed from instantaneous activity only.
    """

    def __init__(self, rate_window: int = 500) -> None:
        self._history: List[Snapshot] = []
        self._rate_window = rate_window

        # Rolling buffer for per-neuron spike counts (for SSE)
        self._spike_buffer: Optional[NDArray[np.float64]] = None
        self._buffer_pos: int = 0
        self._buffer_len: int = 0

    # ── Public API ───────────────────────────────────────────

    def record(self, model: "SORN") -> Snapshot:
        """Take a snapshot of the model's current state.

        Call this once per time-step (or every *n* steps) from the
        experiment loop.
        """
        snap = Snapshot(
            t=model.t,
            rate_E=float(model.x.mean()),
            rate_I=float(model.y.mean()),
            active_E_count=int(model.x.sum()),
            sse=self._compute_sse(model),
            W_EE_mean=self._safe_mean(model.W_EE, model.mask_EE),
            W_EE_std=self._safe_std(model.W_EE, model.mask_EE),
            n_synapses=int(model.mask_EE.sum()),
            T_E_mean=float(model.T_E.mean()),
            T_E_std=float(model.T_E.std()),
            ip_error=float(np.abs(model.x.mean() - model.H_IP)),
        )
        self._history.append(snap)
        return snap

    def reset(self) -> None:
        """Clear all recorded history."""
        self._history.clear()
        self._spike_buffer = None
        self._buffer_pos = 0
        self._buffer_len = 0

    @property
    def n_recordings(self) -> int:
        return len(self._history)

    # ── Export ────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, List]:
        """Return the full history as a dict of lists (one key per metric)."""
        if not self._history:
            return {}
        keys = list(self._history[0].__dataclass_fields__)
        return {k: [getattr(s, k) for s in self._history] for k in keys}

    def to_dataframe(self):
        """Return a ``pandas.DataFrame`` (pandas imported lazily)."""
        import pandas as pd  # type: ignore[import-untyped]
        return pd.DataFrame(self.to_dict())

    # ── Built-in plotting ────────────────────────────────────

    def plot_summary(
        self,
        save_path: Optional[Path] = None,
        show: bool = False,
    ) -> None:
        """Generate a 3×2 summary figure of population dynamics.

        The six panels are:

        A) Firing rates (E & I)     B) Spike Source Entropy
        C) W^{EE} mean ± std        D) Synapse count
        E) Threshold mean ± std      F) IP homeostatic error
        """
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        d = self.to_dict()
        if not d:
            print("[Monitor] No data recorded — nothing to plot.")
            return

        ts = np.array(d["t"])

        fig, axes = plt.subplots(3, 2, figsize=(14, 12), constrained_layout=True)
        fig.suptitle("SORN Population Monitor", fontsize=14, fontweight="bold")

        # A — Firing rates
        ax = axes[0, 0]
        ax.plot(ts, d["rate_E"], label="Excitatory", color="tab:blue", lw=0.8)
        ax.plot(ts, d["rate_I"], label="Inhibitory", color="tab:red", lw=0.8)
        ax.set_ylabel("Firing rate")
        ax.set_title("A) Population Firing Rates")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

        # B — Spike Source Entropy
        ax = axes[0, 1]
        ax.plot(ts, d["sse"], color="tab:green", lw=0.8)
        ax.set_ylabel("SSE")
        ax.set_title("B) Spike Source Entropy (cf. Fig. 5F)")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.2)

        # C — W^{EE} mean ± std
        ax = axes[1, 0]
        means = np.array(d["W_EE_mean"])
        stds = np.array(d["W_EE_std"])
        ax.plot(ts, means, color="steelblue", lw=0.8, label="mean")
        ax.fill_between(ts, means - stds, means + stds,
                        alpha=0.2, color="steelblue", label="±1 std")
        ax.set_ylabel("Weight value")
        ax.set_title("C) W^{EE} Statistics")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

        # D — Synapse count
        ax = axes[1, 1]
        ax.plot(ts, d["n_synapses"], color="tab:orange", lw=0.8)
        ax.set_ylabel("# synapses")
        ax.set_title("D) E→E Synapse Count")
        ax.grid(alpha=0.2)

        # E — Threshold mean ± std
        ax = axes[2, 0]
        t_means = np.array(d["T_E_mean"])
        t_stds = np.array(d["T_E_std"])
        ax.plot(ts, t_means, color="mediumpurple", lw=0.8, label="mean")
        ax.fill_between(ts, t_means - t_stds, t_means + t_stds,
                        alpha=0.2, color="mediumpurple", label="±1 std")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Threshold T^E")
        ax.set_title("E) Excitatory Threshold Statistics")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

        # F — IP homeostatic error
        ax = axes[2, 1]
        ax.plot(ts, d["ip_error"], color="tab:red", lw=0.8)
        ax.set_xlabel("Time step")
        ax.set_ylabel("|rate − H_IP|")
        ax.set_title("F) IP Homeostatic Error")
        ax.grid(alpha=0.2)

        if save_path is not None:
            save_path = unique_path(Path(save_path))
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
            print(f"  [Monitor] Saved summary → {save_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    # ── Private helpers ──────────────────────────────────────

    def _compute_sse(self, model: "SORN") -> float:
        """Spike Source Entropy (Eq. 8 of the paper).

        SSE = (Σ_i p_i · log₂(p_i)) / log₂(1/N_E)

        where p_i = (spikes from neuron i) / (total spikes).
        SSE = 1 when all neurons fire at the same rate.

        Uses a rolling window if ``rate_window > 0``.
        """
        N = model.N_E

        # Update rolling spike buffer
        if self._rate_window > 0:
            if self._spike_buffer is None or self._spike_buffer.shape[0] != self._rate_window:
                self._spike_buffer = np.zeros(
                    (self._rate_window, N), dtype=np.float64
                )
                self._buffer_pos = 0
                self._buffer_len = 0

            self._spike_buffer[self._buffer_pos % self._rate_window] = model.x
            self._buffer_pos += 1
            self._buffer_len = min(self._buffer_len + 1, self._rate_window)

            counts = self._spike_buffer[: self._buffer_len].sum(axis=0)
        else:
            counts = model.x.copy()

        total = counts.sum()
        if total < 1e-12:
            return 0.0

        p = counts / total
        # Avoid log(0)
        p_safe = p[p > 0]
        entropy = -np.sum(p_safe * np.log2(p_safe))
        max_entropy = np.log2(N)

        if max_entropy < 1e-12:
            return 0.0
        return float(entropy / max_entropy)

    @staticmethod
    def _safe_mean(W: NDArray, mask: NDArray) -> float:
        active = W[mask > 0]
        return float(active.mean()) if len(active) > 0 else 0.0

    @staticmethod
    def _safe_std(W: NDArray, mask: NDArray) -> float:
        active = W[mask > 0]
        return float(active.std()) if len(active) > 0 else 0.0