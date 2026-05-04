"""
sorn.experiment — Three-phase experiment runner.
=================================================

Orchestrates:

    Phase 1  — Plasticity    (self-organisation)
    Phase 2  — Train readout (pseudo-state → label)
    Phase 3  — Test readout  (fresh input sequence)

The runner is agnostic to the concrete task class; anything that
inherits from :class:`BaseTask` can be plugged in.
"""

from __future__ import annotations

import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, TYPE_CHECKING
from pathlib import Path

from sorn.config import SornParams, ExperimentConfig
from sorn.model import SORN
from sorn.tasks import BaseTask
from sorn.readout import LinearReadout
from sorn.monitor import PopulationMonitor


# ──────────────────────────────────────────────────────────────────────
#  Result container
# ──────────────────────────────────────────────────────────────────────

@dataclass
class ExperimentResult:
    """Structured container for everything an experiment produces."""

    # SORN performance
    sorn_test_acc: float = 0.0
    sorn_train_acc: float = 0.0
    sorn_norm_perf: float = 0.0

    # Static-reservoir performance (control)
    static_test_acc: float = 0.0
    static_norm_perf: float = 0.0

    # References (for post-hoc analysis)
    sorn_model: Optional[SORN] = None
    monitor: Optional[PopulationMonitor] = None
    checkpoint_path: Optional[Path] = None

    # Metadata
    meta: Dict[str, Any] = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────
#  Experiment
# ──────────────────────────────────────────────────────────────────────

class Experiment:
    """Three-phase counting-task experiment (paper protocol).

    Parameters
    ----------
    task_cls : type[BaseTask]
        Concrete task class (e.g. ``CountingTask``).
    task_kwargs : dict
        Extra keyword args forwarded to the task constructor
        (e.g. ``{"n": 8}``).
    sorn_params : SornParams
        Model hyper-parameters.
    config : ExperimentConfig
        Protocol hyper-parameters (step counts, seeds, etc.).
    """

    def __init__(
        self,
        task_cls: type,
        task_kwargs: Dict[str, Any],
        sorn_params: SornParams,
        config: ExperimentConfig,
    ) -> None:
        self.task_cls = task_cls
        self.task_kwargs = task_kwargs
        self.p = sorn_params
        self.cfg = config

    # ──────────────────────────────────────────────────────────

    def run(self) -> ExperimentResult:
        """Execute the full three-phase protocol and return results."""
        result = ExperimentResult()
        N_E = self.p.n_excitatory
        N_U = self.p.n_input
        cfg = self.cfg

        if cfg.verbose:
            self._print_header()

        # ═══════════ A. SORN (plastic network) ═══════════════

        sorn = SORN(self.p)
        monitor = PopulationMonitor(rate_window=500)

        # Phase 1 — Plasticity
        if cfg.verbose:
            print(f"\n[SORN] Phase 1: Plasticity ({cfg.plasticity_steps:,} steps)…")

        task_pl = self._make_task(seed_offset=1)
        syms_pl, inp_pl = task_pl.generate_sequence(cfg.plasticity_steps)

        for i in range(cfg.plasticity_steps):
            sorn.forward(inp_pl[i], plastic=True)

            # Record at the requested interval
            if cfg.monitor_interval > 0 and (i + 1) % cfg.monitor_interval == 0:
                monitor.record(sorn)

            # Periodic console output
            if cfg.verbose and (i + 1) % 10_000 == 0:
                ws = sorn.weight_stats()
                print(
                    f"  t={i+1:>6,}  │  rate_E={sorn.excitatory_rate:.4f}  "
                    f"│  W_mean={ws['mean']:.4f}  "
                    f"│  synapses={ws['n_synapses']:.0f}"
                )

        # ── Save network backup after plasticity ─────────────
        if cfg.backup_dir is not None:
            bdir = Path(cfg.backup_dir)
            bdir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            task_info = "_".join(f"{k}{v}" for k, v in self.task_kwargs.items())
            ckpt_name = f"sorn_{task_info}_NE{N_E}_seed{cfg.seed}_{ts}.pkl"
            ckpt_path = bdir / ckpt_name
            sorn.save_checkpoint(ckpt_path)
            result.checkpoint_path = ckpt_path

        # Phase 2 — Train readout
        if cfg.verbose:
            print(f"\n[SORN] Phase 2: Train readout ({cfg.train_steps:,} steps)…")

        task_tr = self._make_task(seed_offset=2)
        syms_tr, inp_tr = task_tr.generate_sequence(cfg.train_steps)

        S_tr = np.zeros((cfg.train_steps, N_E), dtype=np.float64)
        L_tr = np.zeros(cfg.train_steps, dtype=np.int64)

        for i in range(cfg.train_steps):
            S_tr[i] = sorn.forward(inp_tr[i], plastic=False)
            L_tr[i] = task_tr.condition_label(syms_tr[i])

        readout = LinearReadout(task_tr.n_conditions, alpha=cfg.readout_alpha)
        readout.fit(S_tr, L_tr)

        result.sorn_train_acc = readout.accuracy(S_tr, L_tr)
        if cfg.verbose:
            print(f"  Train accuracy: {result.sorn_train_acc:.4f}")

        # Phase 3 — Test
        if cfg.verbose:
            print(f"\n[SORN] Phase 3: Test ({cfg.test_steps:,} steps)…")

        task_te = self._make_task(seed_offset=3)
        syms_te, inp_te = task_te.generate_sequence(cfg.test_steps)

        S_te = np.zeros((cfg.test_steps, N_E), dtype=np.float64)
        L_te = np.zeros(cfg.test_steps, dtype=np.int64)

        for i in range(cfg.test_steps):
            S_te[i] = sorn.forward(inp_te[i], plastic=False)
            L_te[i] = task_te.condition_label(syms_te[i])

        result.sorn_test_acc = readout.accuracy(S_te, L_te)

        # Normalised performance
        chance = 1.0 / task_te.n_conditions
        optimal = task_te.optimal_performance
        denom = optimal - chance
        result.sorn_norm_perf = (
            max(0.0, min(1.0, (result.sorn_test_acc - chance) / denom))
            if denom > 0 else 0.0
        )

        if cfg.verbose:
            print(f"  Test accuracy:       {result.sorn_test_acc:.4f}")
            print(f"  Normalised perf:     {result.sorn_norm_perf:.4f}")

        result.sorn_model = sorn
        result.monitor = monitor
        result.meta = {
            "N_E": N_E, "N_U": N_U, "H_IP": self.p.target_rate,
            "chance": chance, "optimal": optimal,
        }

        # ═══════════ B. Static reservoir (control) ═══════════

        if cfg.run_static_control:
            if cfg.verbose:
                print(f"\n{'─'*65}")
                print("[Static] Running static-reservoir control…")

            static_params = SornParams(
                N_E=self.p.N_E, N_U=self.p.N_U,
                lambda_W=self.p.lambda_W,
                T_E_max=self.p.T_E_max, T_I_max=self.p.T_I_max,
                seed=(cfg.seed + 100) if self.p.seed is not None else None,
            )
            static = SORN(static_params)

            # Collect training states
            S_tr_st = np.zeros((cfg.train_steps, N_E), dtype=np.float64)
            for i in range(cfg.train_steps):
                S_tr_st[i] = static.forward(inp_tr[i], plastic=False)

            ro_st = LinearReadout(task_te.n_conditions, alpha=cfg.readout_alpha)
            ro_st.fit(S_tr_st, L_tr)

            # Fresh network for test (same weights via same seed)
            static2 = SORN(static_params)
            S_te_st = np.zeros((cfg.test_steps, N_E), dtype=np.float64)
            for i in range(cfg.test_steps):
                S_te_st[i] = static2.forward(inp_te[i], plastic=False)

            result.static_test_acc = ro_st.accuracy(S_te_st, L_te)
            result.static_norm_perf = (
                max(0.0, min(1.0, (result.static_test_acc - chance) / denom))
                if denom > 0 else 0.0
            )

            if cfg.verbose:
                print(f"  Test accuracy:       {result.static_test_acc:.4f}")
                print(f"  Normalised perf:     {result.static_norm_perf:.4f}")

        # ═══════════ Summary ═════════════════════════════════

        if cfg.verbose:
            print(f"\n{'='*65}")
            print(f"  RESULT  │  SORN = {result.sorn_norm_perf:.4f}  "
                  f"│  Static = {result.static_norm_perf:.4f}")
            ratio = result.sorn_norm_perf / max(result.static_norm_perf, 1e-8)
            print(f"          │  SORN advantage: {ratio:.2f}×")
            print(f"{'='*65}")

        return result

    # ── Helpers ───────────────────────────────────────────────

    def _make_task(self, seed_offset: int = 0) -> BaseTask:
        """Instantiate a task with a deterministic sub-seed."""
        return self.task_cls(
            N_E=self.p.n_excitatory,
            N_U=self.p.n_input,
            seed=self.cfg.seed + seed_offset,
            **self.task_kwargs,
        )

    def _print_header(self) -> None:
        cfg, p = self.cfg, self.p
        task_name = self.task_cls.__name__
        task_info = ", ".join(f"{k}={v}" for k, v in self.task_kwargs.items())
        print(f"\n{'='*65}")
        print(f"  {task_name}({task_info})  │  N_E={p.n_excitatory}")
        print(f"  N_U={p.n_input}  │  H_IP={p.target_rate:.4f}  │  λ_W={p.lambda_W}")
        print(f"  Plasticity={cfg.plasticity_steps:,}  │  "
              f"Train={cfg.train_steps:,}  │  Test={cfg.test_steps:,}")
        print(f"{'='*65}")