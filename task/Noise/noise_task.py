#!/usr/bin/env python3
"""
noise_task.py — Roving Noise Paradigm experiment runner for SORN.
===================================================================

Implements the two-phase experimental protocol inspired by the
Agus et al. (2010) / Lu et al. / Goto & Kitajo (2024) repeated-noise
paradigm on a Self-Organizing Recurrent Neural Network.

Phases
------
Phase 1 — Habituation / Exposure:
    The network receives a continuous stream of noise snippets separated
    by brief gaps.  Novel noises (N) are interspersed with a specific
    Repeated Noise (RN) at a configurable probability.  All plasticity
    rules (STDP, IP, SN) are active.

Phase 2 — Testing / Probe:
    The network is probed with blocks of RN and freshly generated N
    stimuli, *without* plasticity, to measure the pure evoked response
    and trajectory consistency.

Outputs
-------
A structured ``.npz`` file containing:
    - Full excitatory state rasters for both phases
    - W_EE snapshots (baseline and post-exposure)
    - Trial metadata (type, onset, offset, RN count)
    - Configuration dictionary

Usage
-----
    python noise_task.py --prob_RN 0.2 --seed 42
    python noise_task.py --prob_RN 0.1 0.2 0.5 --N_E 200  # sweep

The script supports ``argparse``-based CLI for probability sweeps
and parameter overrides.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

# ── SORN imports (assumes the package is on PYTHONPATH) ──────────────
# Compatible with the refactored `sorn.model.SORN`, the legacy
# `model.SORN.SORN_Classic`, and a minimal fallback for testing.
_USE_NEW_API = False
_SORN_CLS = None
_SORN_PARAMS_CLS = None

try:
    from sorn.model import SORN as _SORN_new
    from sorn.config import SornParams as _SornParams_new

    _SORN_CLS = _SORN_new
    _SORN_PARAMS_CLS = _SornParams_new
    _USE_NEW_API = True
except ImportError:
    try:
        from model.SORN import SORN_Classic as _SORN_legacy  # type: ignore

        _SORN_CLS = _SORN_legacy
    except ImportError:
        # Neither package available — the experiment class will
        # require an externally injected SORN instance.
        pass

from noise_stimulus import (
    NoiseStimulusConfig,
    NoiseStimulus,
    StimulusStream,
    TrialMeta,
)


# ──────────────────────────────────────────────────────────────────────
#  Experiment Configuration
# ──────────────────────────────────────────────────────────────────────

@dataclass
class NoiseExperimentConfig:
    """All tuneable knobs for the Roving Noise experiment.

    Attributes
    ----------
    N_E : int
        Number of excitatory neurons.
    N_U : int or None
        Input neurons.  ``None`` → 5 % of N_E.
    tone_dur : int
        Duration of each noise snippet (time-steps).
    gap_dur : int
        Inter-stimulus gap (time-steps).
    input_rate : float or None
        Per-neuron activation probability in noise frames.
    n_exposure_trials : int
        Number of trials in Phase 1 (habituation).
    n_test_trials : int
        Number of *each type* (N and RN) in Phase 2 (probing).
    prob_rn : float
        Probability of an RN trial during Phase 1.
    eta_stdp : float
        STDP learning rate.
    eta_ip : float
        Intrinsic plasticity learning rate.
    seed : int
        Master random seed.
    out_dir : str
        Directory for output ``.npz`` files.
    verbose : bool
        Print progress to stdout.
    """

    N_E: int = 800
    N_U: Optional[int] = 40
    tone_dur: int = 50
    gap_dur: int = 10
    input_rate: Optional[float] = None
    n_exposure_trials: int = 200
    n_test_trials: int = 60
    prob_rn: float = 0.2
    eta_stdp: float = 0.001
    eta_ip: float = 0.001
    seed: int = 42
    out_dir: str = "results/repeated_noise"
    verbose: bool = True

    def __post_init__(self) -> None:
        if self.N_U is None:
            self.N_U = max(1, int(0.05 * self.N_E))


# ──────────────────────────────────────────────────────────────────────
#  Experiment Runner
# ──────────────────────────────────────────────────────────────────────

class RepeatedNoiseExperiment:
    """Full Roving-Noise paradigm on SORN.

    Parameters
    ----------
    cfg : NoiseExperimentConfig
        All experiment hyper-parameters.
    """

    def __init__(self, cfg: NoiseExperimentConfig) -> None:
        self.cfg = cfg
        self._rng = np.random.RandomState(cfg.seed)

        # Build SORN
        if _SORN_CLS is None:
            raise ImportError(
                "No SORN implementation found.  Ensure 'sorn' or 'model' "
                "package is on PYTHONPATH, or inject a SORN instance via "
                "the `sorn` attribute after construction."
            )
        if _USE_NEW_API:
            params = _SORN_PARAMS_CLS(
                N_E=cfg.N_E,
                N_U=cfg.N_U,
                eta_stdp=cfg.eta_stdp,
                eta_ip=cfg.eta_ip,
                seed=cfg.seed,
            )
            self.sorn = _SORN_CLS(params)
        else:
            self.sorn = _SORN_CLS(
                N_E=cfg.N_E,
                N_U=cfg.N_U,
                eta_stdp=cfg.eta_stdp,
                eta_ip=cfg.eta_ip,
                seed=cfg.seed,
            )

        # Build stimulus generator
        stim_cfg = NoiseStimulusConfig(
            N_E=cfg.N_E,
            N_U=cfg.N_U,
            tone_dur=cfg.tone_dur,
            gap_dur=cfg.gap_dur,
            input_rate=cfg.input_rate,
            seed=cfg.seed + 1000,
        )
        self.stimulus = NoiseStimulus(stim_cfg)

    # ──────────────────────────────────────────────────────────
    #  Phase 1: Habituation / Exposure
    # ──────────────────────────────────────────────────────────

    def run_exposure(self) -> Dict[str, object]:
        """Run Phase 1: Exposure with plasticity active.

        Returns
        -------
        dict
            ``'states'``   — (n_exposure_steps, N_E) excitatory raster
            ``'trials'``   — list of TrialMeta
            ``'W_EE_pre'`` — W_EE snapshot before exposure
            ``'W_EE_post'``— W_EE snapshot after exposure
        """
        cfg = self.cfg
        if cfg.verbose:
            print(f"\n{'═' * 65}")
            print(f"  Phase 1 — Habituation / Exposure")
            print(f"  Trials: {cfg.n_exposure_trials}  |  P(RN): {cfg.prob_rn}")
            print(f"  Tone dur: {cfg.tone_dur}  |  Gap dur: {cfg.gap_dur}")
            print(f"{'═' * 65}")

        # Build the stimulus stream
        stream = StimulusStream(
            stimulus=self.stimulus,
            n_trials=cfg.n_exposure_trials,
            prob_rn=cfg.prob_rn,
            seed=cfg.seed + 100,
        )
        sched = stream.trial_schedule_summary()
        if cfg.verbose:
            print(f"  Stream: {stream.total_steps} steps  "
                  f"({sched['RN']} RN / {sched['N']} N trials)")

        # Snapshot W_EE before exposure
        W_EE_pre = self.sorn.W_EE.copy()

        # Allocate state raster
        n_steps = stream.total_steps
        states = np.zeros((n_steps, cfg.N_E), dtype=np.float64)

        # Run the network with plasticity
        t0 = time.time()
        for step_idx in range(n_steps):
            u = stream.inputs[step_idx]
            self.sorn.forward(u, plastic=True)
            states[step_idx] = self.sorn.x.copy()

            if cfg.verbose and (step_idx + 1) % 2000 == 0:
                rate = self.sorn.x.mean()
                elapsed = time.time() - t0
                print(f"    t={step_idx + 1:>6,}  rate={rate:.4f}  "
                      f"({elapsed:.1f}s)")

        # Snapshot W_EE after exposure
        W_EE_post = self.sorn.W_EE.copy()

        if cfg.verbose:
            elapsed = time.time() - t0
            print(f"  Phase 1 complete  ({elapsed:.1f}s)")

        return {
            "states": states,
            "trials": stream.trials,
            "W_EE_pre": W_EE_pre,
            "W_EE_post": W_EE_post,
        }

    # ──────────────────────────────────────────────────────────
    #  Phase 2: Testing / Probe
    # ──────────────────────────────────────────────────────────

    def run_test(self) -> Dict[str, object]:
        """Run Phase 2: Probe without plasticity.

        Presents ``n_test_trials`` RN and ``n_test_trials`` N in
        interleaved blocks, recording the full excitatory state.

        Returns
        -------
        dict
            ``'rn_states'``  — list of (tone_dur, N_E) arrays, one per RN trial
            ``'n_states'``   — list of (tone_dur, N_E) arrays, one per N trial
            ``'rn_pattern'`` — the frozen RN pattern (tone_dur, N_E)
        """
        cfg = self.cfg
        tone_dur = cfg.tone_dur
        gap_dur = cfg.gap_dur
        n_test = cfg.n_test_trials

        if cfg.verbose:
            print(f"\n{'═' * 65}")
            print(f"  Phase 2 — Testing / Probe  ({n_test} RN + {n_test} N)")
            print(f"{'═' * 65}")

        rn_states: List[NDArray] = []
        n_states: List[NDArray] = []

        # Build interleaved sequence: alternating N and RN blocks
        trial_types = []
        for i in range(n_test):
            trial_types.append("RN")
            trial_types.append("N")
        # Shuffle to avoid order effects
        self._rng.shuffle(trial_types)

        t0 = time.time()
        for trial_idx, ttype in enumerate(trial_types):
            # Get pattern
            if ttype == "RN":
                pattern = self.stimulus.repeated_noise
            else:
                pattern = self.stimulus.novel_noise()

            # Silent gap
            gap_vec = np.zeros(cfg.N_E, dtype=np.float64)
            for _ in range(gap_dur):
                self.sorn.forward(gap_vec, plastic=False)

            # Present noise, record excitatory state
            trial_state = np.zeros((tone_dur, cfg.N_E), dtype=np.float64)
            for t in range(tone_dur):
                self.sorn.forward(pattern[t], plastic=False)
                trial_state[t] = self.sorn.x.copy()

            if ttype == "RN":
                rn_states.append(trial_state)
            else:
                n_states.append(trial_state)

        if cfg.verbose:
            elapsed = time.time() - t0
            print(f"  Phase 2 complete  ({elapsed:.1f}s)")
            print(f"  Collected {len(rn_states)} RN, {len(n_states)} N "
                  f"state trajectories")

        return {
            "rn_states": rn_states,
            "n_states": n_states,
            "rn_pattern": self.stimulus.repeated_noise.copy(),
        }

    # ──────────────────────────────────────────────────────────
    #  Full Experiment
    # ──────────────────────────────────────────────────────────

    def run(self) -> Dict[str, object]:
        """Execute the full two-phase protocol.

        Returns
        -------
        dict
            Merged results from Phase 1 and Phase 2, plus
            configuration metadata.
        """
        cfg = self.cfg
        if cfg.verbose:
            print("╔══════════════════════════════════════════════════════════════╗")
            print("║  Repeated Noise Experiment — SORN                           ║")
            print("║  Agus et al. / Lu et al. / Goto & Kitajo Paradigm           ║")
            print("╚══════════════════════════════════════════════════════════════╝")
            print(f"  N_E={cfg.N_E}  N_U={cfg.N_U}  P(RN)={cfg.prob_rn}  "
                  f"seed={cfg.seed}")

        exposure = self.run_exposure()
        test = self.run_test()

        # Merge results
        result = {**exposure, **test}
        result["config"] = cfg
        result["mask_EE"] = self.sorn.mask_EE.copy()

        return result

    # ──────────────────────────────────────────────────────────
    #  Serialisation
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def save_results(result: Dict[str, object], path: Path) -> Path:
        """Save experiment results to a compressed ``.npz`` file.

        Parameters
        ----------
        result : dict
            Output of :meth:`run`.
        path : Path
            Destination file.

        Returns
        -------
        Path
            Resolved path to the written file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Serialise trial metadata as structured arrays
        trials = result["trials"]
        trial_types = np.array([t.trial_type for t in trials], dtype="U2")
        trial_onsets = np.array([t.onset_step for t in trials], dtype=np.int64)
        trial_offsets = np.array([t.offset_step for t in trials], dtype=np.int64)
        trial_rn_counts = np.array(
            [t.rn_presentation_count for t in trials], dtype=np.int64
        )

        # Stack test states
        rn_states = np.array(result["rn_states"])  # (n_rn, tone_dur, N_E)
        n_states = np.array(result["n_states"])  # (n_n, tone_dur, N_E)

        # Configuration as a flat dict of scalars
        cfg = result["config"]
        cfg_dict = {
            "N_E": cfg.N_E,
            "N_U": cfg.N_U,
            "tone_dur": cfg.tone_dur,
            "gap_dur": cfg.gap_dur,
            "n_exposure_trials": cfg.n_exposure_trials,
            "n_test_trials": cfg.n_test_trials,
            "prob_rn": cfg.prob_rn,
            "seed": cfg.seed,
        }

        np.savez_compressed(
            path,
            # Phase 1
            exposure_states=result["states"],
            trial_types=trial_types,
            trial_onsets=trial_onsets,
            trial_offsets=trial_offsets,
            trial_rn_counts=trial_rn_counts,
            W_EE_pre=result["W_EE_pre"],
            W_EE_post=result["W_EE_post"],
            mask_EE=result["mask_EE"],
            # Phase 2
            rn_states=rn_states,
            n_states=n_states,
            rn_pattern=result["rn_pattern"],
            # Config
            **{f"cfg_{k}": v for k, v in cfg_dict.items()},
        )

        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  [Saved] {path}  ({size_mb:.1f} MB)")
        return path.resolve()


# ──────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description="Repeated-Noise Experiment on SORN",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--prob_RN",
        type=float,
        nargs="+",
        default=[0.2],
        help="RN probability (supports sweeps, e.g. --prob_RN 0.1 0.2 0.5)",
    )
    p.add_argument("--N_E", type=int, default=800, help="Excitatory neurons")
    p.add_argument("--N_U", type=int, default=40, help="Input neurons")
    p.add_argument("--tone_dur", type=int, default=50, help="Noise snippet duration")
    p.add_argument("--gap_dur", type=int, default=10, help="Inter-stimulus gap")
    p.add_argument(
        "--n_exposure", type=int, default=200, help="Exposure trials"
    )
    p.add_argument("--n_test", type=int, default=60, help="Test trials per type")
    p.add_argument("--eta_stdp", type=float, default=0.001, help="STDP rate")
    p.add_argument("--eta_ip", type=float, default=0.001, help="IP rate")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--out_dir",
        type=str,
        default="results/repeated_noise",
        help="Output directory",
    )
    return p.parse_args()


def main() -> None:
    """Entry point: run experiment(s) from CLI."""
    args = parse_args()

    for prob in args.prob_RN:
        cfg = NoiseExperimentConfig(
            N_E=args.N_E,
            N_U=args.N_U,
            tone_dur=args.tone_dur,
            gap_dur=args.gap_dur,
            n_exposure_trials=args.n_exposure,
            n_test_trials=args.n_test,
            prob_rn=prob,
            eta_stdp=args.eta_stdp,
            eta_ip=args.eta_ip,
            seed=args.seed,
            out_dir=args.out_dir,
        )

        exp = RepeatedNoiseExperiment(cfg)
        result = exp.run()

        out_path = Path(cfg.out_dir) / f"noise_pRN{prob:.2f}_seed{cfg.seed}.npz"
        RepeatedNoiseExperiment.save_results(result, out_path)

    print("\n  All experiments complete.")


if __name__ == "__main__":
    main()
