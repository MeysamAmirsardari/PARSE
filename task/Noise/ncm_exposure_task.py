#!/usr/bin/env python3
"""
ncm_exposure_task.py — NCM Repeated-Noise exposure paradigm for SORN.
=======================================================================

Implements the exact experimental protocol from:

    Lu, Fishbein, Liu, Zan, Dooling & Shamma.
    "Encoding Implicit Memory for Repeated Gaussian Noise in the
     Songbird Forebrain."  J. Neuroscience (draft).

Protocol (Session 1)
--------------------
- **N** (Noise):  100 presentations of 1 s WGN (fresh each trial).
- **RN** (Repeated Noise): 50 presentations of 0.5 s WGN ×2
  (fresh each trial).
- **FRN** (Frozen Repeated Noise): 50 presentations, identical
  across trials.
- **ISI**: 4 s in the paper → scaled to ``isi_steps`` SORN timesteps.
- All stimuli shuffled within session.
- Plasticity (STDP + IP + SN) is **active** throughout exposure.
- Optional **Short-Term Depression (STD)** toggle for biophysical
  habituation (``--enable_depression``).

Outputs
-------
A ``.npz`` file containing per-trial excitatory rasters **and**
per-trial input spectrograms (needed for TFS reconstruction
analysis), W_EE snapshots, and trial metadata.

Usage
-----
    python ncm_exposure_task.py --N_E 200 --seed 42
    python ncm_exposure_task.py --enable_depression --seed 42
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

# ── SORN imports ─────────────────────────────────────────────────────
_USE_NEW_API = False
_SORN_CLS = None
_SORN_PARAMS_CLS = None

try:
    from sorn.model import SORN as _SORN_new
    from sorn.config import SornParams as _SP
    _SORN_CLS = _SORN_new
    _SORN_PARAMS_CLS = _SP
    _USE_NEW_API = True
except ImportError:
    try:
        from model.SORN import SORN_Classic as _SORN_legacy  # type: ignore
        _SORN_CLS = _SORN_legacy
    except ImportError:
        pass

from noise_spectrogram import (
    SpectrogramConfig, NCMStimulusGenerator, TrialInfo,
)


# ──────────────────────────────────────────────────────────────────────
#  Experiment Configuration
# ──────────────────────────────────────────────────────────────────────

@dataclass
class NCMExposureConfig:
    """Full protocol configuration.

    Attributes
    ----------
    enable_depression : bool
        Activates multi-timescale Short-Term synaptic Depression
        (STD / HMS-SORN) in the SORN core, providing a biophysical
        mechanism for activity-dependent habituation.
    """
    N_E: int = 200
    n_mels: int = 64
    fs: int = 22050
    stim_dur: float = 1.0
    segment_dur: float = 0.5
    isi_steps: int = 50
    n_N: int = 100
    n_RN: int = 50
    n_FRN: int = 50
    eta_stdp: float = 0.0001
    eta_ip: float = 0.0001
    peak_rate: float = 0.4
    sparsity_fraction: float = 0.10
    enable_depression: bool = True
    seed: int = 42
    out_dir: str = "results/ncm_noise"
    verbose: bool = True


# ──────────────────────────────────────────────────────────────────────
#  Experiment Runner
# ──────────────────────────────────────────────────────────────────────

class NCMExposureExperiment:
    """Full NCM Repeated-Noise paradigm on SORN."""

    def __init__(self, cfg: NCMExposureConfig, sorn=None) -> None:
        self.cfg = cfg
        self._rng = np.random.RandomState(cfg.seed)

        if sorn is not None:
            self.sorn = sorn
        elif _SORN_CLS is not None:
            if _USE_NEW_API:
                params = _SORN_PARAMS_CLS(
                    N_E=cfg.N_E, N_U=cfg.n_mels,
                    eta_stdp=cfg.eta_stdp, eta_ip=cfg.eta_ip,
                    enable_std=cfg.enable_depression,
                    seed=cfg.seed,
                )
                self.sorn = _SORN_CLS(params)
                if cfg.verbose and cfg.enable_depression:
                    print("  [STD] Short-Term Depression ENABLED")
            else:
                self.sorn = _SORN_CLS(
                    N_E=cfg.N_E, N_U=cfg.n_mels,
                    eta_stdp=cfg.eta_stdp, eta_ip=cfg.eta_ip,
                    seed=cfg.seed,
                )
                if cfg.enable_depression and cfg.verbose:
                    print("  [STD] Warning: legacy API lacks STD support")
        else:
            raise ImportError("No SORN found. Pass via `sorn=`.")

        spec_cfg = SpectrogramConfig(
            fs=cfg.fs, stim_dur=cfg.stim_dur, segment_dur=cfg.segment_dur,
            n_mels=cfg.n_mels, peak_rate=cfg.peak_rate,
            sparsity_fraction=cfg.sparsity_fraction,
            seed=cfg.seed + 2000,
        )
        self.stim_gen = NCMStimulusGenerator(spec_cfg, N_E=cfg.N_E)

    def _build_schedule(self) -> List[str]:
        cfg = self.cfg
        types = ["N"] * cfg.n_N + ["RN"] * cfg.n_RN + ["FRN"] * cfg.n_FRN
        for _ in range(200):
            self._rng.shuffle(types)
            if all(not (types[i] == "FRN" and types[i-1] == "FRN")
                   for i in range(1, len(types))):
                return types
        return types

    def run_session1(self) -> Dict[str, object]:
        cfg = self.cfg
        schedule = self._build_schedule()
        n_trials = len(schedule)
        n_frames = self.stim_gen.n_frames
        isi = cfg.isi_steps

        if cfg.verbose:
            print("╔══════════════════════════════════════════════════════╗")
            print("║  NCM Exposure Paradigm — Session 1                  ║")
            print("╚══════════════════════════════════════════════════════╝")
            print(f"  N_E={cfg.N_E}  N_U={cfg.n_mels}  "
                  f"STD={'ON' if cfg.enable_depression else 'off'}  "
                  f"seed={cfg.seed}")
            print(f"  {cfg.n_N} N + {cfg.n_RN} RN + "
                  f"{cfg.n_FRN} FRN = {n_trials} trials")

        W_EE_pre = self.sorn.W_EE.copy()
        states_list: List[NDArray] = []
        inputs_list: List[NDArray] = []
        trials: List[TrialInfo] = []
        type_counts = {"N": 0, "RN": 0, "FRN": 0}
        frn_cum = 0
        global_step = 0
        t0 = time.time()

        for trial_idx, stype in enumerate(schedule):
            type_counts[stype] += 1
            if stype == "FRN":
                frn_cum += 1

            if stype == "N":
                _, _, spikes = self.stim_gen.generate_N()
            elif stype == "RN":
                _, _, spikes = self.stim_gen.generate_RN()
            else:
                _, _, spikes = self.stim_gen.generate_FRN()

            onset = global_step
            actual = min(n_frames, spikes.shape[0])
            trial_states = np.zeros((actual, cfg.N_E), dtype=np.float64)
            trial_input = spikes[:actual].copy()

            for t in range(actual):
                self.sorn.forward(spikes[t], plastic=True)
                trial_states[t] = self.sorn.x.copy()
            states_list.append(trial_states)
            inputs_list.append(trial_input)
            global_step += actual

            silence = self.stim_gen.silence(isi)
            for t in range(isi):
                self.sorn.forward(silence[t], plastic=True)
            global_step += isi

            trials.append(TrialInfo(
                trial_idx=trial_idx, stim_type=stype,
                onset_step=onset, offset_step=global_step,
                presentation_num=type_counts[stype],
                frn_cumulative=frn_cum if stype == "FRN" else 0,
            ))

            if cfg.verbose and (trial_idx + 1) % 25 == 0:
                print(f"  trial {trial_idx+1:>3}/{n_trials}  "
                      f"rate={self.sorn.x.mean():.4f}  "
                      f"({time.time()-t0:.1f}s)")

        W_EE_post = self.sorn.W_EE.copy()
        if cfg.verbose:
            print(f"  Session 1 done ({time.time()-t0:.1f}s, "
                  f"{global_step:,} steps)")

        return {
            "trial_states": states_list,
            "trial_inputs": inputs_list,
            "trials": trials, "schedule": schedule,
            "W_EE_pre": W_EE_pre, "W_EE_post": W_EE_post,
            "mask_EE": self.sorn.mask_EE.copy(),
            "frn_spec": self.stim_gen.frn_spectrogram,
            "frn_wav": self.stim_gen.frn_waveform,
            "n_frames": n_frames,
        }

    def run(self) -> Dict[str, object]:
        result = self.run_session1()
        result["config"] = self.cfg
        return result

    @staticmethod
    def save_results(result: Dict[str, object], path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        trials = result["trials"]
        cfg = result["config"]
        cfg_dict = {
            "N_E": cfg.N_E, "n_mels": cfg.n_mels, "fs": cfg.fs,
            "stim_dur": cfg.stim_dur, "segment_dur": cfg.segment_dur,
            "isi_steps": cfg.isi_steps, "n_N": cfg.n_N,
            "n_RN": cfg.n_RN, "n_FRN": cfg.n_FRN, "seed": cfg.seed,
            "peak_rate": cfg.peak_rate, "n_frames": result["n_frames"],
            "enable_depression": int(cfg.enable_depression),
            "sparsity_fraction": cfg.sparsity_fraction,
        }

        np.savez_compressed(
            path,
            trial_states=np.array(result["trial_states"]),
            trial_inputs=np.array(result["trial_inputs"]),
            trial_types=np.array([t.stim_type for t in trials], dtype="U3"),
            trial_pres_num=np.array(
                [t.presentation_num for t in trials], dtype=np.int32),
            trial_frn_cum=np.array(
                [t.frn_cumulative for t in trials], dtype=np.int32),
            schedule=np.array(result["schedule"], dtype="U3"),
            W_EE_pre=result["W_EE_pre"],
            W_EE_post=result["W_EE_post"],
            mask_EE=result["mask_EE"],
            frn_spec=result["frn_spec"],
            frn_wav=result["frn_wav"],
            **{f"cfg_{k}": v for k, v in cfg_dict.items()},
        )
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  [Saved] {path}  ({size_mb:.1f} MB)")
        return path.resolve()


# ── CLI ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="NCM Repeated-Noise Exposure on SORN",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--N_E", type=int, default=800)
    p.add_argument("--n_mels", type=int, default=64)
    p.add_argument("--n_N", type=int, default=400)
    p.add_argument("--n_RN", type=int, default=200)
    p.add_argument("--n_FRN", type=int, default=200)
    p.add_argument("--isi_steps", type=int, default=50)
    p.add_argument("--peak_rate", type=float, default=0.4)
    p.add_argument("--sparsity_fraction", type=float, default=0.10,
                   help="Fraction of top-k Mel channels allowed to fire.")
    p.add_argument("--enable_depression", action="store_true", default=True,
                   help="Enable multi-timescale Short-Term Depression (STD).")
    p.add_argument("--disable_depression", dest="enable_depression",
                   action="store_false",
                   help="Disable STD (not recommended for WGN stimuli).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="results/ncm_noise")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = NCMExposureConfig(
        N_E=args.N_E, n_mels=args.n_mels,
        n_N=args.n_N, n_RN=args.n_RN, n_FRN=args.n_FRN,
        isi_steps=args.isi_steps, peak_rate=args.peak_rate,
        sparsity_fraction=args.sparsity_fraction,
        enable_depression=args.enable_depression,
        seed=args.seed, out_dir=args.out_dir)
    exp = NCMExposureExperiment(cfg)
    result = exp.run()
    tag = "std" if cfg.enable_depression else "nostd"
    out = Path(cfg.out_dir) / f"ncm_session1_{tag}_seed{cfg.seed}.npz"
    NCMExposureExperiment.save_results(result, out)


if __name__ == "__main__":
    main()
