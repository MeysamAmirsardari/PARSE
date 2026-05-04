#!/usr/bin/env python3
"""
task/local_global/local_global_task.py
=======================================
Local-Global Oddball paradigm for SORN.

Sequences of 5 tones: xxxxx (same ending) or xxxxy (different ending).
Two runs with reversed standard/deviant roles.

All parameters are controlled via presets defined in ``config.py``.

Usage
-----
  python local_global_task.py --preset default
  python local_global_task.py --preset large_std --seed 7
  python local_global_task.py --list_presets
"""

from __future__ import annotations

import sys
import argparse
import pickle
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

_PROJECT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from sorn.model import SORN
from sorn.config import SornParams, STDParams

from task.local_global.config import (
    LocalGlobalConfig, get_preset, list_presets, PRESETS,
)


# ══════════════════════════════════════════════════════════════════
#  SEQUENCE DEFINITIONS (constant across presets)
# ══════════════════════════════════════════════════════════════════

SEQ_TONES = {
    "xxxxx": ["X", "X", "X", "X", "X"],
    "xxxxy": ["X", "X", "X", "X", "Y"],
}


# ══════════════════════════════════════════════════════════════════
#  INPUT ENCODING  (low coverage, 2 tones)
# ══════════════════════════════════════════════════════════════════

class ToneEncoder:
    """
    Sparse thalamocortical projection for two tones (X, Y).
    Low coverage: few input channels per tone + sparse W_EU.
    """

    def __init__(self, N_U: int, N_E: int,
                 channels_per_tone: int = 3,
                 projection_density: float = 0.03,
                 rng: np.random.RandomState = None):
        self.N_U, self.N_E = N_U, N_E
        rng = rng or np.random.RandomState()

        # 2 tones: X and Y — non-overlapping channel subsets
        all_ch = rng.permutation(N_U)
        cpt = channels_per_tone
        self.tone_channels = {
            "X": np.sort(all_ch[0 * cpt : 1 * cpt]),
            "Y": np.sort(all_ch[1 * cpt : 2 * cpt]),
        }

        # Thalamocortical projection (sparse)
        self.W_EU = (rng.random((N_U, N_E)) < projection_density).astype(np.float64)

        # Pre-compute cortical activation patterns
        self.patterns: Dict[str, NDArray] = {}
        for tone, chs in self.tone_channels.items():
            u = np.zeros(N_U)
            u[chs] = 1.0
            self.patterns[tone] = (u @ self.W_EU > 0).astype(np.float64)

    def encode(self, tone: str) -> NDArray:
        if tone == "silence":
            return np.zeros(self.N_E)
        return self.patterns[tone].copy()

    def coverage(self) -> Dict[str, float]:
        return {t: float(p.mean()) for t, p in self.patterns.items()}


# ══════════════════════════════════════════════════════════════════
#  SEQUENCE GENERATOR
# ══════════════════════════════════════════════════════════════════

def generate_seq_inputs(seq_type: str, encoder: ToneEncoder,
                        cfg: LocalGlobalConfig) -> Tuple[NDArray, List[Dict]]:
    """
    Generate input array and tone-onset events for one sequence.

    Returns
    -------
    inputs : (cfg.seq_steps, N_E)
    events : list of dicts with onset metadata
    """
    tones = SEQ_TONES[seq_type]
    N_E = encoder.N_E
    inputs = np.zeros((cfg.seq_steps, N_E))
    events = []

    t = 0
    for ti, tone in enumerate(tones):
        onset = t
        events.append({
            "t_local": onset,
            "tone": tone,
            "tone_pos": ti,
            "seq_type": seq_type,
        })
        # Tone ON
        for _ in range(cfg.tone_dur):
            inputs[t] = encoder.encode(tone)
            t += 1
        # Gap (except after last tone)
        if ti < len(tones) - 1:
            for _ in range(cfg.tone_gap):
                inputs[t] = encoder.encode("silence")
                t += 1

    return inputs, events


def generate_gap_inputs(encoder: ToneEncoder,
                        cfg: LocalGlobalConfig) -> NDArray:
    """Inter-sequence silence."""
    return np.zeros((cfg.seq_gap, encoder.N_E))


# ══════════════════════════════════════════════════════════════════
#  MEMBRANE POTENTIAL HELPER
# ══════════════════════════════════════════════════════════════════

def compute_potential(sorn: SORN, u: NDArray) -> NDArray:
    """Pre-threshold excitatory membrane potential."""
    return sorn.W_EE @ sorn.x - sorn.W_EI @ sorn.y + u - sorn.T_E


# ══════════════════════════════════════════════════════════════════
#  SINGLE-RUN EXECUTOR
# ══════════════════════════════════════════════════════════════════

def _run_phase(sorn: SORN, encoder: ToneEncoder,
               cfg: LocalGlobalConfig,
               seq_list: List[Tuple[str, Dict]],
               plastic: bool = True,
               verbose_label: str = "") -> Tuple[List, List, List, List, List, List]:
    """
    Present a list of sequences and collect onset data.

    Parameters
    ----------
    seq_list : [(seq_type, extra_meta), ...]
    plastic  : whether SORN plasticity is ON

    Returns
    -------
    onset_states, onset_pre_states, onset_pots, onset_meta,
    all_states, all_meta
    """
    onset_states     = []
    onset_pre_states = []
    onset_pots       = []
    onset_meta       = []
    all_states       = []
    all_meta         = []
    global_t = 0

    for si, (seq_type, extra) in enumerate(seq_list):
        inp, events = generate_seq_inputs(seq_type, encoder, cfg)

        for ev in events:
            ev.update(extra)
            ev["seq_idx"] = si

        onset_set = {ev["t_local"] for ev in events}
        ev_map    = {ev["t_local"]: ev for ev in events}

        for t in range(len(inp)):
            # Capture pre-state and potential BEFORE update
            if t in onset_set:
                pre = sorn.pseudo_state().copy()
                pot = compute_potential(sorn, inp[t])

            state = sorn.forward(inp[t], plastic=plastic)

            if t in onset_set:
                ev = ev_map[t]
                ev["global_t"] = global_t
                onset_states.append(state.copy())
                onset_pre_states.append(pre)
                onset_pots.append(pot.copy())
                onset_meta.append(ev)

            all_states.append(state.copy())
            all_meta.append({
                "global_t": global_t, "seq_type": seq_type,
                "t_in_seq": t, "seq_idx": si,
            })
            global_t += 1

        # Inter-sequence gap (except after last)
        if si < len(seq_list) - 1:
            gap = generate_gap_inputs(encoder, cfg)
            for t in range(len(gap)):
                state = sorn.forward(gap[t], plastic=plastic)
                all_states.append(state.copy())
                all_meta.append({
                    "global_t": global_t, "seq_type": "gap",
                    "t_in_seq": -1, "seq_idx": si,
                })
                global_t += 1

        if verbose_label and (si + 1) % 50 == 0:
            print(f"    {verbose_label}: seq {si+1}/{len(seq_list)}  "
                  f"rate={sorn.excitatory_rate:.4f}")

    return (onset_states, onset_pre_states, onset_pots, onset_meta,
            all_states, all_meta)


# ══════════════════════════════════════════════════════════════════
#  EXPERIMENT
# ══════════════════════════════════════════════════════════════════

def run_experiment(cfg: LocalGlobalConfig = None,
                   verbose: bool = True) -> Path:
    """
    Run the full local-global oddball experiment from a config preset.

    Parameters
    ----------
    cfg : LocalGlobalConfig
        Preset configuration (use ``get_preset()``).  Defaults to ``default()``.
    verbose : bool
        Print progress.

    Returns
    -------
    Path to the saved ``.npz`` results file.
    """
    if cfg is None:
        cfg = get_preset("default")

    N_E = cfg.N_E
    N_U = cfg.N_U
    seed = cfg.seed

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    rng = np.random.RandomState(seed)

    # ── Create SORN ──────────────────────────────────────────
    std_params = None
    if cfg.enable_std:
        std_params = STDParams(
            tau=cfg.std_tau,
            weights=cfg.std_weights,
            U=cfg.std_U,
            dt=cfg.std_dt,
        )

    params = SornParams(
        N_E=N_E, N_U=N_U,
        eta_stdp=cfg.eta_stdp, eta_ip=cfg.eta_ip,
        lambda_W=cfg.lambda_W,
        sp_enable=cfg.sp_enable, sp_interval=cfg.sp_interval,
        enable_std=cfg.enable_std,
        std_params=std_params,
        seed=seed,
    )
    sorn = SORN(params)

    # ── Ablate inhibition if requested (train-time) ───────
    if cfg.ablate_inhibition:
        sorn.W_EI[:] = 0.0
        sorn.W_IE[:] = 0.0

    encoder = ToneEncoder(N_U, N_E, cfg.channels_per_tone,
                           cfg.projection_density,
                           np.random.RandomState(seed + 100))

    if verbose:
        cov = encoder.coverage()
        print(f"\n{'#'*60}")
        print(f"  LOCAL-GLOBAL ODDBALL — SORN  [{cfg.name}]")
        print(f"{'#'*60}")
        print(f"  N_E={N_E}  N_U={N_U}  ch/tone={cfg.channels_per_tone}  "
              f"proj_dens={cfg.projection_density}")
        print(f"  Coverage: X={cov['X']:.3f}  Y={cov['Y']:.3f}")
        print(f"  eta_STDP={cfg.eta_stdp}  eta_IP={cfg.eta_ip}")
        print(f"  STD={'ON  U='+str(cfg.std_U) if cfg.enable_std else 'OFF'}")
        if cfg.enable_std:
            print(f"  STD tau={cfg.std_tau}  w={cfg.std_weights}")
        print(f"  Tone={cfg.tone_dur}ms  ToneGap={cfg.tone_gap}ms  "
              f"SeqGap={cfg.seq_gap}ms  SeqLen={cfg.seq_steps}ms")
        print(f"  Hab={cfg.n_hab}  Test={cfg.n_test} "
              f"({cfg.frac_std*100:.0f}% std / "
              f"{(1-cfg.frac_std)*100:.0f}% dev)")
        print(f"  Plasticity: ALWAYS ON")
        if cfg.ablate_inhibition:
            print(f"  ** INHIBITION ABLATED (train-time) **")

    # ══════════════════════════════════════════════════════════
    #  DYNAMICS RECORDER
    # ══════════════════════════════════════════════════════════
    dyn = {
        "snap_steps": [],       # step index of each snapshot
        "snap_phase": [],       # "warmup" / "hab1" / "test1" / ...
        "snap_rate_E": [],      # excitatory firing rate
        "snap_rate_I": [],      # inhibitory firing rate
        "snap_T_E_mean": [],    # mean excitatory threshold
        "snap_T_E_std": [],     # std excitatory threshold
        "snap_W_EE_mean": [],   # mean active W_EE weight
        "snap_W_EE_std": [],    # std active W_EE weight
        "snap_W_EE_sparsity": [],  # fraction of zero weights
        "snap_eig_top5": [],    # top 5 eigenvalues of W_EE (real part)
        "snap_W_EE_full": [],   # full W_EE matrix (sampled less often)
        "snap_T_E_full": [],    # full T_E vector
    }
    # Save full matrices every Nth snapshot to control file size
    _full_save_every = max(1, 20_000 // max(cfg.dynamics_interval, 1))
    _snap_count = [0]  # mutable counter
    _global_step = [0]

    def _record_snapshot(sorn_ref: SORN, phase: str, force_full: bool = False):
        """Record a dynamics snapshot from the given SORN."""
        if not cfg.record_dynamics:
            return
        dyn["snap_steps"].append(_global_step[0])
        dyn["snap_phase"].append(phase)
        dyn["snap_rate_E"].append(float(sorn_ref.x.mean()))
        dyn["snap_rate_I"].append(float(sorn_ref.y.mean()))
        dyn["snap_T_E_mean"].append(float(sorn_ref.T_E.mean()))
        dyn["snap_T_E_std"].append(float(sorn_ref.T_E.std()))

        active = sorn_ref.W_EE[sorn_ref.mask_EE > 0]
        if len(active) > 0:
            dyn["snap_W_EE_mean"].append(float(active.mean()))
            dyn["snap_W_EE_std"].append(float(active.std()))
        else:
            dyn["snap_W_EE_mean"].append(0.0)
            dyn["snap_W_EE_std"].append(0.0)
        total = sorn_ref.W_EE.size
        dyn["snap_W_EE_sparsity"].append(
            1.0 - float((sorn_ref.mask_EE > 0).sum()) / max(total, 1))

        # Top eigenvalues (real part of W_EE)
        try:
            eigs = np.linalg.eigvals(sorn_ref.W_EE)
            top5 = np.sort(np.real(eigs))[-5:][::-1]
            dyn["snap_eig_top5"].append(top5.tolist())
        except Exception:
            dyn["snap_eig_top5"].append([0.0] * 5)

        # Full matrices (sparse saves)
        if force_full or (_snap_count[0] % _full_save_every == 0):
            dyn["snap_W_EE_full"].append(sorn_ref.W_EE.copy())
            dyn["snap_T_E_full"].append(sorn_ref.T_E.copy())
        _snap_count[0] += 1

    # Initial snapshot
    _record_snapshot(sorn, "init", force_full=True)

    # ══════════════════════════════════════════════════════════
    #  PHASE 0: WARMUP  (random tone sequences, plasticity ON)
    # ══════════════════════════════════════════════════════════
    if verbose:
        print(f"\n  Phase 0: Warmup ({cfg.warmup_steps:,} steps)...")
        t0 = time.time()

    steps_done = 0
    _next_snap = cfg.dynamics_interval
    while steps_done < cfg.warmup_steps:
        # Random 5-tone sequence (each position random X or Y)
        random_tones = [rng.choice(["X", "Y"]) for _ in range(cfg.n_tones)]
        for ti, tone in enumerate(random_tones):
            for _ in range(cfg.tone_dur):
                u = encoder.encode(tone)
                sorn.forward(u, plastic=True)
                steps_done += 1
                _global_step[0] += 1
                if cfg.record_dynamics and steps_done >= _next_snap:
                    _record_snapshot(sorn, "warmup")
                    _next_snap += cfg.dynamics_interval
                if steps_done >= cfg.warmup_steps:
                    break
            if steps_done >= cfg.warmup_steps:
                break
            if ti < cfg.n_tones - 1:
                for _ in range(cfg.tone_gap):
                    sorn.forward(np.zeros(N_E), plastic=True)
                    steps_done += 1
                    _global_step[0] += 1
                    if cfg.record_dynamics and steps_done >= _next_snap:
                        _record_snapshot(sorn, "warmup")
                        _next_snap += cfg.dynamics_interval
                    if steps_done >= cfg.warmup_steps:
                        break
        if steps_done >= cfg.warmup_steps:
            break
        # Gap between random sequences
        for _ in range(cfg.seq_gap):
            sorn.forward(np.zeros(N_E), plastic=True)
            steps_done += 1
            _global_step[0] += 1
            if cfg.record_dynamics and steps_done >= _next_snap:
                _record_snapshot(sorn, "warmup")
                _next_snap += cfg.dynamics_interval
            if steps_done >= cfg.warmup_steps:
                break
        if verbose and steps_done % 10_000 < (cfg.seq_steps + cfg.seq_gap):
            print(f"    step {steps_done:>7,}  rate={sorn.excitatory_rate:.4f}")

    # Post-warmup snapshot
    _record_snapshot(sorn, "warmup_end", force_full=True)

    if verbose:
        print(f"  Warmup done in {time.time()-t0:.1f}s")

    # ══════════════════════════════════════════════════════════
    #  BUILD SUB-POPULATION MASKS (from warmed-up state)
    # ══════════════════════════════════════════════════════════
    if verbose:
        print(f"\n  Building sub-population masks...")

    # Present each tone multiple times and record membrane potentials
    pots_X, pots_Y = [], []
    probe = sorn.clone()  # non-destructive probe
    for _ in range(20):
        u_x = encoder.encode("X")
        pots_X.append(compute_potential(probe, u_x).copy())
        probe.forward(u_x, plastic=False)
        for _ in range(10):
            probe.forward(np.zeros(N_E), plastic=False)
        u_y = encoder.encode("Y")
        pots_Y.append(compute_potential(probe, u_y).copy())
        probe.forward(u_y, plastic=False)
        for _ in range(10):
            probe.forward(np.zeros(N_E), plastic=False)

    mean_X = np.array(pots_X).mean(axis=0)
    mean_Y = np.array(pots_Y).mean(axis=0)
    sel_X = mean_X - mean_Y
    sel_Y = mean_Y - mean_X

    k_mask = max(1, int(0.20 * N_E))
    mask_X = np.zeros(N_E, dtype=bool)
    mask_Y = np.zeros(N_E, dtype=bool)
    mask_X[np.argsort(sel_X)[-k_mask:]] = True
    mask_Y[np.argsort(sel_Y)[-k_mask:]] = True

    if verbose:
        print(f"  |mask_X|={mask_X.sum()}, |mask_Y|={mask_Y.sum()}, "
              f"overlap={int((mask_X & mask_Y).sum())}")

    # ══════════════════════════════════════════════════════════
    #  SAVE CHECKPOINT (shared starting state for both runs)
    # ══════════════════════════════════════════════════════════
    checkpoint = sorn.state_dict()

    N_HAB = cfg.n_hab
    N_TEST = cfg.n_test
    FRAC_STD = cfg.frac_std

    # ══════════════════════════════════════════════════════════
    #  RUN 1: standard=xxxxx, deviant=xxxxy
    # ══════════════════════════════════════════════════════════
    if verbose:
        print(f"\n{'='*50}")
        print(f"  RUN 1: standard=xxxxx, deviant=xxxxy")
        print(f"{'='*50}")

    sorn1 = SORN(params)
    sorn1.load_state_dict(checkpoint)

    # -- Habituation --
    if verbose:
        print(f"  Habituation ({N_HAB}x xxxxx)...")
    hab1_list = [("xxxxx", {"phase": "hab", "is_standard": True,
                             "is_deviant": False})
                 for _ in range(N_HAB)]
    (h1_os, h1_ops, h1_opt, h1_om,
     _, _) = _run_phase(sorn1, encoder, cfg, hab1_list, plastic=True)
    _record_snapshot(sorn1, "hab1_end", force_full=True)

    # -- Test --
    n_std = int(N_TEST * FRAC_STD)   # 200
    n_dev = N_TEST - n_std            # 50
    test1_types = (["xxxxx"] * n_std + ["xxxxy"] * n_dev)
    perm1 = rng.permutation(N_TEST)
    test1_list = []
    for i in perm1:
        st = test1_types[i]
        is_std = (st == "xxxxx")
        test1_list.append((st, {
            "phase": "test", "is_standard": is_std,
            "is_deviant": not is_std,
        }))

    if verbose:
        print(f"  Test ({N_TEST} seqs: {n_std} std + {n_dev} dev)...")
        t0 = time.time()

    (t1_os, t1_ops, t1_opt, t1_om,
     t1_as, t1_am) = _run_phase(sorn1, encoder, cfg, test1_list, plastic=True,
                                  verbose_label="Run1")

    _record_snapshot(sorn1, "test1_end", force_full=True)

    if verbose:
        print(f"  Run 1 done in {time.time()-t0:.1f}s  "
              f"({len(t1_om)} onsets)")

    # ══════════════════════════════════════════════════════════
    #  RUN 2: standard=xxxxy, deviant=xxxxx
    # ══════════════════════════════════════════════════════════
    if verbose:
        print(f"\n{'='*50}")
        print(f"  RUN 2: standard=xxxxy, deviant=xxxxx")
        print(f"{'='*50}")

    sorn2 = SORN(params)
    sorn2.load_state_dict(checkpoint)

    # -- Habituation --
    if verbose:
        print(f"  Habituation ({N_HAB}x xxxxy)...")
    hab2_list = [("xxxxy", {"phase": "hab", "is_standard": True,
                             "is_deviant": False})
                 for _ in range(N_HAB)]
    (h2_os, h2_ops, h2_opt, h2_om,
     _, _) = _run_phase(sorn2, encoder, cfg, hab2_list, plastic=True)
    _record_snapshot(sorn2, "hab2_end", force_full=True)

    # -- Test --
    test2_types = (["xxxxy"] * n_std + ["xxxxx"] * n_dev)
    perm2 = rng.permutation(N_TEST)
    test2_list = []
    for i in perm2:
        st = test2_types[i]
        is_std = (st == "xxxxy")
        test2_list.append((st, {
            "phase": "test", "is_standard": is_std,
            "is_deviant": not is_std,
        }))

    if verbose:
        print(f"  Test ({N_TEST} seqs: {n_std} std + {n_dev} dev)...")
        t0 = time.time()

    (t2_os, t2_ops, t2_opt, t2_om,
     t2_as, t2_am) = _run_phase(sorn2, encoder, cfg, test2_list, plastic=True,
                                  verbose_label="Run2")

    _record_snapshot(sorn2, "test2_end", force_full=True)

    if verbose:
        print(f"  Run 2 done in {time.time()-t0:.1f}s  "
              f"({len(t2_om)} onsets)")

    # ══════════════════════════════════════════════════════════
    #  SAVE
    # ══════════════════════════════════════════════════════════

    def _pack_onset(states, pre_states, pots, meta, prefix):
        """Pack onset data into a dict with prefixed keys."""
        n = len(meta)
        d = {}
        d[f"{prefix}_onset_states"]     = np.array(states)
        d[f"{prefix}_onset_pre_states"] = np.array(pre_states)
        d[f"{prefix}_onset_pots"]       = np.array(pots)
        d[f"{prefix}_meta_seq_idx"]     = np.array([m["seq_idx"]      for m in meta])
        d[f"{prefix}_meta_tone_pos"]    = np.array([m["tone_pos"]     for m in meta])
        d[f"{prefix}_meta_tone"]        = np.array([m["tone"]         for m in meta])
        d[f"{prefix}_meta_seq_type"]    = np.array([m["seq_type"]     for m in meta])
        d[f"{prefix}_meta_is_standard"] = np.array([m["is_standard"]  for m in meta])
        d[f"{prefix}_meta_is_deviant"]  = np.array([m["is_deviant"]   for m in meta])
        d[f"{prefix}_meta_phase"]       = np.array([m["phase"]        for m in meta])
        d[f"{prefix}_meta_global_t"]    = np.array([m["global_t"]     for m in meta])
        return d

    sd = {
        # Experiment params
        "preset": cfg.name,
        "N_E": N_E, "N_U": N_U,
        "channels_per_tone": cfg.channels_per_tone,
        "projection_density": cfg.projection_density,
        "warmup_steps": cfg.warmup_steps, "seed": seed,
        "eta_stdp": cfg.eta_stdp, "eta_ip": cfg.eta_ip,
        "enable_std": cfg.enable_std,
        "std_U": cfg.std_U if cfg.enable_std else 0.0,
        "ablate_inhibition": cfg.ablate_inhibition,
        "TONE_DUR": cfg.tone_dur, "TONE_GAP": cfg.tone_gap,
        "SEQ_GAP": cfg.seq_gap, "SEQ_STEPS": cfg.seq_steps,
        "N_TONES": cfg.n_tones, "N_HAB": N_HAB, "N_TEST": N_TEST,
        # Sub-population masks (shared)
        "mask_X": mask_X, "mask_Y": mask_Y,
        # Encoder
        "pattern_X": encoder.patterns["X"],
        "pattern_Y": encoder.patterns["Y"],
        "W_EU": encoder.W_EU,
        # Final network states (for post-hoc ablation / mechanistic analysis)
        "run1_W_EE": sorn1.W_EE.copy(),
        "run1_mask_EE": sorn1.mask_EE.copy(),
        "run1_W_EI": sorn1.W_EI.copy(),
        "run1_W_IE": sorn1.W_IE.copy(),
        "run1_T_E": sorn1.T_E.copy(),
        "run1_T_I": sorn1.T_I.copy(),
        "run2_W_EE": sorn2.W_EE.copy(),
        "run2_mask_EE": sorn2.mask_EE.copy(),
        "run2_W_EI": sorn2.W_EI.copy(),
        "run2_W_IE": sorn2.W_IE.copy(),
        "run2_T_E": sorn2.T_E.copy(),
        "run2_T_I": sorn2.T_I.copy(),
        # Pre-learning checkpoint
        "checkpoint_W_EE": checkpoint["W_EE"],
        "checkpoint_T_E": checkpoint["T_E"],
    }

    # Run 1 — test phase
    sd.update(_pack_onset(t1_os, t1_ops, t1_opt, t1_om, "run1"))
    # Run 1 — habituation
    sd.update(_pack_onset(h1_os, h1_ops, h1_opt, h1_om, "run1_hab"))
    # Run 1 — full trajectory
    sd["run1_all_states"]    = np.array(t1_as)
    sd["run1_all_seq_types"] = np.array([m["seq_type"] for m in t1_am])
    sd["run1_all_seq_idx"]   = np.array([m["seq_idx"]  for m in t1_am])

    # Run 2 — test phase
    sd.update(_pack_onset(t2_os, t2_ops, t2_opt, t2_om, "run2"))
    # Run 2 — habituation
    sd.update(_pack_onset(h2_os, h2_ops, h2_opt, h2_om, "run2_hab"))
    # Run 2 — full trajectory
    sd["run2_all_states"]    = np.array(t2_as)
    sd["run2_all_seq_types"] = np.array([m["seq_type"] for m in t2_am])
    sd["run2_all_seq_idx"]   = np.array([m["seq_idx"]  for m in t2_am])

    # ── Learning dynamics ────────────────────────────────────
    if cfg.record_dynamics and dyn["snap_steps"]:
        sd["dyn_snap_steps"]       = np.array(dyn["snap_steps"])
        sd["dyn_snap_phase"]       = np.array(dyn["snap_phase"])
        sd["dyn_rate_E"]           = np.array(dyn["snap_rate_E"])
        sd["dyn_rate_I"]           = np.array(dyn["snap_rate_I"])
        sd["dyn_T_E_mean"]         = np.array(dyn["snap_T_E_mean"])
        sd["dyn_T_E_std"]          = np.array(dyn["snap_T_E_std"])
        sd["dyn_W_EE_mean"]        = np.array(dyn["snap_W_EE_mean"])
        sd["dyn_W_EE_std"]         = np.array(dyn["snap_W_EE_std"])
        sd["dyn_W_EE_sparsity"]    = np.array(dyn["snap_W_EE_sparsity"])
        sd["dyn_eig_top5"]         = np.array(dyn["snap_eig_top5"])
        if dyn["snap_W_EE_full"]:
            sd["dyn_W_EE_full"]    = np.array(dyn["snap_W_EE_full"])
            sd["dyn_T_E_full"]     = np.array(dyn["snap_T_E_full"])
        if verbose:
            print(f"  Dynamics: {len(dyn['snap_steps'])} snapshots, "
                  f"{len(dyn['snap_W_EE_full'])} full matrices")

    fname = f"local_global_{cfg.tag}_{ts}.npz"
    sp = out / fname
    np.savez_compressed(str(sp), **sd)
    # Save full state_dicts as pickle (for post-hoc ablation experiments)
    pkl_path = sp.with_suffix(".state.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({
            "params": params,
            "checkpoint": checkpoint,
            "run1_state": sorn1.state_dict(),
            "run2_state": sorn2.state_dict(),
            "encoder_patterns": {"X": encoder.patterns["X"],
                                 "Y": encoder.patterns["Y"]},
            "encoder_W_EU": encoder.W_EU,
            "mask_X": mask_X, "mask_Y": mask_Y,
            "cfg_name": cfg.name,
        }, f)

    if verbose:
        print(f"\n  Saved → {sp}  ({sp.stat().st_size/1e6:.1f} MB)")
        print(f"  State → {pkl_path}  ({pkl_path.stat().st_size/1e6:.1f} MB)")
        print(f"{'#'*60}\n")
    return sp


def main():
    ap = argparse.ArgumentParser(
        description="Local-Global Oddball — SORN experiment runner",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("--preset", type=str, default="default_noinh",
                    help=("Configuration preset.  Available:\n"
                          "  small, default, large        (no STD)\n"
                          "  small_std, default_std, large_std  (with STD)"))
    ap.add_argument("--seed", type=int, default=None,
                    help="Override seed from preset")
    ap.add_argument("--output", type=str, default=None,
                    help="Override output directory")
    ap.add_argument("--list_presets", action="store_true",
                    help="Print all presets and exit")
    a = ap.parse_args()

    if a.list_presets:
        list_presets()
        return

    cfg = get_preset(a.preset)

    # Allow CLI overrides on top of the frozen preset
    overrides = {}
    if a.seed is not None:
        overrides["seed"] = a.seed
    if a.output is not None:
        overrides["output_dir"] = a.output
    if overrides:
        cfg = LocalGlobalConfig(**{
            **{f.name: getattr(cfg, f.name)
               for f in cfg.__dataclass_fields__.values()},
            **overrides,
        })

    sp = run_experiment(cfg)
    print(f"Analyse: python analyze_local_global.py --npz_path {sp} "
          f"--preset {cfg.name}")


if __name__ == "__main__":
    main()
