#!/usr/bin/env python3
"""
task/roving_hierarchical/roving_task.py
========================================
Roving Oddball paradigm using the hierarchical auditory cortex model.

This implements the *same* roving oddball paradigm as the single-area
version (task/roving/roving_task.py), but runs it through the two-area
hierarchical model (A1 → PEG) with predictive coding dynamics.

Paradigm
--------
  Three 3-tone words:  ABC, ABD, ABE  (five distinct tones: A B C D E)
  Blocks of 15 consecutive repetitions of the same word.
  Block order: constrained random (no consecutive same-word blocks).
  Plasticity: ALWAYS ON — both A1 and PEG are continuously learning.

Timing (dt = 1 ms)
-------------------
  Tone duration      : 180 ms
  Inter-tone gap     : 0 ms  (tones are abutting)
  Inter-sequence gap : 1000 ms
  Sequence length    : 540 ms  (3 × 180)

Saved data
----------
  Per-area data (A1 and PEG separately):
    a1_states   : (n_seqs, seq_steps, N_E_a1)    uint8   binary firing
    peg_states  : (n_seqs, seq_steps, N_E_peg)   uint8   binary firing

  Inter-area signals:
    pred_error  : (n_seqs, seq_steps, N_E_a1)    float32 forward signal
    prediction  : (n_seqs, seq_steps, N_E_a1)    float32 backward signal

  Metadata:
    seq_block, seq_rep, seq_word, block_order
    onset_* : tone-onset level data

  Network state:
    a1_W_EE, peg_W_EE, W_forward, W_backward, etc.

Usage
-----
  python roving_task.py                           # default preset
  python roving_task.py --preset small_std
  python roving_task.py --preset large --seed 99
"""

from __future__ import annotations

import sys
import argparse
import time
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

_PROJECT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from model.auditory_cortex import AuditoryCortex
from model.hierarchical_config import HierarchicalConfig
from task.roving_hierarchical.config import (
    RovingHierarchicalConfig, get_preset, list_presets,
)


# ══════════════════════════════════════════════════════════════════
#  BLOCK ORDER GENERATION
# ══════════════════════════════════════════════════════════════════

def generate_block_order(cfg: RovingHierarchicalConfig,
                         rng: np.random.RandomState) -> List[str]:
    """Constrained random order: no two consecutive blocks of the same word."""
    counts = {w: cfg.n_blocks_per_word for w in cfg.words}
    order: List[str] = []
    while sum(counts.values()) > 0:
        available = [w for w in cfg.words if counts[w] > 0]
        if order:
            no_repeat = [w for w in available if w != order[-1]]
            if no_repeat:
                available = no_repeat
        w = available[rng.randint(len(available))]
        order.append(w)
        counts[w] -= 1
    return order


# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════

def get_tone_at_step(t: int, word_type: str, cfg: RovingHierarchicalConfig) -> str:
    """Return the tone character active at step t within a sequence.

    t is relative to the *stimulus* start (not the recording window).
    """
    tones = list(word_type)
    slot = cfg.tone_slot
    if t < 0 or t >= cfg.stim_steps:
        return "silence"
    tone_pos = min(t // slot, len(tones) - 1)
    offset = t - tone_pos * slot
    if offset < cfg.tone_dur:
        return tones[tone_pos]
    return "silence"


# ══════════════════════════════════════════════════════════════════
#  EXPERIMENT
# ══════════════════════════════════════════════════════════════════

def run_experiment(cfg: RovingHierarchicalConfig, verbose: bool = True) -> Path:
    """Run the full roving oddball experiment with hierarchical model.

    Returns the path to the saved .npz file.
    """
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    rng = np.random.RandomState(cfg.seed)

    # ── Build hierarchical model ─────────────────────────────
    model = AuditoryCortex(cfg.model_cfg)

    # Apply ablations
    if cfg.ablate_backward:
        model.ablate_backward()
    if cfg.ablate_a1_inhibition:
        model.ablate_a1_inhibition()
    if cfg.ablate_peg_inhibition:
        model.ablate_peg_inhibition()

    N_E_a1 = model.a1.N_E
    N_E_peg = model.peg.N_E
    seq_steps = cfg.seq_steps
    stim_steps = cfg.stim_steps
    pre_stim = cfg.pre_stim_ms
    post_stim = cfg.post_stim_ms
    tone_onsets = cfg.tone_onsets

    if verbose:
        print(f"\n{'#' * 70}")
        print(f"  ROVING ODDBALL — HIERARCHICAL (A1 + PEG)  [{cfg.name}]")
        print(f"{'#' * 70}")
        print(model.summary())
        print(f"  Tone={cfg.tone_dur}ms  Gap={cfg.tone_gap}ms  "
              f"SeqGap={cfg.seq_gap}ms  StimLen={stim_steps}ms")
        print(f"  Recording: {pre_stim}ms pre + {stim_steps}ms stim + "
              f"{post_stim}ms post = {seq_steps}ms total")
        print(f"  Words: {cfg.words}  Blocks/word={cfg.n_blocks_per_word}  "
              f"Reps={cfg.n_reps_per_block}")
        print(f"  Ablations: back={'OFF' if cfg.ablate_backward else 'ON'}  "
              f"A1_inh={'OFF' if cfg.ablate_a1_inhibition else 'ON'}  "
              f"PEG_inh={'OFF' if cfg.ablate_peg_inhibition else 'ON'}")
        print(f"  Plasticity: ALWAYS ON (both areas)")

    # ══════════════════════════════════════════════════════════
    #  PHASE 0: WARMUP
    # ══════════════════════════════════════════════════════════
    if verbose:
        print(f"\n  Phase 0: Warmup ({cfg.warmup_steps:,} steps)...")
        t0 = time.time()

    steps_done = 0
    word_cycle = list(cfg.words)
    wi = 0
    while steps_done < cfg.warmup_steps:
        word = word_cycle[wi % len(word_cycle)]
        wi += 1
        # Play one sequence (stimulus only during warmup)
        for t in range(stim_steps):
            tone = get_tone_at_step(t, word, cfg)
            model.forward(tone, plastic=True)
            steps_done += 1
            if steps_done >= cfg.warmup_steps:
                break
        if steps_done >= cfg.warmup_steps:
            break
        # Inter-sequence gap
        for _ in range(cfg.seq_gap):
            model.forward_silent(plastic=True)
            steps_done += 1
            if steps_done >= cfg.warmup_steps:
                break
        if verbose and steps_done % 10_000 < (stim_steps + cfg.seq_gap):
            r = model.rates()
            print(f"    step {steps_done:>7,}  "
                  f"A1_E={r['a1_exc']:.4f}  PEG_E={r['peg_exc']:.4f}")

    if verbose:
        r = model.rates()
        print(f"  Warmup done in {time.time() - t0:.1f}s  "
              f"A1_E={r['a1_exc']:.4f}  PEG_E={r['peg_exc']:.4f}")

    # Save checkpoint (post-warmup state)
    checkpoint = model.state_dict()

    # ══════════════════════════════════════════════════════════
    #  PHASE 1: BUILD SUB-POPULATION MASKS
    # ══════════════════════════════════════════════════════════
    if verbose:
        print(f"\n  Building sub-population masks (5 reps × each word)...")

    stim_tone_onsets = [i * cfg.tone_slot for i in range(cfg.n_tones_per_seq)]

    # Collect A1 and PEG states at 3rd tone onset
    hab_a1 = {tone: [] for tone in cfg.tones}
    hab_peg = {tone: [] for tone in cfg.tones}
    for word in cfg.words:
        for _ in range(5):
            for t in range(stim_steps):
                tone = get_tone_at_step(t, word, cfg)
                result = model.forward(tone, plastic=True)
                if t == stim_tone_onsets[-1]:
                    hab_a1[tone].append(result["a1_x"].copy())
                    hab_peg[tone].append(result["peg_x"].copy())
            # gap
            for _ in range(cfg.seq_gap):
                model.forward_silent(plastic=True)

    # Build masks for A1 and PEG: top 20% selective neurons per tone
    k_mask_a1 = max(1, int(0.20 * N_E_a1))
    k_mask_peg = max(1, int(0.20 * N_E_peg))
    masks_a1 = {}
    masks_peg = {}
    for tone in ("C", "D", "E"):
        others = [t for t in ("C", "D", "E") if t != tone]
        # A1 masks
        if hab_a1[tone]:
            mean_resp = np.mean(hab_a1[tone], axis=0)
            mean_other = np.mean(
                [np.mean(hab_a1[t], axis=0) for t in others
                 if hab_a1[t]], axis=0)
            sel = mean_resp - mean_other
            mask = np.zeros(N_E_a1, dtype=bool)
            mask[np.argsort(sel)[-k_mask_a1:]] = True
            masks_a1[tone] = mask
        else:
            masks_a1[tone] = np.zeros(N_E_a1, dtype=bool)

        # PEG masks
        if hab_peg[tone]:
            mean_resp = np.mean(hab_peg[tone], axis=0)
            mean_other = np.mean(
                [np.mean(hab_peg[t], axis=0) for t in others
                 if hab_peg[t]], axis=0)
            sel = mean_resp - mean_other
            mask = np.zeros(N_E_peg, dtype=bool)
            mask[np.argsort(sel)[-k_mask_peg:]] = True
            masks_peg[tone] = mask
        else:
            masks_peg[tone] = np.zeros(N_E_peg, dtype=bool)

    if verbose:
        for tone in ("C", "D", "E"):
            print(f"    {tone}: A1={masks_a1[tone].sum()} neurons  "
                  f"PEG={masks_peg[tone].sum()} neurons")

    # ══════════════════════════════════════════════════════════
    #  PHASE 2: MAIN EXPERIMENT
    # ══════════════════════════════════════════════════════════
    block_order = generate_block_order(cfg, rng)
    n_blocks = len(block_order)
    n_reps = cfg.n_reps_per_block
    n_total = n_blocks * n_reps

    if verbose:
        print(f"\n  Phase 2: Main ({n_blocks} blocks × {n_reps} reps = "
              f"{n_total} sequences)")
        print(f"  Block order: {' '.join(block_order[:8])}"
              f"{'...' if n_blocks > 8 else ''}")
        t0 = time.time()

    # ── Pre-allocate storage ──────────────────────────────────
    a1_states = np.zeros((n_total, seq_steps, N_E_a1), dtype=np.uint8)
    peg_states = np.zeros((n_total, seq_steps, N_E_peg), dtype=np.uint8)
    pred_error_trace = np.zeros((n_total, seq_steps, N_E_a1), dtype=np.float32)
    prediction_trace = np.zeros((n_total, seq_steps, N_E_a1), dtype=np.float32)

    seq_block = np.zeros(n_total, dtype=np.int32)
    seq_rep = np.zeros(n_total, dtype=np.int32)
    seq_word = np.empty(n_total, dtype="U3")

    # Onset-level data
    n_onsets_total = n_total * cfg.n_tones_per_seq
    onset_a1 = np.zeros((n_onsets_total, N_E_a1), dtype=np.float64)
    onset_peg = np.zeros((n_onsets_total, N_E_peg), dtype=np.float64)
    onset_block = np.zeros(n_onsets_total, dtype=np.int32)
    onset_rep = np.zeros(n_onsets_total, dtype=np.int32)
    onset_tone_pos = np.zeros(n_onsets_total, dtype=np.int32)
    onset_tone_char = np.empty(n_onsets_total, dtype="U1")
    onset_word = np.empty(n_onsets_total, dtype="U3")

    # ── Run ───────────────────────────────────────────────────
    gap_unrecorded = max(0, cfg.seq_gap - post_stim - pre_stim)
    onset_set = set(tone_onsets)

    seq_counter = 0
    onset_counter = 0

    for bi, word_type in enumerate(block_order):
        for rep in range(n_reps):
            # --- Record full window: pre + stim + post ---
            for t in range(seq_steps):
                stim_t = t - pre_stim
                tone = get_tone_at_step(stim_t, word_type, cfg)

                # Step the hierarchical model
                result = model.forward(tone, plastic=True)

                # Store firing states
                a1_states[seq_counter, t] = result["a1_x"].astype(np.uint8)
                peg_states[seq_counter, t] = result["peg_x"].astype(np.uint8)
                pred_error_trace[seq_counter, t] = result["prediction_error"].astype(np.float32)
                prediction_trace[seq_counter, t] = result["prediction"].astype(np.float32)

                # Onset-level data
                if t in onset_set:
                    tone_pos = list(tone_onsets).index(t)
                    onset_a1[onset_counter] = result["a1_x"]
                    onset_peg[onset_counter] = result["peg_x"]
                    onset_block[onset_counter] = bi
                    onset_rep[onset_counter] = rep
                    onset_tone_pos[onset_counter] = tone_pos
                    onset_tone_char[onset_counter] = tone
                    onset_word[onset_counter] = word_type
                    onset_counter += 1

            seq_block[seq_counter] = bi
            seq_rep[seq_counter] = rep
            seq_word[seq_counter] = word_type
            seq_counter += 1

            # --- Unrecorded inter-sequence gap ---
            for _ in range(gap_unrecorded):
                model.forward_silent(plastic=True)

        if verbose and (bi + 1) % 5 == 0:
            elapsed = time.time() - t0
            frac = (bi + 1) / n_blocks
            eta = elapsed / frac * (1 - frac) if frac > 0 else 0
            r = model.rates()
            print(f"    Block {bi + 1:>3}/{n_blocks}  "
                  f"A1_E={r['a1_exc']:.4f}  PEG_E={r['peg_exc']:.4f}  "
                  f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    if verbose:
        print(f"  Done in {time.time() - t0:.1f}s.  "
              f"{seq_counter} sequences, {onset_counter} onsets.")

    # ══════════════════════════════════════════════════════════
    #  SAVE
    # ══════════════════════════════════════════════════════════
    save_dict = {
        # Config scalars
        "preset": cfg.name,
        "N_E_a1": N_E_a1, "N_I_a1": model.a1.N_I,
        "N_E_peg": N_E_peg, "N_I_peg": model.peg.N_I,
        "n_input": cfg.model_cfg.n_input,
        "neurons_per_tone": cfg.model_cfg.neurons_per_tone,
        "enable_std": cfg.model_cfg.a1.enable_std,
        "ablate_backward": cfg.ablate_backward,
        "ablate_a1_inhibition": cfg.ablate_a1_inhibition,
        "ablate_peg_inhibition": cfg.ablate_peg_inhibition,
        "tone_dur": cfg.tone_dur, "tone_gap": cfg.tone_gap,
        "seq_gap": cfg.seq_gap, "seq_steps": seq_steps,
        "stim_steps": stim_steps,
        "pre_stim_ms": pre_stim, "post_stim_ms": post_stim,
        "n_tones_per_seq": cfg.n_tones_per_seq,
        "n_blocks_per_word": cfg.n_blocks_per_word,
        "n_reps_per_block": cfg.n_reps_per_block,
        "warmup_steps": cfg.warmup_steps,
        "seed": cfg.seed,
        # Sequence-level data — A1
        "a1_states": a1_states,
        # Sequence-level data — PEG
        "peg_states": peg_states,
        # Inter-area signals
        "pred_error_trace": pred_error_trace,
        "prediction_trace": prediction_trace,
        # Metadata
        "seq_block": seq_block,
        "seq_rep": seq_rep,
        "seq_word": seq_word,
        "block_order": np.array(block_order),
        # Onset-level data
        "onset_a1": onset_a1[:onset_counter],
        "onset_peg": onset_peg[:onset_counter],
        "onset_block": onset_block[:onset_counter],
        "onset_rep": onset_rep[:onset_counter],
        "onset_tone_pos": onset_tone_pos[:onset_counter],
        "onset_tone_char": onset_tone_char[:onset_counter],
        "onset_word": onset_word[:onset_counter],
        # Sub-population masks
        "mask_C_a1": masks_a1["C"], "mask_D_a1": masks_a1["D"],
        "mask_E_a1": masks_a1["E"],
        "mask_C_peg": masks_peg["C"], "mask_D_peg": masks_peg["D"],
        "mask_E_peg": masks_peg["E"],
        # Network state (final)
        "a1_W_EE": model.a1.W_EE, "a1_mask_EE": model.a1.mask_EE,
        "a1_W_EI": model.a1.W_EI, "a1_W_IE": model.a1.W_IE,
        "a1_T_E": model.a1.T_E, "a1_T_I": model.a1.T_I,
        "peg_W_EE": model.peg.W_EE, "peg_mask_EE": model.peg.mask_EE,
        "peg_W_EI": model.peg.W_EI, "peg_W_IE": model.peg.W_IE,
        "peg_T_E": model.peg.T_E, "peg_T_I": model.peg.T_I,
        "W_forward": model.W_forward,
        "W_backward": model.W_backward,
        "W_input": model.input_layer.W_input,
        # Checkpoint (post-warmup)
        "checkpoint_a1_W_EE": checkpoint["a1"]["W_EE"],
        "checkpoint_a1_T_E": checkpoint["a1"]["T_E"],
        "checkpoint_peg_W_EE": checkpoint["peg"]["W_EE"],
        "checkpoint_peg_T_E": checkpoint["peg"]["T_E"],
    }

    fname = f"roving_hier_{cfg.tag}_{ts}.npz"
    sp = out / fname
    np.savez_compressed(str(sp), **save_dict)

    if verbose:
        sz = sp.stat().st_size / 1e6
        print(f"\n  Saved \u2192 {sp}  ({sz:.1f} MB)")
        print(f"{'#' * 70}\n")

    return sp


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Roving Oddball — Hierarchical Auditory Cortex")
    ap.add_argument("--preset", type=str, default="default",
                    help="Preset name (see --list-presets)")
    ap.add_argument("--list-presets", action="store_true",
                    help="Print preset table and exit")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output", type=str, default=None)
    a = ap.parse_args()

    if a.list_presets:
        list_presets()
        return

    cfg = get_preset(a.preset)
    if a.seed is not None:
        cfg = cfg.replace(seed=a.seed)
    if a.output is not None:
        cfg = cfg.replace(output_dir=a.output)

    sp = run_experiment(cfg)
    print(f"Analyse: python analyze_posterior_map.py {sp}")


if __name__ == "__main__":
    main()
