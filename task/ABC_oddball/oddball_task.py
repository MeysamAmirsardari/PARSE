#!/usr/bin/env python3
"""
task/oddball/oddball_task.py
============================
Classic Oddball Paradigm for SORN.

Standard word = ABC (majority).
Deviant word  = ABD | ADC | DBC  (configurable, minority).

Timing:  tone=50st, gap=50st, word_gap=500st  (same as roving)
Protocol:
  Phase 0: Warmup (50k steps of ABC, plasticity ON)
  Phase 1: Main — 250 trials drawn i.i.d. with P(deviant)
           Plasticity ON throughout.

Supports a probability sweep (--sweep) that runs 5%, 10%, 20%, 50%
sequentially and saves all results into the output directory.

Usage
-----
  python oddball_task.py                              # single run, 20%
  python oddball_task.py --dev_prob 0.10              # single run, 10%
  python oddball_task.py --sweep                      # run all 4 probs
  python oddball_task.py --deviant_word ADC --n_trials 250
"""

from __future__ import annotations
import sys, argparse, time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple
import numpy as np
from numpy.typing import NDArray

_PROJECT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from sorn.model import SORN
from sorn.config import SornParams

# ── Timing ──────────────────────────────────────────────────────
TONE_DUR  = 50
TONE_GAP  = 50
WORD_GAP  = 500
TONE_SLOT = TONE_DUR + TONE_GAP   # 100
N_TONES   = 3
WORD_STEPS = N_TONES * TONE_DUR + (N_TONES - 1) * TONE_GAP  # 250
TONE_IDS  = {"A": 0, "B": 1, "C": 2, "D": 3, "silence": 4}
N_CLASSES = 5

# Valid deviant word types and their tone lists
WORD_TONES = {
    "ABC": ["A", "B", "C"],
    "ABD": ["A", "B", "D"],
    "ADC": ["A", "D", "C"],
    "DBC": ["D", "B", "C"],
}


class ToneEncoder:
    def __init__(self, N_U, N_E, channels_per_tone=4,
                 projection_density=0.08, rng=None):
        self.N_U, self.N_E = N_U, N_E
        rng = rng or np.random.RandomState()
        all_ch = rng.permutation(N_U)
        cpt = channels_per_tone
        self.tone_channels = {
            "A": np.sort(all_ch[0*cpt:1*cpt]),
            "B": np.sort(all_ch[1*cpt:2*cpt]),
            "C": np.sort(all_ch[2*cpt:3*cpt]),
            "D": np.sort(all_ch[3*cpt:4*cpt]),
        }
        self.W_EU = (rng.random((N_U, N_E)) < projection_density).astype(np.float64)
        self.patterns = {}
        for tone, chs in self.tone_channels.items():
            u = np.zeros(N_U); u[chs] = 1.0
            self.patterns[tone] = (u @ self.W_EU > 0).astype(np.float64)

    def encode(self, tone):
        if tone == "silence": return np.zeros(self.N_E)
        return self.patterns[tone].copy()


def generate_word(word_str: str, encoder: ToneEncoder):
    tones = WORD_TONES[word_str]
    inp = np.zeros((WORD_STEPS, encoder.N_E))
    events = []
    t = 0
    for ti, tone in enumerate(tones):
        events.append({"t_local": t, "tone": tone, "tone_idx": ti,
                        "tone_class": TONE_IDS[tone], "word_str": word_str})
        for _ in range(TONE_DUR):
            inp[t] = encoder.encode(tone); t += 1
        if ti < len(tones) - 1:
            for _ in range(TONE_GAP):
                inp[t] = encoder.encode("silence"); t += 1
    return inp, events


def generate_gap(encoder):
    return np.zeros((WORD_GAP, encoder.N_E))


def compute_potential(sorn, u):
    return sorn.W_EE @ sorn.x - sorn.W_EI @ sorn.y + u - sorn.T_E


def _find_deviant_position(deviant_word: str) -> int:
    """Which tone position (0,1,2) differs from ABC."""
    std = WORD_TONES["ABC"]; dev = WORD_TONES[deviant_word]
    for i in range(3):
        if std[i] != dev[i]: return i
    return 2


def run_single(N_E=200, N_U=20, channels_per_tone=4,
               warmup_steps=50_000, n_hab=0,
               n_trials=250, dev_prob=0.20,
               deviant_word="ABD", seed=42,
               output_dir="results/oddball",
               verbose=True) -> Path:

    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rng = np.random.RandomState(seed)
    dev_pos = _find_deviant_position(deviant_word)

    params = SornParams(N_E=N_E, N_U=N_U, eta_stdp=0.001, eta_ip=0.001,
                        lambda_W=10, sp_enable=True, sp_interval=2000, seed=seed)
    sorn = SORN(params)
    encoder = ToneEncoder(N_U, N_E, channels_per_tone, 0.08,
                          np.random.RandomState(seed + 100))

    if verbose:
        print(f"\n  {'='*55}")
        print(f"  Oddball | N_E={N_E}  dev_prob={dev_prob:.0%}  "
              f"dev_word={deviant_word}  seed={seed}")
        print(f"  {'='*55}")

    # ── Phase 0: Warmup ────────────────────────────────────
    if verbose: print(f"  Warmup: {warmup_steps:,} steps ..."); t0 = time.time()
    sd = 0
    while sd < warmup_steps:
        inp, _ = generate_word("ABC", encoder)
        for t in range(len(inp)):
            sorn.forward(inp[t], plastic=True); sd += 1
            if sd >= warmup_steps: break
        if sd < warmup_steps:
            gap = generate_gap(encoder)
            for t in range(len(gap)):
                sorn.forward(gap[t], plastic=True); sd += 1
                if sd >= warmup_steps: break
    if verbose: print(f"  Warmup done ({time.time()-t0:.1f}s)")

    # ── Phase 0.5: Optional Habituation ────────────────────
    hab_pots = {"A": [], "B": [], "C": [], "D": []}
    if n_hab > 0:
        if verbose: print(f"  Habituation: {n_hab}× ABC ...")
        for h in range(n_hab):
            inp, events = generate_word("ABC", encoder)
            oset = {ev["t_local"] for ev in events}
            emap = {ev["t_local"]: ev for ev in events}
            for t in range(len(inp)):
                if t in oset:
                    hab_pots[emap[t]["tone"]].append(
                        compute_potential(sorn, inp[t]).copy())
                sorn.forward(inp[t], plastic=True)
            if h < n_hab - 1:
                for u in generate_gap(encoder):
                    sorn.forward(u, plastic=True)

    # Always build masks from first 20 warmup-style words
    if verbose: print("  Building sub-pop masks ...")
    clone = sorn.clone()
    for word_str in ["ABC"] * 10 + [deviant_word] * 10:
        inp_m, ev_m = generate_word(word_str, encoder)
        oset_m = {ev["t_local"] for ev in ev_m}
        emap_m = {ev["t_local"]: ev for ev in ev_m}
        for t in range(len(inp_m)):
            if t in oset_m:
                hab_pots[emap_m[t]["tone"]].append(
                    compute_potential(clone, inp_m[t]).copy())
            clone.forward(inp_m[t], plastic=False)
        for u in generate_gap(encoder):
            clone.forward(u, plastic=False)
    del clone

    # Identify deviant-position tones  (e.g. C vs D for ABD)
    std_tone = WORD_TONES["ABC"][dev_pos]
    dev_tone = WORD_TONES[deviant_word][dev_pos]
    arr_std = np.array(hab_pots[std_tone]) if hab_pots[std_tone] else np.zeros((1,N_E))
    arr_dev = np.array(hab_pots[dev_tone]) if hab_pots[dev_tone] else np.zeros((1,N_E))
    ms, md = arr_std.mean(0), arr_dev.mean(0)
    k = max(1, int(0.20 * N_E))
    mask_std_tone = np.zeros(N_E, dtype=bool)
    mask_dev_tone = np.zeros(N_E, dtype=bool)
    mask_std_tone[np.argsort(ms - md)[-k:]] = True
    mask_dev_tone[np.argsort(md - ms)[-k:]] = True
    if verbose:
        print(f"  Masks: |{std_tone}|={mask_std_tone.sum()}, "
              f"|{dev_tone}|={mask_dev_tone.sum()}")

    # ── Phase 1: Main (250 trials, plasticity ON) ─────────
    if verbose: print(f"  Main: {n_trials} trials (plastic=True) ...")

    # Generate trial order
    trial_is_deviant = rng.random(n_trials) < dev_prob
    trial_words = [deviant_word if d else "ABC" for d in trial_is_deviant]

    onset_states, onset_pre, onset_pots, onset_meta = [], [], [], []
    all_states, all_meta = [], []
    gt = 0; consec_std = 0

    for ti, wstr in enumerate(trial_words):
        is_dev = trial_is_deviant[ti]

        # Count preceding consecutive standards
        n_prec_std = consec_std

        inp, events = generate_word(wstr, encoder)
        for ev in events:
            ev.update({
                "trial_idx": ti,
                "is_deviant": bool(is_dev),
                "condition": "deviant" if is_dev else "standard",
                "n_preceding_std": n_prec_std,
            })
        oset = {ev["t_local"] for ev in events}
        emap = {ev["t_local"]: ev for ev in events}

        for t in range(len(inp)):
            if t in oset:
                pre = sorn.pseudo_state().copy()
                pot = compute_potential(sorn, inp[t])

            state = sorn.forward(inp[t], plastic=True)

            if t in oset:
                ev = emap[t]; ev["global_t"] = gt
                onset_states.append(state.copy())
                onset_pre.append(pre)
                onset_pots.append(pot.copy())
                onset_meta.append(ev)

            all_states.append(state.copy())
            all_meta.append({"global_t": gt, "word_str": wstr,
                             "t_in_word": t, "trial_idx": ti})
            gt += 1

        # Gap
        if ti < n_trials - 1:
            gap = generate_gap(encoder)
            for t in range(len(gap)):
                state = sorn.forward(gap[t], plastic=True)
                all_states.append(state.copy())
                all_meta.append({"global_t": gt, "word_str": "gap",
                                 "t_in_word": -1, "trial_idx": ti})
                gt += 1

        # Update consecutive standard counter
        if is_dev: consec_std = 0
        else:      consec_std += 1

        if verbose and (ti+1) % 50 == 0:
            nd = sum(trial_is_deviant[:ti+1])
            print(f"    Trial {ti+1}/{n_trials}  ({nd} dev so far)")

    n_dev_actual = sum(trial_is_deviant)
    if verbose:
        print(f"  Done. {gt:,} steps, {len(onset_meta)} onsets, "
              f"{n_dev_actual} deviants ({n_dev_actual/n_trials:.1%})")

    # ── Save ───────────────────────────────────────────────
    sd = {
        "N_E": N_E, "N_U": N_U, "channels_per_tone": channels_per_tone,
        "warmup_steps": warmup_steps, "n_hab": n_hab,
        "n_trials": n_trials, "dev_prob": dev_prob,
        "dev_prob_actual": n_dev_actual / n_trials,
        "deviant_word": deviant_word, "dev_pos": dev_pos,
        "std_tone": std_tone, "dev_tone": dev_tone, "seed": seed,
        "onset_states": np.array(onset_states),
        "onset_pre_states": np.array(onset_pre),
        "onset_pots": np.array(onset_pots),
        "mask_std_tone": mask_std_tone,
        "mask_dev_tone": mask_dev_tone,
    }
    for key in ("trial_idx", "tone_idx", "tone_class", "tone",
                "word_str", "is_deviant", "condition",
                "n_preceding_std", "global_t"):
        sd[f"meta_{key}"] = np.array([m[key] for m in onset_meta])

    sd["all_states"] = np.array(all_states)
    sd["all_word_str"] = np.array([m["word_str"] for m in all_meta])
    sd["all_trial_idx"] = np.array([m["trial_idx"] for m in all_meta])

    for tone in ("A", "B", "C", "D"):
        sd[f"pattern_{tone}"] = encoder.patterns[tone]

    tag = f"{int(dev_prob*100):02d}pct"
    sp = out / f"oddball_NE{N_E}_{tag}_{ts}.npz"
    np.savez_compressed(str(sp), **sd)
    if verbose: print(f"  Saved → {sp}  ({sp.stat().st_size/1e6:.1f} MB)\n")
    return sp


def run_sweep(probs=(0.05, 0.10, 0.20, 0.50), **kwargs):
    """Run experiment at each deviant probability."""
    paths = []
    for p in probs:
        kw = dict(kwargs); kw["dev_prob"] = p
        paths.append(run_single(**kw))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_e", type=int, default=200)
    ap.add_argument("--n_u", type=int, default=20)
    ap.add_argument("--channels_per_tone", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=50000)
    ap.add_argument("--n_hab", type=int, default=10)
    ap.add_argument("--n_trials", type=int, default=300)
    ap.add_argument("--dev_prob", type=float, default=0.20)
    ap.add_argument("--deviant_word", type=str, default="ABD",
                    choices=["ABD", "ADC", "DBC"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=str, default="results/oddball")
    ap.add_argument("--sweep", default='true',#action="store_true",
                    help="Run sweep over 5%%, 10%%, 20%%, 50%%")
    a = ap.parse_args()

    if a.sweep:
        print(f"\n{'#'*60}")
        print(f"  ODDBALL PROBABILITY SWEEP")
        print(f"{'#'*60}")
        paths = run_sweep(
            N_E=a.n_e, N_U=a.n_u, channels_per_tone=a.channels_per_tone,
            warmup_steps=a.warmup, n_hab=a.n_hab,
            n_trials=a.n_trials, deviant_word=a.deviant_word,
            seed=a.seed, output_dir=a.output)
        print("All sweep files:")
        for p in paths: print(f"  {p}")
    else:
        run_single(
            N_E=a.n_e, N_U=a.n_u, channels_per_tone=a.channels_per_tone,
            warmup_steps=a.warmup, n_hab=a.n_hab,
            n_trials=a.n_trials, dev_prob=a.dev_prob,
            deviant_word=a.deviant_word,
            seed=a.seed, output_dir=a.output)


if __name__ == "__main__":
    main()
