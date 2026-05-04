#!/usr/bin/env python3
"""
task/roving/roving_task.py
==========================
Roving Oddball paradigm for SORN.

Paradigm
--------
  Three 3-tone words with a deviant tone at a configurable position.
  Five distinct tones: A B C D E.  A and B are shared (identical across
  all words); C, D, E are variable (one per word at the deviant position).
    deviant_tone_pos=3 -> ABC, ABD, ABE  (classical)
    deviant_tone_pos=2 -> ACB, ADB, AEB
    deviant_tone_pos=1 -> CAB, DAB, EAB
  Blocks of 15 consecutive repetitions of the same word.
  Block order: constrained random (no consecutive same-word blocks).
  Plasticity: ALWAYS ON.

Timing (dt = 1 ms)
-------------------
  Tone duration      : 180 ms
  Inter-tone gap     : 0 ms  (tones are abutting)
  Inter-sequence gap : 1000 ms
  Sequence length    : 540 ms  (3 × 180)

Saved data
----------
  seq_states   : (n_seqs, seq_steps, N_E)  uint8   binary firing states
  seq_pots     : (n_seqs, seq_steps, N_E)  float32 continuous membrane potential (LFP proxy)
  seq_block    : (n_seqs,)                  int     block index
  seq_rep      : (n_seqs,)                  int     repetition within block (0-14)
  seq_word     : (n_seqs,)                  str     word type (ABC/ABD/ABE)
  block_order  : (n_blocks,)                str     word type per block
  onset_*      : tone-onset level data for backward-compatible analyses
  W_EE, T_E, … : final network state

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

from sorn.model import SORN
from sorn.config import SornParams, STDParams
from task.roving.config import RovingConfig, get_preset, list_presets


# ══════════════════════════════════════════════════════════════════
#  TONE ENCODING
# ══════════════════════════════════════════════════════════════════

TONE_IDS = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "silence": 5}


class ToneEncoder:
    """Maps tones A-E to *non-overlapping* cortical sub-populations.

    Design guarantees
    -----------------
    1. **Non-overlapping**: no excitatory neuron is driven by more than
       one tone.  Each tone activates a disjoint subset of N_E.
    2. **Controlled coverage**: the total fraction of N_E receiving
       direct thalamic input is <= `input_coverage` (default 0.60).
       The remaining neurons are "free" — driven only by recurrent
       connections (W_EE) and lateral inhibition.
    3. **W_EU consistency**: a thalamocortical matrix W_EU (N_U x N_E)
       is built so that W_EU's projection faithfully reproduces the
       non-overlapping patterns.  This allows the save file to include
       W_EU for analysis scripts that inspect the input pathway.
    """

    def __init__(self, N_U: int, N_E: int, tones: Tuple[str, ...],
                 channels_per_tone: int = 4,
                 projection_density: float = 0.08,
                 input_coverage: float = 0.60,
                 rng: np.random.RandomState = None):
        self.N_U, self.N_E = N_U, N_E
        rng = rng or np.random.RandomState()
        n_tones = len(tones)

        # -- Non-overlapping channel subsets in input space (N_U) --
        all_ch = rng.permutation(N_U)
        cpt = channels_per_tone
        self.tone_channels: Dict[str, NDArray] = {}
        for i, tone in enumerate(tones):
            start = i * cpt
            end = start + cpt
            if end > N_U:
                raise ValueError(
                    f"Need {n_tones*cpt} input channels but N_U={N_U}")
            self.tone_channels[tone] = np.sort(all_ch[start:end])

        # -- Non-overlapping cortical sub-populations --
        # Partition: each tone gets `k` exclusive neurons out of N_E.
        # The remaining N_E - n_tones*k neurons are "free" (no input).
        k = int(N_E * input_coverage / n_tones)
        k = max(k, 1)
        total_assigned = n_tones * k

        perm = rng.permutation(N_E)
        self.patterns: Dict[str, NDArray] = {}
        self.tone_neurons: Dict[str, NDArray] = {}  # for inspection
        for i, tone in enumerate(tones):
            neurons = np.sort(perm[i * k : (i + 1) * k])
            self.tone_neurons[tone] = neurons
            pattern = np.zeros(N_E, dtype=np.float64)
            pattern[neurons] = 1.0
            self.patterns[tone] = pattern

        # -- Build W_EU consistent with non-overlapping assignment --
        # For each tone, its input channels connect ONLY to that
        # tone's assigned neurons (no cross-contamination).
        self.W_EU = np.zeros((N_U, N_E), dtype=np.float64)
        for tone in tones:
            chs = self.tone_channels[tone]
            nrns = self.tone_neurons[tone]
            # Each channel connects to a random ~50% of the tone's
            # assigned neurons (sparse but tone-exclusive).
            for ch in chs:
                mask = rng.random(len(nrns)) < 0.5
                if not mask.any():
                    mask[0] = True  # at least one connection
                self.W_EU[ch, nrns[mask]] = 1.0

        # Sanity: verify non-overlap and coverage
        union = np.zeros(N_E, dtype=bool)
        for tone in tones:
            active = self.patterns[tone] > 0
            assert not np.any(union & active), \
                f"Overlap detected for tone {tone}!"
            union |= active
        actual_coverage = union.sum() / N_E
        assert actual_coverage <= input_coverage + 0.01, \
            f"Coverage {actual_coverage:.2%} exceeds {input_coverage:.0%}"

    def encode(self, tone: str) -> NDArray:
        if tone == "silence":
            return np.zeros(self.N_E)
        return self.patterns[tone].copy()


# ══════════════════════════════════════════════════════════════════
#  THALAMOCORTICAL DRIVER (Poisson + presynaptic depression)
# ══════════════════════════════════════════════════════════════════

class ThalamicDriver:
    """Wraps a ToneEncoder with stochastic Poisson + TC depression.

    The thalamic input to each excitatory sensory neuron is now a
    *depressed Poisson process* rather than a constant square wave.

    For each driven neuron, every ms:

        S_raw(t)  ~ Bernoulli(thalamic_prob)            (independent)
        u(t)      = S_raw * R_TC(t)
        R_TC(t+1) = R_TC(t) + (1 - R_TC(t)) / tc_tau
                              - tc_U * R_TC(t) * S_raw

    R_TC ∈ [0, 1] is a per-neuron thalamocortical resource.  Recovery
    is exponential with time-constant ``tc_tau``; depletion happens
    only on the actual raw spikes.  Independent random samples per
    neuron means there is no global synchrony in the input.

    Notes
    -----
    * Recovery is applied at *every* time step (including silences),
      so resources naturally replenish during inter-tone gaps.
    * Resources are clipped to [0, 1] for numerical safety.
    """

    def __init__(self, encoder: "ToneEncoder", cfg: RovingConfig, seed: int):
        self.encoder = encoder
        self.cfg = cfg
        self.N_E = encoder.N_E
        self.p = float(cfg.thalamic_prob)
        self.tau = float(cfg.tc_tau)
        self.U = float(cfg.tc_U)
        self.R_TC = np.ones(self.N_E, dtype=np.float64)
        self.rng = np.random.RandomState(seed)

    def reset(self) -> None:
        self.R_TC[:] = 1.0

    def step(self, tone: str) -> NDArray:
        """Return the (stochastic, depressed) thalamic input vector."""
        pattern = self.encoder.encode(tone)  # 0/1 mask
        if tone == "silence" or not pattern.any():
            # Pure recovery, no depletion
            self.R_TC += (1.0 - self.R_TC) / self.tau
            np.clip(self.R_TC, 0.0, 1.0, out=self.R_TC)
            return np.zeros(self.N_E)

        # Independent Bernoulli per driven neuron
        active = pattern > 0
        S_raw = np.zeros(self.N_E, dtype=np.float64)
        n_active = int(active.sum())
        S_raw[active] = (self.rng.random(n_active) < self.p).astype(np.float64)

        # Depressed thalamic input
        u = S_raw * self.R_TC

        # Update resources: recovery everywhere, depletion only where S_raw=1
        self.R_TC += (1.0 - self.R_TC) / self.tau - self.U * self.R_TC * S_raw
        np.clip(self.R_TC, 0.0, 1.0, out=self.R_TC)
        return u


# ══════════════════════════════════════════════════════════════════
#  BLOCK ORDER GENERATION
# ══════════════════════════════════════════════════════════════════

def generate_block_order(cfg: RovingConfig,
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

def get_tone_at_step(t: int, word_type: str, cfg: RovingConfig) -> str:
    """Return the tone character active at step t within a sequence.

    t is relative to the *stimulus* start (not the recording window).
    """
    tones = list(word_type)
    slot = cfg.tone_slot          # tone_dur + tone_gap
    if t < 0 or t >= cfg.stim_steps:
        return "silence"
    tone_pos = min(t // slot, len(tones) - 1)
    offset = t - tone_pos * slot
    if offset < cfg.tone_dur:
        return tones[tone_pos]
    return "silence"


def compute_potential(sorn: SORN, u: NDArray) -> NDArray:
    """Continuous excitatory membrane potential (LFP proxy).

    * In ``binary`` mode this is the pre-threshold synaptic sum
      W_EE·x − W_EI·y + u − T_E (the original 2009 definition).
    * In ``lif`` mode the true membrane potential ``sorn.V_E`` is
      already a continuous variable and is physically the right LFP
      proxy — we simply return a copy of it.
    """
    if getattr(sorn.p, "neuron_type", "binary") == "lif":
        return sorn.V_E.copy()
    return sorn.W_EE @ sorn.x - sorn.W_EI @ sorn.y + u - sorn.T_E


# ══════════════════════════════════════════════════════════════════
#  EXPERIMENT
# ══════════════════════════════════════════════════════════════════

def run_experiment(cfg: RovingConfig, verbose: bool = True) -> Path:
    """Run the full roving oddball experiment from a config.

    Returns the path to the saved .npz file.
    """
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    rng = np.random.RandomState(cfg.seed)

    # ── Build SORN ────────────────────────────────────────────
    std_p = None
    if cfg.enable_std:
        std_p = STDParams(
            tau=cfg.std_tau, weights=cfg.std_weights,
            U=cfg.std_U, dt=cfg.std_dt,
        )
    # Use warmup_eta_ip (faster) during warmup, then switch to eta_ip.
    # Same idea for STDP: optionally use a slower warmup_eta_stdp so that
    # heavy STDP rates (used in the predictive preset) don't drive the
    # network to silence during the random warmup.
    warmup_ip = getattr(cfg, 'warmup_eta_ip', cfg.eta_ip)
    warmup_stdp = getattr(cfg, 'warmup_eta_stdp', None)
    if warmup_stdp is None:
        warmup_stdp = cfg.eta_stdp
    noise_std = getattr(cfg, 'noise_std', 0.0)
    params = SornParams(
        N_E=cfg.N_E, N_U=cfg.N_U, eta_stdp=warmup_stdp, eta_ip=warmup_ip,
        lambda_W=cfg.lambda_W, sp_enable=cfg.sp_enable,
        sp_interval=cfg.sp_interval, sp_prune_threshold=cfg.sp_prune_threshold,
        enable_std=cfg.enable_std, std_params=std_p,
        noise_std=noise_std,
        H_IP=getattr(cfg, "H_IP", None),
        sn_target=getattr(cfg, "sn_target", 1.0),
        # --- Neuron model (binary | lif) ---
        neuron_type=getattr(cfg, "neuron_type", "binary"),
        tau_m_E=getattr(cfg, "tau_m_E", 20.0),
        tau_m_I=getattr(cfg, "tau_m_I", 10.0),
        v_rest=getattr(cfg, "v_rest", 0.0),
        v_reset=getattr(cfg, "v_reset", 0.0),
        tau_trace=getattr(cfg, "tau_trace", 15.0),
        seed=cfg.seed,
    )
    sorn = SORN(params)

    # Ablate inhibition if requested (zero W_EI and W_IE)
    if cfg.ablate_inhibition:
        sorn.W_EI[:] = 0.0
        sorn.W_IE[:] = 0.0

    # ── Encoder ───────────────────────────────────────────────
    input_coverage = getattr(cfg, 'input_coverage', 0.60)
    encoder = ToneEncoder(
        cfg.N_U, cfg.N_E, cfg.tones,
        cfg.channels_per_tone, cfg.projection_density,
        input_coverage=input_coverage,
        rng=np.random.RandomState(cfg.seed + 100),
    )

    # Thalamocortical driver: stochastic Poisson + presynaptic depression.
    # Wraps the deterministic encoder pattern with per-neuron R_TC dynamics.
    thal = ThalamicDriver(encoder, cfg, seed=cfg.seed + 200)

    N_E = cfg.N_E
    seq_steps = cfg.seq_steps        # full recorded window (pre + stim + post)
    stim_steps = cfg.stim_steps      # stimulus-only steps (e.g. 540)
    pre_stim = cfg.pre_stim_ms
    post_stim = cfg.post_stim_ms
    tone_onsets = cfg.tone_onsets     # already offset by pre_stim_ms

    if verbose:
        print(f"\n{'#' * 65}")
        print(f"  ROVING ODDBALL -- SORN  [{cfg.name}]")
        print(f"{'#' * 65}")
        _ntype = getattr(cfg, "neuron_type", "binary").upper()
        print(f"  N_E={N_E}  N_U={cfg.N_U}  Neuron={_ntype}  "
              f"STD={'ON' if cfg.enable_std else 'OFF'}"
              f"  Inh={'OFF' if cfg.ablate_inhibition else 'ON'}")
        if _ntype == "LIF":
            print(f"  LIF: τm_E={cfg.tau_m_E}ms  τm_I={cfg.tau_m_I}ms  "
                  f"v_reset={cfg.v_reset}  τ_trace={cfg.tau_trace}ms")
        print(f"  Tone={cfg.tone_dur}ms  Gap={cfg.tone_gap}ms  "
              f"SeqGap={cfg.seq_gap}ms  StimLen={stim_steps}ms")
        print(f"  Recording: {pre_stim}ms pre + {stim_steps}ms stim + "
              f"{post_stim}ms post = {seq_steps}ms total")
        print(f"  Deviant position: {cfg.deviant_tone_pos}  "
              f"Words: {cfg.words}")
        print(f"  Variable tones: {cfg.variable_tones}  "
              f"Shared tones: {cfg.shared_tones}")
        print(f"  Input coverage: {input_coverage:.0%}  "
              f"({int(N_E * input_coverage / len(cfg.tones))} neurons/tone, "
              f"{N_E - int(N_E * input_coverage)} free)")
        print(f"  Thalamic input: Poisson p={cfg.thalamic_prob}  "
              f"TC depression τ={cfg.tc_tau}ms  U={cfg.tc_U}")
        print(f"  Blocks/word={cfg.n_blocks_per_word}  "
              f"Reps={cfg.n_reps_per_block}")
        print(f"  Plasticity: ALWAYS ON")

    # ══════════════════════════════════════════════════════════
    #  PHASE 0: WARMUP (PURE RANDOM CONTROL)
    # ══════════════════════════════════════════════════════════
    if verbose:
        print(f"\n  Phase 0: Warmup ({cfg.warmup_steps:,} steps) - PURE RANDOM MODE...")
        t0 = time.time()

    steps_done = 0
    silence = np.zeros(N_E)
    all_tones = list(cfg.tones)

    while steps_done < cfg.warmup_steps:
        random_tones = rng.choice(all_tones, size=cfg.n_tones_per_seq)
        word = "".join(random_tones)

        # Play one sequence (stimulus only during warmup)
        for t in range(stim_steps):
            tone = get_tone_at_step(t, word, cfg)
            u = thal.step(tone)
            sorn.forward(u, plastic=True)
            steps_done += 1
            if steps_done >= cfg.warmup_steps:
                break
        if steps_done >= cfg.warmup_steps:
            break
        # Inter-sequence gap (R_TC recovers via thal.step("silence"))
        for _ in range(cfg.seq_gap):
            u = thal.step("silence")
            sorn.forward(u, plastic=True)
            steps_done += 1
            if steps_done >= cfg.warmup_steps:
                break
        if verbose and steps_done % 10_000 < (stim_steps + cfg.seq_gap):
            print(f"    step {steps_done:>7,}  rate_E={sorn.excitatory_rate:.4f}")

    if verbose:
        ws = sorn.weight_stats()
        print(f"  Warmup done in {time.time() - t0:.1f}s  "
              f"W_mean={ws['mean']:.4f}  rate_E={sorn.excitatory_rate:.4f}")

    # Save checkpoint (post-warmup state)
    checkpoint = sorn.state_dict()

    # Switch to slow IP for experiment phase (prevents drift during 15-rep blocks)
    if cfg.eta_ip != warmup_ip:
        sorn.p.eta_ip = cfg.eta_ip
        if verbose:
            print(f"  IP rate switched: {warmup_ip} → {cfg.eta_ip}")
    # Switch to the requested STDP rate for the main experiment.
    if cfg.eta_stdp != warmup_stdp:
        sorn.p.eta_stdp = cfg.eta_stdp
        if verbose:
            print(f"  STDP rate switched: {warmup_stdp} → {cfg.eta_stdp}")

    # ══════════════════════════════════════════════════════════
    #  PHASE 1: BUILD SUB-POPULATION MASKS (from brief habituation)
    # ══════════════════════════════════════════════════════════
    if verbose:
        print(f"\n  Building sub-population masks (5 reps x each word)...")
        print(f"  Deviant tone at position {cfg.deviant_tone_pos} "
              f"({cfg.variable_tones})")

    # Present each word 5 times, collect potentials at the DEVIANT
    # tone onset (position depends on cfg.deviant_tone_pos).
    stim_tone_onsets = [i * cfg.tone_slot for i in range(cfg.n_tones_per_seq)]
    deviant_onset = stim_tone_onsets[cfg.deviant_tone_index]

    hab_pots = {tone: [] for tone in cfg.tones}
    for word in cfg.words:
        for _ in range(5):
            for t in range(stim_steps):
                tone = get_tone_at_step(t, word, cfg)
                u = thal.step(tone)
                if t == deviant_onset:
                    pot = compute_potential(sorn, u)
                    hab_pots[tone].append(pot.copy())
                sorn.forward(u, plastic=True)
            # gap (R_TC recovers)
            for _ in range(cfg.seq_gap):
                u = thal.step("silence")
                sorn.forward(u, plastic=True)

    # Build masks: top 20% responsive neurons per variable (deviant) tone
    k_mask = max(1, int(0.20 * N_E))
    masks = {}
    var_tones = cfg.variable_tones  # ('C', 'D', 'E')
    for tone in var_tones:
        if hab_pots[tone]:
            mean_resp = np.mean(hab_pots[tone], axis=0)
            # Selectivity = response to this tone minus average of others
            others = [t for t in var_tones if t != tone and hab_pots[t]]
            if others:
                mean_other = np.mean(
                    [np.mean(hab_pots[t], axis=0) for t in others], axis=0)
                sel = mean_resp - mean_other
            else:
                sel = mean_resp
            mask = np.zeros(N_E, dtype=bool)
            mask[np.argsort(sel)[-k_mask:]] = True
            masks[tone] = mask
        else:
            masks[tone] = np.zeros(N_E, dtype=bool)

    if verbose:
        for tone, m in masks.items():
            print(f"    mask_{tone}: {m.sum()} neurons")

    # ══════════════════════════════════════════════════════════
    #  PHASE 2: MAIN EXPERIMENT — Blocks of 15 reps, always plastic
    # ══════════════════════════════════════════════════════════
    block_order = generate_block_order(cfg, rng)
    n_blocks = len(block_order)
    n_reps = cfg.n_reps_per_block
    n_total = n_blocks * n_reps

    if verbose:
        print(f"\n  Phase 2: Main ({n_blocks} blocks × {n_reps} reps = "
              f"{n_total} sequences)")
        print(f"  Block order: {' '.join(block_order[:8])}{'...' if n_blocks > 8 else ''}")
        t0 = time.time()

    # ── Pre-allocate storage ──────────────────────────────────
    seq_states = np.zeros((n_total, seq_steps, N_E), dtype=np.uint8)
    seq_pots = np.zeros((n_total, seq_steps, N_E), dtype=np.float32)
    seq_block = np.zeros(n_total, dtype=np.int32)
    seq_rep = np.zeros(n_total, dtype=np.int32)
    seq_word = np.empty(n_total, dtype="U3")

    # Onset-level data (3 onsets per sequence = 3 × n_total)
    n_onsets_total = n_total * cfg.n_tones_per_seq
    onset_states = np.zeros((n_onsets_total, N_E), dtype=np.float64)
    onset_pots = np.zeros((n_onsets_total, N_E), dtype=np.float64)
    onset_block = np.zeros(n_onsets_total, dtype=np.int32)
    onset_rep = np.zeros(n_onsets_total, dtype=np.int32)
    onset_tone_pos = np.zeros(n_onsets_total, dtype=np.int32)
    onset_tone_char = np.empty(n_onsets_total, dtype="U1")
    onset_word = np.empty(n_onsets_total, dtype="U3")

    # ── Run ───────────────────────────────────────────────────
    # Recording window per sequence (seq_steps total):
    #   [0, pre_stim)                        : pre-stimulus silence
    #   [pre_stim, pre_stim+stim_steps)      : stimulus (tones)
    #   [pre_stim+stim_steps, seq_steps)     : post-stimulus silence
    #
    # Inter-sequence gap (seq_gap ms) is decomposed:
    #   post_stim (recorded at tail of current seq)
    #   + gap_unrecorded (not recorded, network runs freely)
    #   + pre_stim (recorded at head of next seq)
    #   = seq_gap

    gap_unrecorded = max(0, cfg.seq_gap - post_stim - pre_stim)
    onset_set = set(tone_onsets)  # already offset by pre_stim_ms

    seq_counter = 0
    onset_counter = 0

    for bi, word_type in enumerate(block_order):
        for rep in range(n_reps):
            # --- Record full window: pre + stim + post ---
            for t in range(seq_steps):
                # Determine input: silence during pre/post, tones during stim
                stim_t = t - pre_stim  # time relative to stimulus onset
                tone = get_tone_at_step(stim_t, word_type, cfg)
                u = thal.step(tone)

                # Compute continuous membrane potential BEFORE thresholding
                # (LFP proxy — the summed synaptic input at each neuron)
                pot = compute_potential(sorn, u)
                seq_pots[seq_counter, t] = pot.astype(np.float32)

                # Collect onset data (at tone onsets in the recorded window)
                if t in onset_set:
                    onset_pots[onset_counter] = pot
                    tone_pos = list(tone_onsets).index(t)
                    onset_tone_pos[onset_counter] = tone_pos
                    onset_tone_char[onset_counter] = tone
                    onset_block[onset_counter] = bi
                    onset_rep[onset_counter] = rep
                    onset_word[onset_counter] = word_type

                # Step (this updates sorn.x via threshold on potential)
                sorn.forward(u, plastic=True)

                # Store binary firing state
                seq_states[seq_counter, t] = sorn.x.astype(np.uint8)

                # Store onset state after update
                if t in onset_set:
                    onset_states[onset_counter] = sorn.x.copy()
                    onset_counter += 1

            seq_block[seq_counter] = bi
            seq_rep[seq_counter] = rep
            seq_word[seq_counter] = word_type
            seq_counter += 1

            # --- Unrecorded inter-sequence gap ---
            # (post_stim already recorded above; pre_stim of next will be
            #  recorded at the start of the next iteration's loop.
            #  R_TC continues to recover during the unrecorded gap.)
            for _ in range(gap_unrecorded):
                u = thal.step("silence")
                sorn.forward(u, plastic=True)

        if verbose and (bi + 1) % 5 == 0:
            elapsed = time.time() - t0
            frac = (bi + 1) / n_blocks
            eta = elapsed / frac * (1 - frac) if frac > 0 else 0
            print(f"    Block {bi + 1:>3}/{n_blocks}  "
                  f"rate_E={sorn.excitatory_rate:.4f}  "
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
        "N_E": cfg.N_E, "N_U": cfg.N_U,
        "enable_std": cfg.enable_std,
        "ablate_inhibition": cfg.ablate_inhibition,
        "eta_stdp": cfg.eta_stdp, "eta_ip": cfg.eta_ip,
        "std_U": cfg.std_U if cfg.enable_std else 0.0,
        "channels_per_tone": cfg.channels_per_tone,
        "projection_density": cfg.projection_density,
        "input_coverage": input_coverage,
        "thalamic_prob": cfg.thalamic_prob,
        "tc_tau": cfg.tc_tau,
        "tc_U": cfg.tc_U,
        "neuron_type": getattr(cfg, "neuron_type", "binary"),
        "tau_m_E": getattr(cfg, "tau_m_E", 20.0),
        "tau_m_I": getattr(cfg, "tau_m_I", 10.0),
        "v_rest": getattr(cfg, "v_rest", 0.0),
        "v_reset": getattr(cfg, "v_reset", 0.0),
        "tau_trace": getattr(cfg, "tau_trace", 15.0),
        "tone_dur": cfg.tone_dur, "tone_gap": cfg.tone_gap,
        "seq_gap": cfg.seq_gap, "seq_steps": seq_steps,
        "stim_steps": stim_steps,
        "pre_stim_ms": pre_stim, "post_stim_ms": post_stim,
        "n_tones_per_seq": cfg.n_tones_per_seq,
        "deviant_tone_pos": cfg.deviant_tone_pos,
        "n_blocks_per_word": cfg.n_blocks_per_word,
        "n_reps_per_block": cfg.n_reps_per_block,
        "warmup_steps": cfg.warmup_steps,
        "seed": cfg.seed,
        # Sequence-level data
        "seq_states": seq_states,            # (n_total, seq_steps, N_E) uint8
        "seq_pots": seq_pots,                # (n_total, seq_steps, N_E) float32 LFP proxy
        "seq_block": seq_block,              # (n_total,)
        "seq_rep": seq_rep,                  # (n_total,)
        "seq_word": seq_word,                # (n_total,) str
        "block_order": np.array(block_order),
        # Onset-level data
        "onset_states": onset_states[:onset_counter],
        "onset_pots": onset_pots[:onset_counter],
        "onset_block": onset_block[:onset_counter],
        "onset_rep": onset_rep[:onset_counter],
        "onset_tone_pos": onset_tone_pos[:onset_counter],
        "onset_tone_char": onset_tone_char[:onset_counter],
        "onset_word": onset_word[:onset_counter],
        # Sub-population masks (one per variable/deviant tone)
        **{f"mask_{t}": masks[t] for t in var_tones},
        # Encoder
        "W_EU": encoder.W_EU,
        # Network state (final)
        "W_EE": sorn.W_EE,
        "mask_EE": sorn.mask_EE,
        "W_EI": sorn.W_EI,
        "W_IE": sorn.W_IE,
        "T_E": sorn.T_E,
        "T_I": sorn.T_I,
        # Checkpoint (post-warmup)
        "checkpoint_W_EE": checkpoint["W_EE"],
        "checkpoint_T_E": checkpoint["T_E"],
    }

    # Add encoder patterns
    for tone in cfg.tones:
        save_dict[f"pattern_{tone}"] = encoder.patterns[tone]

    fname = f"roving_{cfg.tag}_{ts}.npz"
    sp = out / fname
    np.savez_compressed(str(sp), **save_dict)

    if verbose:
        sz = sp.stat().st_size / 1e6
        print(f"\n  Saved \u2192 {sp}  ({sz:.1f} MB)")
        print(f"{'#' * 65}\n")

    return sp


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Roving Oddball — SORN")
    ap.add_argument("--preset", type=str, default="decoding",
                    help="Preset name (see --list-presets)")
    ap.add_argument("--list-presets", action="store_true",
                    help="Print preset table and exit")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--deviant-pos", type=int, default=None,
                    choices=[1, 2, 3],
                    help="Deviant tone position (1/2/3, default from preset)")
    a = ap.parse_args()

    if a.list_presets:
        list_presets()
        return

    cfg = get_preset(a.preset)
    if a.seed is not None:
        cfg = cfg.replace(seed=a.seed)
    if a.output is not None:
        cfg = cfg.replace(output_dir=a.output)
    if a.deviant_pos is not None:
        cfg = cfg.replace(deviant_tone_pos=a.deviant_pos)

    sp = run_experiment(cfg)
    print(f"Analyse: python -m task.roving.analyze_decoding {sp}")


if __name__ == "__main__":
    main()
