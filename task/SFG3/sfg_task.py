#!/usr/bin/env python3
"""
task/SFG3/sfg_task.py
=====================
Baphy-faithful Stochastic Figure-Ground (SFG) experiment for SORN.

Reproduces the stimulus protocol of Lu, Dutta, Mohammed, Elhilali &
Shamma (2025) iScience 28, 111991:

  • 37 log-spaced frequency channels (1600 Hz center, ±1/+2 octaves).
  • 50-ms pips, 4-Hz/channel cloud with min-50-ms inter-onset spacing
    and ±25-ms uniform jitter (slot-based sampling, vectorised).
  • Synchronous figure chord on 4 / 6 / 8 / 10 frozen channels at
    ~4 Hz with chord onsets forced to t = 0 ms and t = 4950 ms.
  • Cloud pips colliding with figure chord onsets are dropped to keep
    the per-time stimulus envelope flat.
  • 16-s trial: 0.5 s silence | 5 s pre-cloud | 5 s figure | 5 s
    post-cloud | 0.5 s silence.

The full per-trial [TRIAL_MS, n_channels] binary matrices are
generated up-front, then concatenated into a single per-session
schedule and fed to SORN one ms at a time through a vectorised
ThalamicDriver that handles many simultaneously-active channels with
a single R_TC update per ms.

Usage
-----
  python -m task.SFG3.sfg_task
  python -m task.SFG3.sfg_task --preset short --seed 42
"""

from __future__ import annotations

import sys
import argparse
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
from task.SFG3.config import (
    SFGConfig, get_preset,
    TONE_DUR_MS, TONE_RATE_HZ, MIN_ONSET_GAP_MS, ONSET_JITTER_MS,
    CLOUD_WINDOW_MS, CLOUD_GEN_DUR_MS,
    PRE_SILENCE_MS, PRE_CLOUD_MS, FIGURE_MS, POST_CLOUD_MS,
    POST_SILENCE_MS, TRIAL_MS,
    FIGURE_FORCE_FIRST_ONSET_MS, FIGURE_FORCE_LAST_ONSET_MS,
    CENTER_FREQ_HZ, OCTAVE_LO, OCTAVE_HI, STEPS_PER_OCT,
)


# ══════════════════════════════════════════════════════════════════
#  FREQUENCY GRID
# ══════════════════════════════════════════════════════════════════

def channel_frequencies_hz(n_channels: int = 37) -> NDArray:
    """Log-spaced channel frequencies (Hz).

    For the 37-channel grid: f_k = 1600 * 2^(k/12), k = -12..+24.
    """
    if n_channels == 37:
        ks = np.arange(OCTAVE_LO * STEPS_PER_OCT,
                       OCTAVE_HI * STEPS_PER_OCT + 1)  # -12 .. +24
    else:
        ks = np.linspace(OCTAVE_LO * STEPS_PER_OCT,
                         OCTAVE_HI * STEPS_PER_OCT,
                         n_channels)
    return CENTER_FREQ_HZ * 2.0 ** (ks / STEPS_PER_OCT)


# ══════════════════════════════════════════════════════════════════
#  STIMULUS GENERATORS  (Baphy-faithful, vectorised slot sampling)
# ══════════════════════════════════════════════════════════════════

def _generate_channel_cloud_onsets(
    rng: np.random.RandomState,
    total_dur_ms: int = CLOUD_GEN_DUR_MS,
    window_ms:    int = CLOUD_WINDOW_MS,
    rate_hz:      float = TONE_RATE_HZ,
    min_gap_ms:   int = MIN_ONSET_GAP_MS,
    jitter_ms:    int = ONSET_JITTER_MS,
) -> NDArray:
    """Generate jittered onset times (ms) for ONE cloud channel.

    Slot-based: each `window_ms` is divided into `window_ms // min_gap_ms`
    slots; we draw `round(window_ms/1000 * rate_hz)` slots without
    replacement (≥ 50-ms spacing), then jitter each by ±jitter_ms.
    """
    n_per_window = int(round(window_ms / 1000.0 * rate_hz))    # 8 for 2s @ 4Hz
    n_slots      = window_ms // min_gap_ms                      # 40
    if n_per_window > n_slots:
        raise ValueError(f"rate too high: {n_per_window}>{n_slots} slots.")

    starts = np.arange(0, total_dur_ms, window_ms, dtype=np.int64)
    onsets = np.empty(starts.size * n_per_window, dtype=np.float64)

    for i, ws in enumerate(starts):
        slot_idx = rng.choice(n_slots, size=n_per_window, replace=False)
        slot_idx.sort()
        base = ws + slot_idx * min_gap_ms
        jit = rng.uniform(-jitter_ms, jitter_ms, size=n_per_window)
        onsets[i * n_per_window:(i + 1) * n_per_window] = base + jit

    return onsets


def _paint_pips(matrix: NDArray, onsets_ms: NDArray, channel: int,
                tone_dur_ms: int = TONE_DUR_MS) -> List[int]:
    """Paint 50-ms ON intervals into a [T, C] matrix at given onsets.

    Pips whose 50-ms duration would cross the matrix boundary are dropped.
    Returns the list of (clipped) integer onset start times that were
    actually painted.
    """
    T = matrix.shape[0]
    starts: List[int] = []
    for ons in onsets_ms:
        t0 = int(round(ons))
        t1 = t0 + tone_dur_ms
        if t0 < 0 or t1 > T:
            continue
        matrix[t0:t1, channel] = 1
        starts.append(t0)
    return starts


def make_cloud_block(
    rng: np.random.RandomState,
    n_channels: int = 37,
    dur_ms:     int = PRE_CLOUD_MS,
) -> NDArray:
    """Generate a pure tone-cloud block: [dur_ms, n_channels] uint8.

    Each channel independently follows the Baphy cloud algorithm.
    """
    M = np.zeros((dur_ms, n_channels), dtype=np.uint8)
    for ch in range(n_channels):
        onsets = _generate_channel_cloud_onsets(rng,
                                                 total_dur_ms=CLOUD_GEN_DUR_MS)
        _paint_pips(M, onsets, ch)
    return M


def _generate_figure_onsets(
    rng: np.random.RandomState,
    dur_ms:      int = FIGURE_MS,
    rate_hz:     float = TONE_RATE_HZ,
    min_gap_ms:  int = MIN_ONSET_GAP_MS,
    jitter_ms:   int = ONSET_JITTER_MS,
    force_first: int = FIGURE_FORCE_FIRST_ONSET_MS,
    force_last:  int = FIGURE_FORCE_LAST_ONSET_MS,
) -> NDArray:
    """Onset times (ms) for figure CHORDS in the 5-s figure block.

    Mean rate ~ 4 Hz, min-50-ms inter-onset spacing, ±25-ms jitter.
    Forced to include t = 0 ms and t = 4950 ms.
    """
    target_n = int(round(dur_ms / 1000.0 * rate_hz))            # ~ 20
    onsets: List[float] = [float(force_first), float(force_last)]

    # Candidate slot-aligned positions (excluding the forced-end region)
    candidates = np.arange(min_gap_ms, dur_ms - min_gap_ms, min_gap_ms,
                           dtype=np.int64)
    rng.shuffle(candidates)

    for cand in candidates:
        if len(onsets) >= target_n:
            break
        if all(abs(cand - o) >= min_gap_ms for o in onsets):
            onsets.append(float(cand) + rng.uniform(-jitter_ms, jitter_ms))

    onsets.sort()
    return np.asarray(onsets, dtype=np.float64)


def make_figure_block(
    rng: np.random.RandomState,
    n_fig_tones:     int,
    fig_channels_10: Tuple[int, ...],
    n_channels:      int = 37,
    dur_ms:          int = FIGURE_MS,
) -> Tuple[NDArray, NDArray]:
    """Generate a 5-s [dur_ms, n_channels] figure+cloud block.

    Steps:
      1. Lay synchronous figure chord pips on the first `n_fig_tones`
         channels of `fig_channels_10` at the figure-onset times.
      2. Lay cloud pips on every channel; drop any cloud pip whose
         onset falls within ±tone_dur of a figure-chord onset, so the
         total tone-count per ms stays roughly flat.

    Returns
    -------
    M : ndarray [dur_ms, n_channels] uint8
    chord_onsets : ndarray (int) — figure-chord onset times actually
                   painted (may be < target_n if some hit boundary).
    """
    if n_fig_tones > len(fig_channels_10):
        raise ValueError(
            f"n_fig_tones={n_fig_tones} > len(fig_channels_10)="
            f"{len(fig_channels_10)}.")

    M = np.zeros((dur_ms, n_channels), dtype=np.uint8)
    fig_channels = fig_channels_10[:n_fig_tones]

    # ── Figure chord pips ──
    fig_onsets = _generate_figure_onsets(rng, dur_ms=dur_ms)
    chord_starts: List[int] = []
    for ons in fig_onsets:
        t0 = int(round(ons))
        t1 = t0 + TONE_DUR_MS
        if t0 < 0 or t1 > dur_ms:
            continue
        for ch in fig_channels:
            M[t0:t1, ch] = 1
        chord_starts.append(t0)
    chord_starts_arr = np.asarray(chord_starts, dtype=np.int64)

    # ── Cloud pips, dropping ones colliding with figure chord onsets ──
    if chord_starts_arr.size > 0:
        # Forbidden zone around each chord onset: [t0-TONE_DUR, t0+TONE_DUR)
        forbid_lo = chord_starts_arr - TONE_DUR_MS
        forbid_hi = chord_starts_arr + TONE_DUR_MS
    else:
        forbid_lo = forbid_hi = np.empty(0, dtype=np.int64)

    for ch in range(n_channels):
        cloud_onsets = _generate_channel_cloud_onsets(rng)
        # Vectorised collision filter
        ts = np.rint(cloud_onsets).astype(np.int64)
        if forbid_lo.size > 0:
            # collision[i] = True if ts[i] is in any [lo, hi) window
            coll = ((ts[:, None] >= forbid_lo[None, :]) &
                    (ts[:, None] <  forbid_hi[None, :])).any(axis=1)
            kept = cloud_onsets[~coll]
        else:
            kept = cloud_onsets
        _paint_pips(M, kept, ch)

    return M, chord_starts_arr


def make_trial(
    rng: np.random.RandomState,
    n_fig_tones:     int,
    fig_channels_10: Tuple[int, ...],
    n_channels:      int = 37,
) -> Tuple[NDArray, Dict[str, NDArray]]:
    """Build one full 16-s SFG trial.

    Returns
    -------
    M : ndarray [TRIAL_MS, n_channels] uint8
    info : dict with keys
        'figure_start_ms'  — start of figure block within trial
        'figure_end_ms'    — end of figure block within trial
        'chord_onsets_ms'  — figure-chord onsets *relative to trial start*
        'fig_channels'     — channels used for the chord (length n_fig_tones)
        'n_fig_tones'      — chord size
    """
    parts = [
        np.zeros((PRE_SILENCE_MS, n_channels), dtype=np.uint8),
        make_cloud_block(rng, n_channels=n_channels, dur_ms=PRE_CLOUD_MS),
    ]
    fig_start_in_trial = PRE_SILENCE_MS + PRE_CLOUD_MS

    fig_block, chord_starts = make_figure_block(
        rng, n_fig_tones=n_fig_tones,
        fig_channels_10=fig_channels_10,
        n_channels=n_channels, dur_ms=FIGURE_MS,
    )
    parts.append(fig_block)
    parts.append(make_cloud_block(rng, n_channels=n_channels,
                                  dur_ms=POST_CLOUD_MS))
    parts.append(np.zeros((POST_SILENCE_MS, n_channels), dtype=np.uint8))

    M = np.vstack(parts)
    info = {
        "figure_start_ms": fig_start_in_trial,
        "figure_end_ms":   fig_start_in_trial + FIGURE_MS,
        "chord_onsets_ms": chord_starts + fig_start_in_trial,
        "fig_channels":    np.asarray(fig_channels_10[:n_fig_tones],
                                       dtype=np.int64),
        "n_fig_tones":     int(n_fig_tones),
    }
    return M, info


def make_session(
    rng: np.random.RandomState,
    n_trials:        int,
    n_channels:      int,
    fig_channels_10: Tuple[int, ...],
    n_fig_tones_opts: Tuple[int, ...],
    fig_size_mode:   str = "interleave",
) -> Tuple[NDArray, List[Dict]]:
    """Build a full session schedule by concatenating `n_trials` trials.

    Returns
    -------
    schedule : ndarray [n_trials*TRIAL_MS, n_channels] uint8
    trial_info_list : list of per-trial info dicts (with absolute
                      session-time keys 'trial_start_ms' added).
    """
    blocks = []
    info_list: List[Dict] = []
    for t in range(n_trials):
        if fig_size_mode == "interleave":
            n_ft = n_fig_tones_opts[t % len(n_fig_tones_opts)]
        elif fig_size_mode == "fixed":
            n_ft = n_fig_tones_opts[0]
        else:
            raise ValueError(f"Unknown fig_size_mode {fig_size_mode!r}")

        M, info = make_trial(rng, n_fig_tones=n_ft,
                             fig_channels_10=fig_channels_10,
                             n_channels=n_channels)
        info["trial_idx"]      = t
        info["trial_start_ms"] = t * TRIAL_MS
        info["chord_onsets_ms_abs"] = info["chord_onsets_ms"] + t * TRIAL_MS
        info["figure_start_ms_abs"] = info["figure_start_ms"] + t * TRIAL_MS
        info["figure_end_ms_abs"]   = info["figure_end_ms"]   + t * TRIAL_MS
        blocks.append(M)
        info_list.append(info)

    schedule = np.vstack(blocks)
    return schedule, info_list


# ══════════════════════════════════════════════════════════════════
#  TONE ENCODING (37-channel, no overlap → strict tonotopy)
# ══════════════════════════════════════════════════════════════════

class ChannelEncoder:
    """Maps `n_channels` frequency channels to non-overlapping cortical
    sub-populations.  Same logic as SFG2 but generalised to 37 channels.
    """

    def __init__(self, N_U: int, N_E: int, n_channels: int,
                 channels_per_tone: int = 2,
                 projection_density: float = 0.50,
                 input_coverage: float = 0.80,
                 neighbor_overlap: float = 0.0,
                 rng: np.random.RandomState = None):
        self.N_U, self.N_E = N_U, N_E
        self.n_channels = n_channels
        rng = rng or np.random.RandomState()

        # ── Thalamic input neurons per channel ──
        all_ch = rng.permutation(N_U)
        cpt = channels_per_tone
        if n_channels * cpt > N_U:
            raise ValueError(
                f"Need {n_channels*cpt} input neurons but N_U={N_U}.")
        self.tone_channels: Dict[str, NDArray] = {}
        for i in range(n_channels):
            self.tone_channels[f"ch{i+1}"] = np.sort(
                all_ch[i * cpt:(i + 1) * cpt])

        # ── Cortical sub-populations ──
        core_size = max(2, int(N_E * input_coverage / n_channels))
        n_overlap = max(1, int(core_size * neighbor_overlap)) if neighbor_overlap > 0 else 0

        total_needed = n_channels * core_size + (n_channels - 1) * n_overlap
        if total_needed > N_E:
            core_size = max(2, (N_E - (n_channels - 1)) //
                            (n_channels + n_channels - 1))
            n_overlap = max(1, int(core_size * neighbor_overlap)) if neighbor_overlap > 0 else 0

        perm = rng.permutation(N_E)
        idx = 0
        cores: List[NDArray] = []
        for i in range(n_channels):
            end = min(idx + core_size, N_E)
            cores.append(perm[idx:end])
            idx = end
        overlaps: List[NDArray] = []
        if n_overlap > 0:
            for _ in range(n_channels - 1):
                end = min(idx + n_overlap, N_E)
                overlaps.append(perm[idx:end])
                idx = end

        # Hidden (untouched) neurons
        self.hidden_neurons = (np.sort(perm[idx:])
                               if idx < N_E else np.array([], dtype=int))

        self.patterns: Dict[str, NDArray] = {}
        self.tone_neurons: Dict[str, NDArray] = {}
        for i in range(n_channels):
            name = f"ch{i+1}"
            ns = list(cores[i])
            if n_overlap > 0:
                if i > 0 and i - 1 < len(overlaps):
                    ns.extend(overlaps[i - 1])
                if i < len(overlaps):
                    ns.extend(overlaps[i])
            ns = np.sort(np.unique(ns))
            self.tone_neurons[name] = ns
            patt = np.zeros(N_E, dtype=np.float64)
            patt[ns] = 1.0
            self.patterns[name] = patt

        # ── Build W_EU (sparse projection thalamus → cortex) ──
        self.W_EU = np.zeros((N_U, N_E), dtype=np.float64)
        for i in range(n_channels):
            name = f"ch{i+1}"
            chs = self.tone_channels[name]
            nrns = self.tone_neurons[name]
            for ch in chs:
                mask = rng.random(len(nrns)) < projection_density
                if not mask.any():
                    mask[0] = True
                self.W_EU[ch, nrns[mask]] = 1.0

        # ── Pre-compute the "patterns_matrix" for fast multi-channel
        #    encoding — shape (n_channels, N_E) ──
        self.patterns_matrix = np.stack(
            [self.patterns[f"ch{i+1}"] for i in range(n_channels)],
            axis=0).astype(np.float64)

    def encode(self, channel: str) -> NDArray:
        """Return the input pattern for a channel name or 'silence'."""
        if channel == "silence":
            return np.zeros(self.N_E)
        return self.patterns[channel].copy()


# ══════════════════════════════════════════════════════════════════
#  THALAMOCORTICAL DRIVER (vectorised over active channels)
# ══════════════════════════════════════════════════════════════════

class ThalamicDriver:
    """Stochastic Poisson driver with thalamic short-term depression.

    The driver takes a per-ms boolean vector of active channels (length
    n_channels) and:
      1. Builds the union of driven cortical neurons.
      2. Draws Bernoulli(p) spikes for those neurons.
      3. Multiplies by R_TC (current TC resource).
      4. Updates R_TC: recovery everywhere + depression on driven.

    Exactly one R_TC update is applied per ms.
    """

    def __init__(self, encoder: ChannelEncoder, cfg: SFGConfig, seed: int):
        self.encoder = encoder
        self.N_E   = encoder.N_E
        self.p     = float(cfg.thalamic_prob)
        self.tau   = float(cfg.tc_tau)
        self.U     = float(cfg.tc_U)
        self.R_TC  = np.ones(self.N_E, dtype=np.float64)
        self.rng   = np.random.RandomState(seed)

    def reset(self) -> None:
        self.R_TC[:] = 1.0

    def step(self, channel: str) -> NDArray:
        """Single-channel step (used during warmup)."""
        if channel == "silence":
            self.R_TC += (1.0 - self.R_TC) / self.tau
            np.clip(self.R_TC, 0.0, 1.0, out=self.R_TC)
            return np.zeros(self.N_E)
        active_mask = np.zeros(self.encoder.n_channels, dtype=bool)
        active_mask[int(channel[2:]) - 1] = True
        return self.step_vector(active_mask)

    def step_vector(self, active_mask: NDArray) -> NDArray:
        """One ms step driven by a boolean (n_channels,) mask.

        Vectorised: builds the driven-neuron mask via OR-ing the rows of
        `encoder.patterns_matrix` selected by `active_mask`.
        """
        if not active_mask.any():
            self.R_TC += (1.0 - self.R_TC) / self.tau
            np.clip(self.R_TC, 0.0, 1.0, out=self.R_TC)
            return np.zeros(self.N_E)

        # Driven cortical neurons = OR over active channels' patterns
        driven = (self.encoder.patterns_matrix[active_mask].sum(axis=0) > 0)
        S_raw = np.zeros(self.N_E, dtype=np.float64)
        n_drv = int(driven.sum())
        if n_drv > 0:
            S_raw[driven] = (self.rng.random(n_drv) < self.p).astype(np.float64)
        u = S_raw * self.R_TC
        self.R_TC += (1.0 - self.R_TC) / self.tau - self.U * self.R_TC * S_raw
        np.clip(self.R_TC, 0.0, 1.0, out=self.R_TC)
        return u


# ══════════════════════════════════════════════════════════════════
#  MAIN EXPERIMENT
# ══════════════════════════════════════════════════════════════════

def run_sfg(cfg: SFGConfig, verbose: bool = True) -> Path:
    """Run one full SFG3 session (n_trials × 16 s).

    Builds SORN, warms it up on the cloud-only stimulus statistics,
    generates the per-trial Baphy-faithful schedule, and steps the
    network ms-by-ms with full plasticity.  Records the entire spike
    history plus W_EE snapshots at key timepoints.
    """
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    rng = np.random.RandomState(cfg.seed)

    # ── Build SORN ──────────────────────────────────────────────
    std_p = None
    if cfg.enable_std:
        std_p = STDParams(tau=cfg.std_tau, weights=cfg.std_weights,
                          U=cfg.std_U, dt=cfg.std_dt)
    warmup_ip = cfg.warmup_eta_ip
    warmup_stdp = (cfg.warmup_eta_stdp if cfg.warmup_eta_stdp is not None
                   else cfg.eta_stdp)
    params = SornParams(
        N_E=cfg.N_E, N_U=cfg.N_U,
        eta_stdp=warmup_stdp, eta_ip=warmup_ip,
        lambda_W=cfg.lambda_W, sp_enable=cfg.sp_enable,
        sp_interval=cfg.sp_interval,
        sp_prune_threshold=cfg.sp_prune_threshold,
        enable_std=cfg.enable_std, std_params=std_p,
        noise_std=cfg.noise_std,
        H_IP=cfg.H_IP, sn_target=cfg.sn_target,
        neuron_type=cfg.neuron_type,
        tau_m_E=cfg.tau_m_E, tau_m_I=cfg.tau_m_I,
        v_rest=cfg.v_rest, v_reset=cfg.v_reset,
        tau_trace=cfg.tau_trace,
        seed=cfg.seed,
    )
    sorn = SORN(params)

    # ── Apply inhibition-gain scaling on W_EI ──
    # W_EI is built row-normalised (Σ_j = 1) inside SORN.__init__; we
    # rescale it here so that all inhibitory→excitatory weights are
    # multiplied by `cfg.inhibition_gain` (default 1.0 = paper).
    if cfg.inhibition_gain != 1.0:
        sorn.W_EI *= float(cfg.inhibition_gain)

    # ── Encoder & driver ────────────────────────────────────────
    encoder = ChannelEncoder(
        cfg.N_U, cfg.N_E, cfg.n_channels,
        channels_per_tone=cfg.channels_per_tone,
        projection_density=cfg.projection_density,
        input_coverage=cfg.input_coverage,
        neighbor_overlap=cfg.neighbor_overlap,
        rng=np.random.RandomState(cfg.seed + 100),
    )
    thal = ThalamicDriver(encoder, cfg, seed=cfg.seed + 200)

    if verbose:
        print(f"\n{'#' * 70}")
        print(f"  STOCHASTIC FIGURE-GROUND  (Baphy-faithful, SFG3) "
              f"[{cfg.name}]")
        print(f"{'#' * 70}")
        print(f"  N_E={cfg.N_E}  N_U={cfg.N_U}  channels={cfg.n_channels}  "
              f"STD={'ON' if cfg.enable_std else 'OFF'}  "
              f"inh_gain={cfg.inhibition_gain}")
        print(f"  Trial = 0.5 + 5 + 5 + 5 + 0.5 = 16 s  "
              f"({TRIAL_MS} ms)  ×  {cfg.n_trials} trials  "
              f"= {cfg.total_ms / 1000:.1f} s session")
        print(f"  Cloud: 4 Hz/ch, min-50-ms spacing, ±25-ms jitter")
        print(f"  Figure: chord on first n_fig_tones of "
              f"channels {list(cfg.fig_channels_10)}")
        print(f"  numFigTones {cfg.fig_size_mode}: "
              f"{list(cfg.n_fig_tones_opts)}")
        # Per-channel neuron counts (compact summary)
        sizes = [len(encoder.tone_neurons[f"ch{i+1}"])
                 for i in range(cfg.n_channels)]
        print(f"  Cortical sub-pop sizes: "
              f"min={min(sizes)} max={max(sizes)} "
              f"mean={np.mean(sizes):.1f} hidden={len(encoder.hidden_neurons)}")

    # ── Warmup ──────────────────────────────────────────────────
    if verbose:
        print(f"\n  Warmup ({cfg.warmup_steps:,} steps)...")
        t0 = time.time()
    _warmup(sorn, thal, encoder, cfg.warmup_steps, rng, verbose=verbose)
    if verbose:
        ws = sorn.weight_stats()
        print(f"  Warmup done in {time.time() - t0:.1f}s  "
              f"W_mean={ws['mean']:.4f}  rate_E={sorn.excitatory_rate:.4f}")

    # Switch plasticity rates
    if cfg.eta_ip != warmup_ip:
        sorn.p.eta_ip = cfg.eta_ip
    if cfg.eta_stdp != warmup_stdp:
        sorn.p.eta_stdp = cfg.eta_stdp

    W_EE_warmup = sorn.W_EE.copy()

    # ── Generate session schedule ───────────────────────────────
    if verbose:
        print(f"\n  Generating session schedule "
              f"({cfg.n_trials} × {TRIAL_MS} ms)...")
        t0 = time.time()
    stim_rng = np.random.RandomState(cfg.seed + 500)
    schedule, trial_infos = make_session(
        stim_rng,
        n_trials=cfg.n_trials,
        n_channels=cfg.n_channels,
        fig_channels_10=cfg.fig_channels_10,
        n_fig_tones_opts=cfg.n_fig_tones_opts,
        fig_size_mode=cfg.fig_size_mode,
    )
    total_ms = schedule.shape[0]
    if verbose:
        # Sanity: per-channel pip counts
        pip_counts = (np.diff(np.vstack([np.zeros((1, cfg.n_channels),
                                                  dtype=np.uint8),
                                         schedule]), axis=0) > 0).sum(axis=0)
        active_ms = schedule.sum(axis=0)
        print(f"  Schedule built in {time.time() - t0:.1f}s  "
              f"total={total_ms} ms")
        print(f"    Per-channel pips:  min={int(pip_counts.min())}  "
              f"max={int(pip_counts.max())}  "
              f"mean={pip_counts.mean():.1f}")
        print(f"    Per-channel ms ON: min={int(active_ms.min())}  "
              f"max={int(active_ms.max())}  "
              f"mean={active_ms.mean():.1f}")
        print(f"    Cloud duty cycle / channel ≈ "
              f"{active_ms.mean() / total_ms:.3f}  "
              f"(expected ≈ {TONE_RATE_HZ * TONE_DUR_MS / 1000.0:.3f})")

    # ── Run experiment ──────────────────────────────────────────
    spike_history = np.zeros((total_ms, cfg.N_E), dtype=np.uint8)
    snap_idxs = sorted({0, total_ms // 4, total_ms // 2, (3 * total_ms) // 4})
    W_EE_snapshots: Dict[str, NDArray] = {}

    if verbose:
        print(f"\n  Running session ({total_ms} ms)...")
        t0 = time.time()

    schedule_bool = schedule.astype(bool)
    snap_set = set(snap_idxs)
    log_every_ms = max(TRIAL_MS, 10_000)

    for ms in range(total_ms):
        if ms in snap_set:
            W_EE_snapshots[f"ms_{ms}"] = sorn.W_EE.copy()
        u = thal.step_vector(schedule_bool[ms])
        sorn.forward(u, plastic=True)
        spike_history[ms] = sorn.x.astype(np.uint8)

        if verbose and (ms + 1) % log_every_ms == 0:
            elapsed = time.time() - t0
            frac = (ms + 1) / total_ms
            eta = elapsed / frac * (1 - frac) if frac > 0 else 0
            trial_num = (ms + 1) // TRIAL_MS
            print(f"    ms {ms + 1:>7,}/{total_ms:,}  "
                  f"(~trial {trial_num}/{cfg.n_trials})  "
                  f"rate_E={sorn.excitatory_rate:.4f}  "
                  f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    W_EE_final = sorn.W_EE.copy()
    W_EE_snapshots["final"] = W_EE_final

    if verbose:
        print(f"  Done in {time.time() - t0:.1f}s.")

    # ── Save ────────────────────────────────────────────────────
    save_dict = {
        # Config
        "preset": cfg.name,
        "N_E": cfg.N_E, "N_U": cfg.N_U,
        "n_channels": cfg.n_channels,
        "n_trials":   cfg.n_trials,
        "trial_ms":   TRIAL_MS,
        "tone_dur":   TONE_DUR_MS,
        "tone_rate_hz":     TONE_RATE_HZ,
        "min_onset_gap_ms": MIN_ONSET_GAP_MS,
        "onset_jitter_ms":  ONSET_JITTER_MS,
        "pre_silence_ms":   PRE_SILENCE_MS,
        "pre_cloud_ms":     PRE_CLOUD_MS,
        "figure_ms":        FIGURE_MS,
        "post_cloud_ms":    POST_CLOUD_MS,
        "post_silence_ms":  POST_SILENCE_MS,
        "fig_channels_10":  np.asarray(cfg.fig_channels_10, dtype=np.int64),
        "n_fig_tones_opts": np.asarray(cfg.n_fig_tones_opts, dtype=np.int64),
        "fig_size_mode":    cfg.fig_size_mode,
        "seed":             cfg.seed,
        "eta_stdp": cfg.eta_stdp, "eta_ip": cfg.eta_ip,
        "std_U":            cfg.std_U if cfg.enable_std else 0.0,
        "thalamic_prob":    cfg.thalamic_prob,
        "tc_tau":           cfg.tc_tau, "tc_U": cfg.tc_U,
        "inhibition_gain":  cfg.inhibition_gain,
        "warmup_steps":     cfg.warmup_steps,
        "freqs_hz":         channel_frequencies_hz(cfg.n_channels),
        # Data
        "spike_history":    spike_history,            # (total_ms, N_E)
        "channel_active":   schedule,                 # (total_ms, n_channels)
        # Network snapshots
        "W_EE_warmup":      W_EE_warmup,
        "W_EE_final":       W_EE_final,
        "W_EU":             encoder.W_EU,
    }

    # Encoder patterns + per-channel neuron sets
    for i in range(cfg.n_channels):
        name = f"ch{i+1}"
        save_dict[f"pattern_{name}"] = encoder.patterns[name]
        save_dict[f"neurons_{name}"] = encoder.tone_neurons[name]
    save_dict["hidden_neurons"] = encoder.hidden_neurons

    # W_EE snapshots
    for key, W in W_EE_snapshots.items():
        save_dict[f"W_EE_snapshot_{key}"] = W

    # Per-trial metadata (flat arrays)
    save_dict["trial_n_fig_tones"]      = np.asarray(
        [info["n_fig_tones"] for info in trial_infos], dtype=np.int64)
    save_dict["trial_start_ms"]         = np.asarray(
        [info["trial_start_ms"] for info in trial_infos], dtype=np.int64)
    save_dict["trial_figure_start_ms"]  = np.asarray(
        [info["figure_start_ms_abs"] for info in trial_infos], dtype=np.int64)
    save_dict["trial_figure_end_ms"]    = np.asarray(
        [info["figure_end_ms_abs"]   for info in trial_infos], dtype=np.int64)
    # Variable-length per-trial chord onsets → object array
    chord_onsets = np.empty(len(trial_infos), dtype=object)
    for i, info in enumerate(trial_infos):
        chord_onsets[i] = info["chord_onsets_ms_abs"].astype(np.int64)
    save_dict["trial_chord_onsets_ms"] = chord_onsets
    fig_chans = np.empty(len(trial_infos), dtype=object)
    for i, info in enumerate(trial_infos):
        fig_chans[i] = info["fig_channels"]
    save_dict["trial_fig_channels"] = fig_chans

    fname = f"sfg3_{cfg.tag}_{ts}.npz"
    path = out / fname
    np.savez_compressed(str(path), **save_dict)
    sz = path.stat().st_size / 1024**2
    if verbose:
        print(f"\n{'#' * 70}")
        print(f"  Saved -> {path}  ({sz:.1f} MB)")
        print(f"{'#' * 70}")
        print(f"\nAnalyse:")
        print(f"  python -m task.SFG3.plot_sfg {path.resolve()}")
    return path


def _warmup(sorn: SORN, thal: ThalamicDriver, encoder: ChannelEncoder,
            n_steps: int, rng: np.random.RandomState,
            verbose: bool = True) -> None:
    """Warm up the network on cloud-only stimulus statistics.

    We re-use the Baphy cloud generator to drive the warmup so the
    network adapts to the same spectro-temporal statistics it will see
    during the experiment (figure block excluded).
    """
    n_channels = encoder.n_channels
    steps_done = 0
    while steps_done < n_steps:
        # Generate one 5-s cloud block worth of activity
        block = make_cloud_block(rng, n_channels=n_channels,
                                 dur_ms=PRE_CLOUD_MS).astype(bool)
        for ms in range(block.shape[0]):
            u = thal.step_vector(block[ms])
            sorn.forward(u, plastic=True)
            steps_done += 1
            if steps_done >= n_steps:
                break
        if verbose and steps_done % 10_000 < PRE_CLOUD_MS:
            print(f"    step {steps_done:>7,}  "
                  f"rate_E={sorn.excitatory_rate:.4f}")


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="SFG3 experiment "
                                              "(Baphy-faithful)")
    ap.add_argument("--preset",   type=str, default="default",
                    help="Config preset: default | short | long")
    ap.add_argument("--seed",     type=int, default=None)
    ap.add_argument("--n-trials", type=int, default=None)
    ap.add_argument("--fig-size-mode", type=str, default=None,
                    choices=["interleave", "fixed"])
    args = ap.parse_args()

    overrides = {}
    if args.seed is not None:        overrides["seed"]     = args.seed
    if args.n_trials is not None:    overrides["n_trials"] = args.n_trials
    if args.fig_size_mode is not None:
        overrides["fig_size_mode"] = args.fig_size_mode

    cfg = get_preset(args.preset, **overrides)
    run_sfg(cfg)


if __name__ == "__main__":
    main()
