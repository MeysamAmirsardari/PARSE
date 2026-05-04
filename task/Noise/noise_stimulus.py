"""
noise_stimulus.py — Spatio-temporal noise pattern generators for SORN.
========================================================================

Abstracts the acoustic front-end of the Agus et al. (2010) / Lu et al.
repeated-noise paradigm into binary spike patterns compatible with the
SORN's N_E-dimensional input drive.

Stimulus types
--------------
Novel Noise (N):
    A freshly generated random binary matrix of shape ``(tone_dur, N_E)``
    for every single presentation.  Each time-step independently samples
    ``N_U`` active input neurons (Bernoulli process with rate N_U / N_E),
    producing a dense, high-entropy spatio-temporal pattern.

Repeated Noise (RN):
    A *frozen* randomly generated matrix of the same shape, stored in
    memory and presented identically on every RN trial.  This is the
    analogue of the "RefRN" stimulus in the psychoacoustic literature.

Gap:
    A silent (all-zero) interval of ``gap_dur`` time-steps inserted
    between consecutive noise presentations, mimicking the inter-stimulus
    interval.

Classes
-------
NoiseStimulus
    Generates and manages N, RN, and gap patterns.
StimulusStream
    Assembles a full experimental stream of interleaved N and RN trials
    with gap separators and emits per-time-step input vectors together
    with trial metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


# ──────────────────────────────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────────────────────────────

@dataclass
class NoiseStimulusConfig:
    """All tuneable parameters for the noise stimulus module.

    Attributes
    ----------
    N_E : int
        Excitatory population size (must match the SORN).
    N_U : int
        Number of active input neurons per time-step.  Controls the
        sparsity / density of each input frame.
    tone_dur : int
        Duration of each noise snippet in discrete time-steps.
    gap_dur : int
        Duration of the silent inter-stimulus gap (time-steps).
    input_rate : float or None
        Probability that any single neuron is active at any time-step
        within a noise snippet.  If ``None``, defaults to ``N_U / N_E``
        (matching the mean input rate of the counting task).
    seed : int
        Random seed for reproducibility.
    """

    N_E: int = 200
    N_U: int = 10
    tone_dur: int = 50
    gap_dur: int = 10
    input_rate: Optional[float] = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.input_rate is None:
            self.input_rate = self.N_U / self.N_E


# ──────────────────────────────────────────────────────────────────────
#  Noise Stimulus
# ──────────────────────────────────────────────────────────────────────

class NoiseStimulus:
    """Generates and caches Novel and Repeated noise spike patterns.

    Parameters
    ----------
    cfg : NoiseStimulusConfig
        Stimulus configuration.
    """

    def __init__(self, cfg: NoiseStimulusConfig) -> None:
        self.cfg = cfg
        self._rng = np.random.RandomState(cfg.seed)

        # Pre-generate the frozen Repeated Noise (RN) pattern
        self._rn_pattern: NDArray[np.float64] = self._generate_noise_snippet()

        # Pre-allocate the gap (all-zero) vector
        self._gap_vector = np.zeros(cfg.N_E, dtype=np.float64)

    # ── Public API ───────────────────────────────────────────

    def novel_noise(self) -> NDArray[np.float64]:
        """Generate a *fresh* noise snippet.

        Returns
        -------
        pattern : ndarray, shape (tone_dur, N_E)
            Binary spike matrix — each row is one time-step's input drive.
        """
        return self._generate_noise_snippet()

    @property
    def repeated_noise(self) -> NDArray[np.float64]:
        """Return the frozen Repeated Noise pattern (read-only view).

        Returns
        -------
        pattern : ndarray, shape (tone_dur, N_E)
        """
        return self._rn_pattern

    def gap(self) -> NDArray[np.float64]:
        """Return the gap (silence) pattern.

        Returns
        -------
        pattern : ndarray, shape (gap_dur, N_E)
        """
        return np.zeros(
            (self.cfg.gap_dur, self.cfg.N_E), dtype=np.float64
        )

    # ── Private helpers ──────────────────────────────────────

    def _generate_noise_snippet(self) -> NDArray[np.float64]:
        """Sample a random binary spatio-temporal pattern.

        Each element is independently drawn from Bernoulli(input_rate).
        """
        return (
            self._rng.rand(self.cfg.tone_dur, self.cfg.N_E)
            < self.cfg.input_rate
        ).astype(np.float64)


# ──────────────────────────────────────────────────────────────────────
#  Trial Metadata
# ──────────────────────────────────────────────────────────────────────

@dataclass
class TrialMeta:
    """Metadata for a single noise trial.

    Attributes
    ----------
    trial_idx : int
        Zero-based trial ordinal within the stream.
    trial_type : str
        ``'RN'`` for Repeated Noise, ``'N'`` for Novel Noise.
    onset_step : int
        Global time-step at which this trial's noise begins
        (after the gap).
    offset_step : int
        Global time-step at which this trial's noise ends.
    rn_presentation_count : int
        Cumulative number of RN presentations up to and including
        this trial (0 for Novel trials).
    """

    trial_idx: int = 0
    trial_type: str = "N"
    onset_step: int = 0
    offset_step: int = 0
    rn_presentation_count: int = 0


# ──────────────────────────────────────────────────────────────────────
#  Stimulus Stream Builder
# ──────────────────────────────────────────────────────────────────────

class StimulusStream:
    """Assemble a full experimental stream of interleaved N and RN trials.

    The stream is a flat sequence of per-time-step input vectors, with
    metadata tracking which trial each time-step belongs to.

    Parameters
    ----------
    stimulus : NoiseStimulus
        The stimulus generator (owns the frozen RN pattern).
    n_trials : int
        Total number of noise presentations.
    prob_rn : float
        Probability that any given trial is an RN trial.
    seed : int
        Random seed governing the trial sequence (separate from the
        stimulus generator's seed to allow independent control).
    """

    def __init__(
        self,
        stimulus: NoiseStimulus,
        n_trials: int,
        prob_rn: float = 0.2,
        seed: int = 99,
    ) -> None:
        self.stim = stimulus
        self.n_trials = n_trials
        self.prob_rn = prob_rn
        self._rng = np.random.RandomState(seed)

        # Build the stream
        self.inputs: List[NDArray[np.float64]] = []
        self.trials: List[TrialMeta] = []
        self._build()

    @property
    def total_steps(self) -> int:
        """Total number of discrete time-steps in the stream."""
        return len(self.inputs)

    def _build(self) -> None:
        """Construct the interleaved stimulus sequence."""
        cfg = self.stim.cfg
        rn_count = 0
        global_step = 0

        for trial_idx in range(self.n_trials):
            # Decide trial type
            is_rn = self._rng.rand() < self.prob_rn
            trial_type = "RN" if is_rn else "N"

            # Get the noise pattern
            if is_rn:
                rn_count += 1
                pattern = self.stim.repeated_noise  # frozen
            else:
                pattern = self.stim.novel_noise()  # fresh

            # Insert gap before the noise (except possibly first trial)
            if trial_idx > 0:
                gap = self.stim.gap()
                for t in range(cfg.gap_dur):
                    self.inputs.append(gap[t])
                    global_step += 1

            # Record trial onset
            onset = global_step

            # Insert the noise pattern
            for t in range(cfg.tone_dur):
                self.inputs.append(pattern[t])
                global_step += 1

            offset = global_step

            self.trials.append(
                TrialMeta(
                    trial_idx=trial_idx,
                    trial_type=trial_type,
                    onset_step=onset,
                    offset_step=offset,
                    rn_presentation_count=rn_count if is_rn else 0,
                )
            )

    def trial_schedule_summary(self) -> Dict[str, int]:
        """Return a quick count of N vs RN trials."""
        n_rn = sum(1 for t in self.trials if t.trial_type == "RN")
        return {"total": self.n_trials, "RN": n_rn, "N": self.n_trials - n_rn}
