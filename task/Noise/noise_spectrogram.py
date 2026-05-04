"""
noise_spectrogram.py — Tonotopic spectrogram front-end for SORN.
===================================================================

Converts White Gaussian Noise (WGN) into biologically plausible
Poisson spike trains via a Mel-filterbank spectrogram, replicating
the auditory pathway from cochlea → Field L → NCM.

Stimulus classes (Lu, Fishbein et al., J. Neurosci. draft):

    N  (Noise):  1 s WGN, freshly generated every trial.
    RN (Repeated Noise): 0.5 s WGN concatenated with itself → 1 s.
                         Different random seed each trial.
    FRN (Frozen Repeated Noise): Same as RN, but identical across
                         all trials within a session (same seed).

Spike-encoding strategy
-----------------------
The continuous Mel-spectrogram amplitudes are normalised to [0, 1]
and treated as instantaneous Poisson firing probabilities:

    P_spike(f, t) = R_max × S_norm(f, t) × dt

where R_max is the peak rate (default 0.4, i.e. 40 % probability
at maximum amplitude), S_norm is the normalised spectrogram, and
dt = 1 (one SORN timestep).

For FRN, the **spectrogram is frozen** but Poisson spikes are
re-sampled each presentation.  This models auditory-nerve jitter
and provides the trial-to-trial variability that STDP requires
to carve a robust average engram rather than memorising a single
spike realisation.

Dependencies: numpy, scipy
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.signal import stft as scipy_stft


# ──────────────────────────────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────────────────────────────

@dataclass
class SpectrogramConfig:
    """Parameters for the acoustic front-end.

    All durations are in seconds; internal conversion to samples and
    SORN timesteps is handled transparently.

    Attributes
    ----------
    fs : int
        Audio sample rate (Hz).  22 050 is sufficient for the 0–8 kHz
        range relevant to zebra finch hearing.
    stim_dur : float
        Total stimulus duration (s).  Paper: 1.0 s.
    segment_dur : float
        Duration of the repeated segment in RN/FRN (s).  Paper: 0.5 s.
    n_fft : int
        FFT window length for STFT (samples).
    hop_length : int
        STFT hop size (samples).  Controls temporal resolution.
        Default 221 at fs=22050 → ~10 ms per frame → 100 frames / s.
    n_mels : int
        Number of Mel-frequency channels (= N_U input neurons).
    f_min : float
        Lowest Mel filter centre frequency (Hz).
    f_max : float
        Highest Mel filter centre frequency (Hz).
        Zebra finch hearing: ~250 Hz – 8 kHz.
    peak_rate : float
        Maximum Poisson firing probability per timestep at full
        spectrogram amplitude.  0.4 → 40 % chance.
    seed : int
        Master random seed for reproducibility.
    """

    fs: int = 22050
    stim_dur: float = 1.0
    segment_dur: float = 0.5
    n_fft: int = 512
    hop_length: int = 221
    n_mels: int = 64
    f_min: float = 250.0
    f_max: float = 8000.0
    peak_rate: float = 0.4
    sparsity_fraction: float = 0.10
    seed: int = 42

    @property
    def stim_samples(self) -> int:
        """Number of audio samples per stimulus."""
        return int(self.fs * self.stim_dur)

    @property
    def segment_samples(self) -> int:
        """Number of audio samples per repeated segment."""
        return int(self.fs * self.segment_dur)

    @property
    def n_frames(self) -> int:
        """Number of STFT frames (= SORN timesteps per stimulus)."""
        return int(np.ceil(self.stim_samples / self.hop_length))

    @property
    def N_U(self) -> int:
        """Alias for n_mels — number of input neurons."""
        return self.n_mels


# ──────────────────────────────────────────────────────────────────────
#  Mel Filterbank (pure NumPy, no librosa dependency)
# ──────────────────────────────────────────────────────────────────────

def _hz_to_mel(f: float) -> float:
    """Convert Hz to Mel scale (HTK formula)."""
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m: float) -> float:
    """Convert Mel to Hz."""
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(
    n_mels: int,
    n_fft: int,
    fs: int,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
) -> NDArray[np.float64]:
    """Build a Mel-scale triangular filterbank matrix.

    Returns
    -------
    filters : ndarray, shape (n_mels, n_fft // 2 + 1)
        Each row is one triangular filter in the linear-frequency domain.
    """
    if f_max is None:
        f_max = fs / 2.0

    n_freqs = n_fft // 2 + 1
    mel_min = _hz_to_mel(f_min)
    mel_max = _hz_to_mel(f_max)

    # Mel-spaced centre frequencies
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = np.array([_mel_to_hz(m) for m in mel_points])

    # Map Hz to FFT bin indices
    bin_points = np.floor((n_fft + 1) * hz_points / fs).astype(int)

    # Linear frequency axis
    fft_freqs = np.linspace(0, fs / 2.0, n_freqs)

    filters = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        f_left = hz_points[i]
        f_centre = hz_points[i + 1]
        f_right = hz_points[i + 2]

        # Rising slope
        up = (fft_freqs - f_left) / max(f_centre - f_left, 1e-10)
        # Falling slope
        down = (f_right - fft_freqs) / max(f_right - f_centre, 1e-10)
        filters[i] = np.maximum(0, np.minimum(up, down))

    return filters


# ──────────────────────────────────────────────────────────────────────
#  Core Transforms
# ──────────────────────────────────────────────────────────────────────

def generate_wgn(n_samples: int, rng: np.random.RandomState) -> NDArray:
    """Generate a 1-D White Gaussian Noise waveform, normalised to [-1, 1]."""
    wav = rng.randn(n_samples).astype(np.float64)
    wav /= np.max(np.abs(wav)) + 1e-12
    return wav


def waveform_to_mel_spectrogram(
    wav: NDArray,
    cfg: SpectrogramConfig,
) -> NDArray[np.float64]:
    """Convert a 1-D waveform to a Mel-scaled power spectrogram.

    Returns
    -------
    mel_spec : ndarray, shape (n_mels, n_frames)
        Log-power Mel spectrogram, min-max normalised to [0, 1].
    """
    # STFT
    _, _, Zxx = scipy_stft(
        wav,
        fs=cfg.fs,
        nperseg=cfg.n_fft,
        noverlap=cfg.n_fft - cfg.hop_length,
        boundary=None,
        padded=False,
    )
    power = np.abs(Zxx) ** 2  # (n_freqs, n_frames)

    # Apply Mel filterbank
    fb = mel_filterbank(cfg.n_mels, cfg.n_fft, cfg.fs, cfg.f_min, cfg.f_max)
    mel_power = fb @ power  # (n_mels, n_frames)

    # Log-compress (floor at -80 dB relative to peak)
    mel_power = np.maximum(mel_power, 1e-10)
    mel_db = 10.0 * np.log10(mel_power)
    mel_db -= mel_db.max()
    mel_db = np.maximum(mel_db, -80.0)

    # Normalise to [0, 1]
    mel_norm = (mel_db + 80.0) / 80.0
    return mel_norm


def spectrogram_to_poisson_spikes(
    mel_spec: NDArray,
    peak_rate: float,
    rng: np.random.RandomState,
    sparsity_fraction: float = 0.10,
) -> NDArray[np.float64]:
    """Convert a normalised Mel spectrogram into a *sparse* Poisson spike matrix.

    At each time-step, only the top ``sparsity_fraction`` of frequency
    channels (by amplitude) are eligible to spike.  All others are
    zeroed.  This prevents runaway excitation from dense WGN input and
    preserves the SORN's W_EE engram under Synaptic Normalization.

    Parameters
    ----------
    mel_spec : (n_mels, n_frames) in [0, 1]
    peak_rate : float in (0, 1]
    rng : RandomState
    sparsity_fraction : float
        Fraction of channels allowed to fire per timestep (default 0.10).

    Returns
    -------
    spikes : (n_frames, n_mels)  — transposed for SORN compatibility.
    """
    n_mels, n_frames = mel_spec.shape
    k = max(1, int(np.ceil(sparsity_fraction * n_mels)))

    # Poisson sampling on full spectrogram
    prob = mel_spec * peak_rate  # (n_mels, n_frames)
    raw_spikes = (rng.rand(*prob.shape) < prob).astype(np.float64)

    # Apply top-k sparsity mask per timestep
    for t in range(n_frames):
        col = mel_spec[:, t]
        threshold = np.partition(col, -k)[-k] if k < n_mels else 0.0
        mask = col >= threshold
        raw_spikes[:, t] *= mask

    return raw_spikes.T  # → (n_frames, n_mels)


# ──────────────────────────────────────────────────────────────────────
#  Stimulus Manager
# ──────────────────────────────────────────────────────────────────────

@dataclass
class TrialInfo:
    """Metadata for a single stimulus presentation."""

    trial_idx: int = 0
    stim_type: str = "N"          # "N", "RN", "FRN"
    onset_step: int = 0           # global SORN timestep at stimulus onset
    offset_step: int = 0          # global timestep at stimulus offset
    presentation_num: int = 0     # how many times this stim type has been shown
    frn_cumulative: int = 0       # cumulative FRN count (0 for N/RN)


class NCMStimulusGenerator:
    """Generates and manages N, RN, and FRN stimuli for the NCM paradigm.

    Parameters
    ----------
    cfg : SpectrogramConfig
    N_E : int
        Excitatory population size in the SORN.  The spike matrix
        is zero-padded from n_mels to N_E so it can be fed directly
        as the input drive vector.
    """

    def __init__(self, cfg: SpectrogramConfig, N_E: int = 200) -> None:
        self.cfg = cfg
        self.N_E = N_E
        self._rng = np.random.RandomState(cfg.seed)

        # Pre-generate the frozen FRN waveform and its spectrogram
        self._frn_wav = self._make_repeated_waveform(seed_offset=9999)
        self._frn_spec = waveform_to_mel_spectrogram(self._frn_wav, cfg)

    # ── Public API ───────────────────────────────────────────

    def generate_N(self) -> Tuple[NDArray, NDArray, NDArray]:
        """Generate a Novel Noise trial.

        Returns (waveform, spectrogram, spike_matrix).
        Spike matrix shape: (n_frames, N_E).
        """
        wav = generate_wgn(self.cfg.stim_samples, self._rng)
        spec = waveform_to_mel_spectrogram(wav, self.cfg)
        spikes = self._spec_to_padded_spikes(spec)
        return wav, spec, spikes

    def generate_RN(self) -> Tuple[NDArray, NDArray, NDArray]:
        """Generate a (non-frozen) Repeated Noise trial.

        A fresh 0.5 s segment is concatenated with itself.
        """
        wav = self._make_repeated_waveform()
        spec = waveform_to_mel_spectrogram(wav, self.cfg)
        spikes = self._spec_to_padded_spikes(spec)
        return wav, spec, spikes

    def generate_FRN(self) -> Tuple[NDArray, NDArray, NDArray]:
        """Generate a Frozen Repeated Noise trial.

        Spectrogram is frozen; Poisson spikes are freshly sampled
        (auditory-nerve jitter).
        """
        spikes = self._spec_to_padded_spikes(self._frn_spec)
        return self._frn_wav.copy(), self._frn_spec.copy(), spikes

    @property
    def frn_waveform(self) -> NDArray:
        return self._frn_wav.copy()

    @property
    def frn_spectrogram(self) -> NDArray:
        return self._frn_spec.copy()

    @property
    def n_frames(self) -> int:
        """Number of SORN timesteps per stimulus."""
        return self._frn_spec.shape[1]

    # ── Private helpers ──────────────────────────────────────

    def _make_repeated_waveform(
        self, seed_offset: int = 0
    ) -> NDArray:
        """Create a repeated noise: 0.5 s segment concatenated ×2."""
        if seed_offset != 0:
            rng = np.random.RandomState(self.cfg.seed + seed_offset)
        else:
            rng = self._rng
        segment = generate_wgn(self.cfg.segment_samples, rng)
        return np.concatenate([segment, segment])

    def _spec_to_padded_spikes(self, spec: NDArray) -> NDArray:
        """Poisson-encode a spectrogram and zero-pad to N_E columns.

        Parameters
        ----------
        spec : (n_mels, n_frames)

        Returns
        -------
        padded : (n_frames, N_E)
        """
        spikes = spectrogram_to_poisson_spikes(
            spec, self.cfg.peak_rate, self._rng,
            sparsity_fraction=self.cfg.sparsity_fraction,
        )  # (n_frames, n_mels)
        n_frames = spikes.shape[0]
        n_mels = spikes.shape[1]
        if n_mels >= self.N_E:
            return spikes[:, : self.N_E]
        padded = np.zeros((n_frames, self.N_E), dtype=np.float64)
        padded[:, :n_mels] = spikes
        return padded

    def silence(self, n_steps: int) -> NDArray:
        """Return a silent (all-zero) input block.

        Returns
        -------
        (n_steps, N_E)
        """
        return np.zeros((n_steps, self.N_E), dtype=np.float64)
