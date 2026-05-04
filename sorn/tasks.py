"""
sorn.tasks — Input-sequence generators for SORN experiments.
=============================================================

Every task inherits from :class:`BaseTask` and must implement:

    • ``generate_sequence(length)`` → (symbols, input_vectors)
    • ``condition_label(symbol_info)`` → int
    • ``n_conditions``  (property)
    • ``optimal_performance``  (property)

This makes it trivial to swap in an "Occluder Task", "Grammar Task",
or any future benchmark without touching the experiment runner.
"""

from __future__ import annotations

import abc
from typing import Any, List, Tuple

import numpy as np
from numpy.typing import NDArray


class BaseTask(abc.ABC):
    """Abstract interface for SORN input-sequence tasks.

    A task knows how to:
    1. Generate a stream of (symbol-metadata, input-vector) pairs.
    2. Map symbol-metadata to an integer class label for the readout.
    3. Report its theoretical optimal normalised performance.
    """

    def __init__(self, N_E: int, N_U: int, seed: int = 0) -> None:
        self.N_E = N_E
        self.N_U = N_U
        self._rng = np.random.RandomState(seed)

    # ── Abstract interface ───────────────────────────────────

    @abc.abstractmethod
    def generate_sequence(
        self, length: int
    ) -> Tuple[List[Any], List[NDArray[np.float64]]]:
        """Return *(symbols, inputs)* lists of the requested length.

        ``symbols[t]`` is task-specific metadata (e.g. a tuple).
        ``inputs[t]``  is an (N_E,) input-drive vector.
        """
        ...

    @abc.abstractmethod
    def condition_label(self, symbol_info: Any) -> int:
        """Map a single symbol-metadata entry to an integer class label."""
        ...

    @property
    @abc.abstractmethod
    def n_conditions(self) -> int:
        """Total number of unique readout classes."""
        ...

    @property
    @abc.abstractmethod
    def optimal_performance(self) -> float:
        """Theoretical best *absolute* accuracy (before normalisation)."""
        ...


# ──────────────────────────────────────────────────────────────────────
#  Counting Task (Paper §"Results")
# ──────────────────────────────────────────────────────────────────────

class CountingTask(BaseTask):
    """The "Hello World" benchmark for SORNs.

    Input sequences U(t) are random alternations of two words::

        S1 :  a  b b … b  c     (b repeats *n* times)
        S2 :  e  d d … d  f     (d repeats *n* times)

    During the repetition phase the input is identical, so the network
    must remember the *start* letter across *n* steps of ambiguous input.

    Parameters
    ----------
    n : int
        Number of repetitions of 'b' / 'd'.  Higher ⇒ harder.
    N_E, N_U : int
        Population size and input group size.
    seed : int
        Random seed for sequence generation.
    """

    _SYMBOL_MAP = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5}

    def __init__(self, n: int, N_E: int, N_U: int, seed: int = 0) -> None:
        super().__init__(N_E, N_U, seed)
        self.n = n
        self._word_s1 = ["a"] + ["b"] * n + ["c"]
        self._word_s2 = ["e"] + ["d"] * n + ["f"]

    # ── Interface implementation ─────────────────────────────

    @property
    def n_conditions(self) -> int:
        """2 words × (n + 2) positions each."""
        return 2 * (self.n + 2)

    @property
    def optimal_performance(self) -> float:
        """Within each word only the first letter is unpredictable."""
        return (self.n + 1) / (self.n + 2)

    def generate_sequence(
        self, length: int
    ) -> Tuple[List[Tuple[str, int, str]], List[NDArray[np.float64]]]:
        """Generate a random alternation of S1 and S2.

        Returns
        -------
        symbols : list of (letter, position_in_word, word_name)
        inputs  : list of ndarray, shape (N_E,)
        """
        symbols: List[Tuple[str, int, str]] = []
        inputs: List[NDArray[np.float64]] = []

        while len(symbols) < length:
            if self._rng.rand() < 0.5:
                word, name = self._word_s1, "S1"
            else:
                word, name = self._word_s2, "S2"

            for pos, letter in enumerate(word):
                if len(symbols) >= length:
                    break
                symbols.append((letter, pos, name))
                inputs.append(self._encode(letter))

        return symbols, inputs

    def condition_label(self, symbol_info: Tuple[str, int, str]) -> int:
        """Map (letter, position, word) → unique int.

        Labelling scheme::

            S1 :  a→0,  b₁→1, …, bₙ→n,  c→n+1
            S2 :  e→n+2,  d₁→n+3, …, dₙ→2n+2,  f→2n+3
        """
        _letter, pos, word_name = symbol_info
        if word_name == "S1":
            return pos
        return (self.n + 2) + pos

    # ── Private helpers ──────────────────────────────────────

    def _encode(self, letter: str) -> NDArray[np.float64]:
        """Sparse binary encoding: N_U neurons activated for *letter*."""
        u = np.zeros(self.N_E, dtype=np.float64)
        idx = self._SYMBOL_MAP[letter]
        start = idx * self.N_U
        end = min(start + self.N_U, self.N_E)
        if start < self.N_E:
            u[start:end] = 1.0
        return u
