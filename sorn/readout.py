"""
sorn.readout — Supervised linear readout for SORN pseudo-states.
=================================================================

Paper: "We use the Moore–Penrose pseudoinverse method that minimises
the squared difference between the output of the readout neurons
and the target output value."

Implemented as Ridge Regression (pseudoinverse + Tikhonov
regularisation) for numerical stability.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray


class LinearReadout:
    """Multi-class linear classifier via Ridge Regression.

    Parameters
    ----------
    n_classes : int
        Number of output classes (= task's ``n_conditions``).
    alpha : float
        Ridge (L2) regularisation coefficient.
    """

    def __init__(self, n_classes: int, alpha: float = 1e-4) -> None:
        self.n_classes = n_classes
        self.alpha = alpha
        self._W: Optional[NDArray[np.float64]] = None

    @property
    def is_trained(self) -> bool:
        return self._W is not None

    # ───────────────────────────────────────────────────

    def fit(self, X: NDArray[np.float64], y: NDArray) -> "LinearReadout":
        """Train the readout weights.

        Parameters
        ----------
        X : ndarray, shape (T, N_E)
            Pseudo-state matrix (one row per time-step).
        y : ndarray, shape (T,)
            Integer class labels.

        Returns
        -------
        self
            For method-chaining convenience.
        """
        T, N = X.shape

        # One-hot target matrix
        Y = np.zeros((T, self.n_classes), dtype=np.float64)
        for t in range(T):
            Y[t, int(y[t])] = 1.0

        # Ridge: W = (X^T X + αI)^{-1} X^T Y
        XtX = X.T @ X + self.alpha * np.eye(N, dtype=np.float64)
        XtY = X.T @ Y
        self._W = np.linalg.solve(XtX, XtY)
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Return predicted class labels for each row of *X*."""
        if self._W is None:
            raise RuntimeError("Readout has not been trained yet; call .fit() first.")
        logits = X @ self._W
        return logits.argmax(axis=1).astype(np.int64)

    def accuracy(self, X: NDArray[np.float64], y: NDArray) -> float:
        """Classification accuracy (fraction correct)."""
        preds = self.predict(X)
        return float((preds == y.astype(np.int64)).mean())
