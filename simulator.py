"""Simulate a finite-state Markov-modulated Poisson process in time slots.

Each slot records its starting state and a Poisson arrival count based on
that state. The environment is observed at slot boundaries.
"""

from typing import Optional

import numpy as np
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components


class SlottedMMPPSimulator:
    """Compute stationary probabilities and sample slot-by-slot arrivals.

    The row order of the generator defines the state indices used by the
    stationary probabilities and arrival rates.
    """

    def __init__(self, Q: np.ndarray, lambdas: np.ndarray, delta: float):
        """Initialize a slotted MMPP.

        :param Q: CTMC generator, shape (n_states, n_states).
        :param lambdas: Arrival rates, shape (n_states,), in Q's row order.
        :param delta: Positive slot duration, in the time units of the rates.
        :raises ValueError: If the model inputs are invalid.
        """
        self.Q = np.array(Q, dtype=float, copy=True)
        self.lambdas = np.array(lambdas, dtype=float, copy=True)
        self.delta = float(delta)

        self._validate_inputs()

        self.num_states = len(self.Q)
        self.pi = self._stationary_distribution()
        self.P_delta = expm(self.Q * self.delta).clip(min=0.0)
        self.P_delta /= self.P_delta.sum(axis=1, keepdims=True)

    def _validate_inputs(self) -> None:
        """Check the generator, arrival rates, and slot duration.

        :raises ValueError: If the inputs do not define a valid slotted MMPP.
        """
        if self.Q.ndim != 2 or not self.Q.shape[0] or self.Q.shape[0] != self.Q.shape[1]:
            raise ValueError("Q must be a nonempty square matrix.")

        off_diagonal = self.Q.copy()
        np.fill_diagonal(off_diagonal, 0)
        row_scale = np.max(np.abs(self.Q), axis=1)
        if (
            not np.all(np.isfinite(self.Q))
            or np.any(off_diagonal < 0)
            or np.any(np.diag(self.Q) > 0)
            or np.any(np.abs(self.Q.sum(axis=1)) > 1e-12 * row_scale)
        ):
            raise ValueError("Q must have finite rates, nonnegative off-diagonals, and zero row sums.")
        if connected_components(off_diagonal > 0, connection="strong", return_labels=False) != 1:
            raise ValueError("Q must be irreducible.")
        if (
            self.lambdas.shape != (len(self.Q),)
            or not np.all(np.isfinite(self.lambdas))
            or np.any(self.lambdas < 0)
        ):
            raise ValueError("Provide one finite, nonnegative arrival rate per state.")
        if not np.isfinite(self.delta) or self.delta <= 0:
            raise ValueError("delta must be finite and positive.")

    def _stationary_distribution(self) -> np.ndarray:
        """Solve pi @ Q = 0 with sum(pi) = 1.

        :return: Probability vector of shape (n_states,) in Q's row order.
        """
        scale = np.max(np.abs(self.Q)) or 1.0
        balance = self.Q.T / scale
        balance[-1] = 1.0

        rhs = np.zeros(self.num_states)
        rhs[-1] = 1.0
        pi = np.linalg.solve(balance, rhs).clip(min=0.0)
        return pi / pi.sum()

    def simulate_trace(
        self, n_slots: int, *, seed: Optional[int] = 123
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample one trace starting in stationarity.

        :param n_slots: Nonnegative integer number of slots.
        :param seed: Nonnegative integer seed, default 123. Pass None for
            fresh randomness.
        :return: A pair (states, counts) of integer arrays, each with shape
            (n_slots,). States are zero-based indices in Q's row order.
        """
        rng = np.random.default_rng(seed)
        states = np.empty(n_slots, dtype=int)
        counts = np.empty(n_slots, dtype=int)
        current_state = rng.choice(self.num_states, p=self.pi)

        for slot in range(n_slots):
            states[slot] = current_state
            rate = self.lambdas[current_state] * self.delta
            counts[slot] = rng.poisson(rate)
            if slot + 1 < n_slots:
                current_state = rng.choice(
                    self.num_states, p=self.P_delta[current_state]
                )

        return states, counts
