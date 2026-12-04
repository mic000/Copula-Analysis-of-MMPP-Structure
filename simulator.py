"""Simulate a finite-state Markov-modulated Poisson process in time slots.

Each slot records its starting state and a Poisson arrival count based on
that state. The environment is observed at slot boundaries.
"""

from typing import NamedTuple, Optional

import numpy as np
from scipy.sparse.csgraph import connected_components


class SimulationTrace(NamedTuple):
    """Hold two integer arrays aligned by slot index.

    Parameters
    ----------
    states : np.ndarray, shape (n_slots,)
        Zero-based state indices in the row order of the generator.
    counts : np.ndarray, shape (n_slots,)
        Nonnegative arrival counts for the corresponding slots.
    """

    states: np.ndarray
    counts: np.ndarray


class SlottedMMPPSimulator:
    """Compute stationary probabilities and sample slot-by-slot arrivals.

    The row order of the generator defines the state indices used by the
    stationary probabilities, arrival rates, and transition matrix.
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
        self.P_delta = self._matrix_exp(self.Q * self.delta)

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

    @staticmethod
    def _matrix_exp(matrix: np.ndarray) -> np.ndarray:
        """Compute the transition probabilities using a scaled Taylor series.

        :param matrix: Q times delta, shape (n_states, n_states).
        :return: Transition matrix of the same shape.
        """
        norm = np.linalg.norm(matrix, ord=np.inf)
        if not np.isfinite(norm):
            raise ValueError("Q * delta must have a finite matrix norm.")
        _, exponent = np.frexp(norm)
        squarings = max(0, int(exponent) + 1)
        scaled = np.ldexp(matrix, -squarings)

        term = np.eye(matrix.shape[0])
        result = term.copy()
        # With the scaled norm at most 0.5, 16 terms suffice for float64.
        for order in range(1, 17):
            term = (term @ scaled) / order
            result += term

        # Restore stochastic rows before repeated squaring to limit roundoff.
        result = result.clip(min=0.0)
        result /= result.sum(axis=1, keepdims=True)
        # exp(A) = exp(A / 2**s) raised to the power 2**s.
        for _ in range(squarings):
            result = result @ result
            result /= result.sum(axis=1, keepdims=True)
        return result

    def simulate_trace(self, n_slots: int, *, seed: Optional[int] = None) -> SimulationTrace:
        """Sample one trace starting in stationarity.

        :param n_slots: Positive integer number of slots.
        :param seed: Nonnegative integer for reproducibility, or None.
        :return: State indices and arrival counts, each of shape (n_slots,).
        :raises ValueError: If n_slots is not a positive integer.
        """
        if (
            isinstance(n_slots, (bool, np.bool_))
            or not isinstance(n_slots, (int, np.integer))
            or n_slots < 1
        ):
            raise ValueError("n_slots must be a positive integer.")

        rng = np.random.default_rng(seed)
        states = np.empty(n_slots, dtype=int)
        counts = np.empty(n_slots, dtype=int)
        current_state = rng.choice(self.num_states, p=self.pi)

        for slot in range(n_slots):
            states[slot] = current_state
            rate = self.lambdas[current_state] * self.delta
            counts[slot] = rng.poisson(rate)
            current_state = rng.choice(self.num_states, p=self.P_delta[current_state])

        return SimulationTrace(states, counts)
