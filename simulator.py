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
        """Initialize the background chain and slot duration.

        Parameters
        ----------
        Q : array-like, shape (n_states, n_states)
            Finite, irreducible CTMC generator with nonnegative off-diagonal
            rates and rows that sum to zero.
        lambdas : array-like, shape (n_states,)
            Finite, nonnegative arrival rates in the row order of Q.
        delta : float
            Finite, positive duration of one slot, in the time units of Q
            and lambdas.

        Raises
        ------
        ValueError
            If the generator, arrival rates, or slot duration are invalid.
        """
        self.Q = np.array(Q, dtype=float, copy=True)
        self.lambdas = np.array(lambdas, dtype=float, copy=True)
        self.delta = float(delta)

        if self.Q.ndim != 2 or not self.Q.shape[0] or self.Q.shape[0] != self.Q.shape[1]:
            raise ValueError("Q must be a nonempty square matrix.")
        self.num_states = self.Q.shape[0]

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
            self.lambdas.shape != (self.num_states,)
            or not np.all(np.isfinite(self.lambdas))
            or np.any(self.lambdas < 0)
        ):
            raise ValueError("Provide one finite, nonnegative arrival rate per state.")
        if not np.isfinite(self.delta) or self.delta <= 0:
            raise ValueError("delta must be finite and positive.")

        self.pi = self._stationary_distribution()
        self.P_delta = self._matrix_exp(self.Q * self.delta)

    def _stationary_distribution(self) -> np.ndarray:
        """Solve the balance equations for this simulator's generator.

        Returns
        -------
        np.ndarray, shape (n_states,)
            Stationary probabilities in the row order of self.Q.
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
        """Compute a matrix exponential using scaling and squaring.

        Parameters
        ----------
        matrix : np.ndarray, shape (n_states, n_states)
            Generator scaled by the slot duration.

        Returns
        -------
        np.ndarray, shape (n_states, n_states)
            Matrix exponential in the original state order.
        """
        # Scale to a small norm before summing the Taylor series.
        norm = np.linalg.norm(matrix, ord=np.inf)
        if not np.isfinite(norm):
            raise ValueError("Q * delta must have a finite matrix norm.")
        _, exponent = np.frexp(norm)
        squarings = max(0, int(exponent) + 1)
        scaled = np.ldexp(matrix, -squarings)

        term = np.eye(matrix.shape[0])
        result = term.copy()
        order = 1
        tolerance = np.finfo(result.dtype).eps
        while True:
            term = (term @ scaled) / order
            result += term
            if np.linalg.norm(term, ord=np.inf) <= tolerance:
                break
            order += 1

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

        Parameters
        ----------
        n_slots : int
            Positive number of slots to simulate.
        seed : int or None
            Nonnegative random seed for a reproducible trace. None uses
            fresh entropy.

        Returns
        -------
        SimulationTrace
            Two aligned integer arrays containing the starting state and
            arrival count for each slot.

        Raises
        ------
        ValueError
            If n_slots is not a positive integer.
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
            if slot + 1 < n_slots:
                current_state = rng.choice(self.num_states, p=self.P_delta[current_state])

        return SimulationTrace(states, counts)
