"""Generate arrival-count traces under a slotted approximation to an MMPP.

The environment follows a finite continuous-time Markov chain observed at
slot boundaries. The state at each boundary determines the Poisson mean for
the entire following slot. See MODEL.md for the model assumptions.
"""

from typing import NamedTuple

import numpy as np
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components


def stationary_distribution(Q: np.ndarray) -> np.ndarray:
    """Return the stationary probabilities in the state order of Q.

    Q must be the generator of a finite, irreducible continuous-time Markov
    chain. Solve pi @ Q = 0 with sum(pi) = 1 by replacing one redundant
    balance equation with the normalization equation. The input is unchanged.
    """
    scale = np.max(np.abs(Q)) or 1.0
    balance = Q.T / scale
    balance[-1] = 1.0

    rhs = np.zeros(len(Q))
    rhs[-1] = 1.0
    pi = np.linalg.solve(balance, rhs).clip(min=0.0)
    return pi / pi.sum()


class SimulationTrace(NamedTuple):
    """Store one slot-start state and arrival count per simulated slot.

    Both arrays are one-dimensional and aligned by slot index. The integer
    `states` array uses zero-based state indices, and `counts` is nonnegative.
    """

    states: np.ndarray
    counts: np.ndarray


class SlottedMMPPSimulator:
    """Sample traces starting from a stationary distribution.

    The simulator stores the stationary state probabilities in `pi`, the
    slot-boundary transition matrix in `P`, and the conditional Poisson means
    in `slot_means`.
    """

    def __init__(self, Q, lambdas, delta):
        """Initialize the model from a generator and state-specific rates.

        `Q` is a finite, square, irreducible CTMC generator. `lambdas` provides
        one finite, nonnegative arrival rate per state in the row order of
        `Q`. `delta` is the finite, positive slot duration, in the same time
        units used for both sets of rates. Invalid model values raise
        `ValueError`.
        """
        Q = np.array(Q, dtype=float, copy=True)
        if Q.ndim != 2 or not Q.shape[0] or Q.shape[0] != Q.shape[1]:
            raise ValueError("Q must be a nonempty square matrix.")

        off_diagonal = Q.copy()
        np.fill_diagonal(off_diagonal, 0)
        row_scale = np.max(np.abs(Q), axis=1)
        if (not np.all(np.isfinite(Q)) or np.any(off_diagonal < 0)
                or np.any(np.diag(Q) > 0)
                or np.any(np.abs(Q.sum(axis=1)) > 1e-12 * row_scale)):
            raise ValueError("Q must be a finite generator with nonnegative off-diagonals.")
        if connected_components(off_diagonal > 0, connection="strong",
                                return_labels=False) != 1:
            raise ValueError("Q must be irreducible.")

        lambdas = np.asarray(lambdas, dtype=float)
        if (lambdas.shape != (len(Q),) or not np.all(np.isfinite(lambdas))
                or np.any(lambdas < 0)):
            raise ValueError("Provide one finite, nonnegative arrival rate per state.")
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError("delta must be finite and positive.")

        self.pi = stationary_distribution(Q)
        self.P = expm(Q * delta)
        self.slot_means = lambdas * delta

    def simulate_trace(self, n_slots, *, seed=None) -> SimulationTrace:
        """Return a trace with `n_slots` slot-start states and arrival counts.

        `n_slots` must be a positive integer. The initial state is sampled
        from `pi`. Given a slot's starting state, its count and the next state
        are sampled independently. Pass an integer `seed` to reproduce a
        trace with the same model and random number generator.
        """
        if (isinstance(n_slots, (bool, np.bool_))
                or not isinstance(n_slots, (int, np.integer)) or n_slots < 1):
            raise ValueError("n_slots must be a positive integer.")

        rng = np.random.default_rng(seed)
        states = np.empty(n_slots, dtype=int)
        counts = np.empty(n_slots, dtype=int)
        state = rng.choice(len(self.pi), p=self.pi)
        for i in range(n_slots):
            states[i] = state
            counts[i] = rng.poisson(self.slot_means[state])
            if i + 1 < n_slots:
                state = rng.choice(len(self.pi), p=self.P[state])
        return SimulationTrace(states, counts)
