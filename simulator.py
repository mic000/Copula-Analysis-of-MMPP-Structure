"""
Simulate a finite-state Markov-modulated Poisson process in time slots.

Each slot records its starting state and a Poisson arrival count based on
that state. The environment is observed at slot boundaries.
"""

from typing import Optional

import numpy as np
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components


class MMPP_Simulator:
    """
    Compute stationary probabilities and sample slot-by-slot arrivals.

    The row order of the generator defines the state indices used by the
    stationary probabilities and arrival rates.
    """

    def __init__(self, Q: np.ndarray, lambdas: np.ndarray, delta: float = 1.0):
        """
        Initialize a slotted MMPP.

        :param Q: CTMC generator, shape (n_states, n_states).
        :param lambdas: Arrival rates, shape (n_states,), in Q's row order.
        :param delta: Positive slot duration, in the time units of the rates.
        """
        self.Q = np.array(Q, dtype = float, copy = True)
        self.lambdas = np.array(lambdas, dtype = float, copy = True)
        self.delta = float(delta)

        self.num_states = len(self.Q)
        self.Pi = self._stationary_distribution()
        self.P_delta = expm(self.Q * self.delta).clip(min = 0.0)
        self.P_delta /= self.P_delta.sum(axis = 1, keepdims = True)


    def _stationary_distribution(self) -> np.ndarray:
        """
        Solve pi @ Q = 0 with sum(pi) = 1.

        :return: Probability vector of shape (n_states,) in Q's row order.
        """
        scale = np.max(np.abs(self.Q)) or 1.0
        balance = self.Q.T / scale
        balance[-1] = 1.0

        rhs = np.zeros(self.num_states)
        rhs[-1] = 1.0
        pi = np.linalg.solve(balance, rhs).clip(min=0.0)
        return pi / pi.sum()


    def simulate_trace(self, n_slots: int, *, seed: Optional[int] = 123) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample one trace starting in stationarity.

        :param n_slots: Nonnegative integer number of slots.
        :param seed: Nonnegative integer seed, default 123. Pass None for fresh randomness.

        :return: A pair (states, counts) of integer arrays, each with shape
            (n_slots,). States are zero-based indices in Q's row order.
        """
        rng = np.random.default_rng(seed)
        states = np.empty(n_slots, dtype = int)
        counts = np.empty(n_slots, dtype = int)
        curr_state = rng.choice(self.num_states, p = self.Pi)

        for i in range(n_slots):
            states[i] = curr_state
            rate = self.lambdas[curr_state] * self.delta
            counts[i] = rng.poisson(rate)

            if i + 1 < n_slots:
                curr_state = rng.choice(self.num_states, p = self.P_delta[curr_state])

        return states, counts



# if __name__ == "__main__":
#     Q = [[-0.1, 0.1], [1.0, -1.0]]
#     lambdas = [2, 200]
#
#     sim = MMPP_Simulator(Q, lambdas)
#     states, counts = sim.simulate_trace(50)