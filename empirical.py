"""Simulate aggregate arrival counts and estimate their empirical CDFs."""

from typing import Optional

import numpy as np

from simulator import MMPP_Simulator


def empirical_cdfs(arrials: np.ndarray, x_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate M1 and the lag-one joint CDF H on a count grid.

    :param arrials: One-dimensional array of number arrivals in slot order, with at least two slots.
    :param x_grid: One-dimensional count grid, shape (K,), for both x and y.

    :return: M1_hat of shape (K,) and H_hat of shape (K, K).
            H_hat[r, s] uses adjacent count pairs (A_i, A_{i+1}) and thresholds
            x_grid[r] and x_grid[s], respectively.
    """
    A = np.asarray(arrials)
    x_grid = np.asarray(x_grid)

    # Numeric indicators count matches when multiplied and summed.
    indicators = (A[:, None] <= x_grid).astype(float)
    M1_hat = indicators.mean(axis=0)
    H_hat = indicators[:-1].T @ indicators[1:] / (len(A) - 1)

    return M1_hat, H_hat


def simulate_ihmmpp_counts(
    simulator: MMPP_Simulator, n_slots: int, l: int, *, seed: Optional[int] = 123
) -> np.ndarray:
    """Simulate the aggregate counts A_i^l of l independent MMPPs.

    :param simulator: Model shared by all independent constituents.
    :param n_slots: Nonnegative integer number of slots per constituent.
    :param l: Positive integer number of independent constituents.
    :param seed: Seed for reproducible constituent streams, or None.
    :return: Integer array of shape (n_slots,) containing the slotwise sums.
    :raises ValueError: If l is not a positive integer.
    """
    if isinstance(l, (bool, np.bool_)) or not isinstance(l, (int, np.integer)) or l < 1:
        raise ValueError("l must be a positive integer.")
    if l == 1:
        return simulator.simulate_trace(n_slots, seed=seed)[1]

    A_l = np.zeros(n_slots, dtype=int)
    for child in np.random.SeedSequence(seed).spawn(l):
        _, A = simulator.simulate_trace(n_slots, seed=child)
        A_l += A
    return A_l
