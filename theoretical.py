"""Compute M1 and H for the slotted MMPP in Dong et al., Section 4.1."""

import numpy as np
from scipy.stats import poisson

from simulator import MMPP_Simulator


def theoretical_cdfs(sim: MMPP_Simulator, x_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the marginal M1 and lag-one joint CDF H on a count grid.

    :param sim: Simulator providing Pi, P_delta, arrival rates, and delta.
    :param x_grid: One-dimensional count grid, shape (K,), for both x and y.
    :return: M1 of shape (K,) and H of shape (K, K). At grid points,
        H(x, y) equals C1(M1(x), M1(y)).
    """
    x_grid = np.asarray(x_grid)
    G = poisson.cdf(x_grid[:, None], mu=sim.lambdas * sim.delta)

    M1 = G @ sim.Pi
    H = (G * sim.Pi) @ sim.P_delta @ G.T
    return M1, H
