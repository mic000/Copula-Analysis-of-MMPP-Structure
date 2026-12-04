"""Compute M1 and H for the slotted MMPP in Dong et al., Section 4.1."""

import numpy as np
from scipy.stats import poisson

from simulator import MMPP_Simulator


def theoretical_cdfs(simulator: MMPP_Simulator, x_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the marginal M1 and lag-one joint CDF H on a count grid.

    :param sim: Simulator providing Pi, P_delta, arrival rates, and delta.
    :param x_grid: One-dimensional count grid, shape (K,), for both x and y.

    :return: The marginal distribution of single layer-IHMMPP M1 of shape (K,)
            and H of shape (K, K). At grid points, H(x, y) equals C1(M1(x), M1(y)).
    """
    x_grid = np.asarray(x_grid)
    G = poisson.cdf(x_grid[:, None], mu = simulator.lambdas * simulator.delta)

    M1 = G @ simulator.Pi
    H = (G * simulator.Pi) @ simulator.P_delta @ G.T

    return M1, H



# if __name__ == "__main__":
#     Q = [[-0.1, 0.1], [1.0, -1.0]]
#     lambdas = [2, 200]
#     x_grid = [0, 1, 2, 5]
#
#     sim = MMPP_Simulator(Q, lambdas)
#     M, H = theoretical_cdfs(sim, x_grid)
#     print(theoretical_cdfs(sim, x_grid))
#     print(H[1][3])