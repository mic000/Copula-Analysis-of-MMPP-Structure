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

def theoretical_ihmmpp_cdfs(
    simulator: MMPP_Simulator, x_grid: np.ndarray, l: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the marginal M_l and copula matrix O_l for l-IHMMPP.

    :param simulator: Model shared by all independent constituent MMPPs.
    :param x_grid: Nonempty one-dimensional array of nonnegative integer thresholds.
    :param l: Positive integer number of independent constituents.
    :return: M_l and O_l on x_grid. O_l[r, s] is the joint CDF of
        adjacent aggregate counts, or C_l(M_l(x_grid[r]), M_l(x_grid[s])).
    :raises ValueError: If l or x_grid is invalid.
    """
    if isinstance(l, (bool, np.bool_)) or not isinstance(l, (int, np.integer)) or l < 1:
        raise ValueError("l must be a positive integer.")
    x_grid = np.asarray(x_grid)
    if (x_grid.ndim != 1 or x_grid.size == 0 or not np.isfinite(x_grid).all()
            or np.any(x_grid < 0) or np.any(x_grid != np.floor(x_grid))):
        raise ValueError("x_grid must contain nonnegative integer thresholds.")
    x_grid = x_grid.astype(int)
    if l == 1:
        return theoretical_cdfs(simulator, x_grid)

    K = int(x_grid.max()) + 1
    M1, O1 = theoretical_cdfs(simulator, np.arange(K))

    # Eq. (9): two differences turn the joint CDF into joint masses.
    R1 = np.diff(np.diff(np.pad(O1, ((1, 0), (1, 0))), axis=0), axis=1)
    R1 = R1.clip(min=0.0)
    marginal_pmf = np.diff(M1, prepend=0.0).clip(min=0.0)

    # Eq. (8): zero-padding makes the FFT product a linear convolution.
    shape = (2 * K - 1, 2 * K - 1)
    R1_fft = np.fft.rfft2(R1, s=shape, axes=(0, 1))
    M_l, O_l = M1, O1
    for _ in range(1, l):
        M_l = np.convolve(M_l, marginal_pmf)[:K]
        O_l_fft = np.fft.rfft2(O_l, s=shape, axes=(0, 1))
        O_l = np.fft.irfft2(O_l_fft * R1_fft, s=shape, axes=(0, 1))[:K, :K]
        O_l = O_l.clip(0.0, 1.0)

    return M_l[x_grid].clip(0.0, 1.0), O_l[np.ix_(x_grid, x_grid)]
