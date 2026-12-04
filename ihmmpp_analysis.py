"""Compare theoretical and empirical count distributions for l-IHMMPP."""

from typing import Optional

import numpy as np
from scipy.stats import poisson

from simulator import MMPP_Simulator


class IHMMPPAnalysis:
    """
    Analyze adjacent slot counts for independent homogeneous MMPPs.

    The same model and count grid are used for theoretical and empirical
    calculations. The number of constituent processes is set by l.
    """

    def __init__(self, simulator: MMPP_Simulator, x_grid: np.ndarray, l: int = 1):
        """
        Set up the analysis.

        :param simulator: Single MMPP model shared by all constituents.
        :param x_grid: Nonempty one-dimensional grid of nonnegative counts.
        :param l: Positive integer number of independent MMPPs.
        """
        x_grid = np.asarray(x_grid)
        self.simulator = simulator
        self.x_grid = x_grid.astype(int)
        self.l = l


    def _single_layer_cdfs(self, x_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute the single-process distributions in Section 4.1.

        :param x_grid: One-dimensional grid of count thresholds.
        :return: Marginal CDF M1 and lag-one joint CDF O1.
        """
        sim = self.simulator
        G = poisson.cdf(x_grid[:, None], mu=sim.lambdas * sim.delta)
        M1 = G @ sim.Pi
        O1 = (G * sim.Pi) @ sim.P_delta @ G.T

        return M1, O1


    @staticmethod
    def _gradient_matrix(O1: np.ndarray) -> np.ndarray:
        """
        :param O1: Single-MMPP joint CDF on consecutive counts starting at zero.

        :return: Joint probabilities of the exact adjacent counts.
        """
        padded = np.pad(O1, ((1, 0), (1, 0)))
        R1 = np.diff(np.diff(padded, axis=0), axis=1)

        return R1.clip(min=0.0)


    def copula_gradient_matrix(self) -> np.ndarray:
        """
        Return the single-MMPP copula gradient matrix R1.

        :return: Square matrix indexed by exact counts x and y, from zero
            through max(x_grid), including counts between grid points.
            R1[x, y] is Pr(A_i = x, A_{i+1} = y) for one constituent MMPP,
            regardless of the configured number of independent constituents.
        """
        _, O1 = self._single_layer_cdfs(np.arange(int(self.x_grid.max()) + 1))

        return self._gradient_matrix(O1)


    def theoretical_cdfs(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute M_l and O_l on the configured grid.

        :return: Marginal CDF of shape (K,) and lag-one joint CDF of shape
            (K, K), where K is the configured grid length. O_l contains
            C_l(M_l(x), M_l(y)) on the grid.
        """
        if self.l == 1:
            return self._single_layer_cdfs(self.x_grid)

        K = int(self.x_grid.max()) + 1
        M1, O1 = self._single_layer_cdfs(np.arange(K))
        R1 = self._gradient_matrix(O1)
        marginal_pmf = np.diff(M1, prepend = 0.0).clip(min = 0.0)

        shape = (2 * K - 1, 2 * K - 1)
        R1_fft = np.fft.rfft2(R1, s = shape, axes = (0, 1))
        M_l, O_l = M1, O1

        for _ in range(1, self.l):
            M_l = np.convolve(M_l, marginal_pmf)[:K]
            O_l_fft = np.fft.rfft2(O_l, s = shape, axes = (0, 1))
            O_l = np.fft.irfft2(O_l_fft * R1_fft, s = shape, axes = (0, 1))[:K, :K]
            O_l = O_l.clip(0.0, 1.0)

        return M_l[self.x_grid].clip(0.0, 1.0), O_l[np.ix_(self.x_grid, self.x_grid)]


    def simulate_counts(self, n_slots: int, *, seed: Optional[int] = 123) -> np.ndarray:
        """
        Simulate the arrival counts.

        :param n_slots: Nonnegative integer number of time slots.
        :param seed: Base seed for reproducible streams, or None.

        :return: Integer array of length n_slots, summed by time slot.
        """
        if self.l == 1:
            return self.simulator.simulate_trace(n_slots, seed = seed)[1]

        # simulate l independent traces and count arrivals
        A_l = np.zeros(n_slots, dtype=int)

        for des in np.random.SeedSequence(seed).spawn(self.l):
            _, A = self.simulator.simulate_trace(n_slots, seed = des)
            A_l += A

        return A_l


    def empirical_cdfs(self, A_l: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Estimate the marginal distribution M_hat and the copula matrix O_hat for l-IHMMPP

        :param A_l: One-dimensional array of at least two arrival counts
            in slot order, for the configured number of constituents.

        :return: Marginal and lag-one joint CDF estimates on the same grid
            as theoretical_cdfs.
        """
        A_l = np.asarray(A_l)
        indicators = (A_l[:, None] <= self.x_grid).astype(float)
        M_hat = indicators.mean(axis=0)
        O_hat = indicators[:-1].T @ indicators[1:] / (A_l.size - 1)

        return M_hat, O_hat
