"""Compute arrival-count CDFs for the stationary slotted MMPP model."""

import numpy as np
from scipy.stats import poisson

from simulator import MMPP_Simulator


def theoretical_cdfs(
    sim: MMPP_Simulator, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the marginal CDF and the lag-one joint CDF on a common grid.

    :param sim: Simulator providing Pi, P_delta, lambdas, and delta.
    :param thresholds: One-dimensional array of count thresholds, shape (m,).
    :return: Arrays F and H with shapes (m,) and (m, m). H[i, j] is the
        probability that the current count is at most thresholds[i] and the
        next count is at most thresholds[j].
    """
    thresholds = np.asarray(thresholds)
    slot_means = sim.lambdas * sim.delta
    conditional = poisson.cdf(thresholds[:, None], mu=slot_means)

    marginal = conditional @ sim.Pi
    joint = (conditional * sim.Pi) @ sim.P_delta @ conditional.T
    return marginal, joint
