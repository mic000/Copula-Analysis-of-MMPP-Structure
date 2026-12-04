"""Estimate arrival-count CDFs from a simulated slotted MMPP trace."""

import numpy as np


def empirical_cdfs(
    counts: np.ndarray, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the marginal CDF and the lag-one joint CDF on a common grid.

    :param counts: One-dimensional array of simulated counts in slot order,
        with at least two slots.
    :param thresholds: One-dimensional array of count thresholds, shape (m,).
    :return: Arrays F and H with shapes (m,) and (m, m). H[i, j] is the
        fraction of adjacent pairs whose first count is at most thresholds[i]
        and second count is at most thresholds[j].
    :raises ValueError: If fewer than two slots are provided.
    """
    counts = np.asarray(counts)
    thresholds = np.asarray(thresholds)
    if len(counts) < 2:
        raise ValueError("At least two slots are required for the joint CDF.")

    # Convert booleans to numbers so matrix multiplication counts matches.
    below = (counts[:, None] <= thresholds).astype(float)
    marginal = below.mean(axis=0)
    joint = below[:-1].T @ below[1:] / (len(counts) - 1)
    return marginal, joint
