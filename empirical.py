"""Estimate M1 and H from the simulated arrival counts A_i."""

import numpy as np


def empirical_cdfs(A: np.ndarray, x_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate M1 and the lag-one joint CDF H on a count grid.

    :param A: One-dimensional array of A_i in slot order, with at least two slots.
    :param x_grid: One-dimensional count grid, shape (K,), for both x and y.
    :return: M1_hat of shape (K,) and H_hat of shape (K, K).
        H_hat[r, s] uses adjacent count pairs (A_i, A_{i+1}) and thresholds
        x_grid[r] and x_grid[s], respectively.
    :raises ValueError: If fewer than two slots are provided.
    """
    A = np.asarray(A)
    x_grid = np.asarray(x_grid)
    if len(A) < 2:
        raise ValueError("At least two slots are required for the joint CDF.")

    # Numeric indicators count matches when multiplied and summed.
    indicators = (A[:, None] <= x_grid).astype(float)
    M1_hat = indicators.mean(axis=0)
    H_hat = indicators[:-1].T @ indicators[1:] / (len(A) - 1)
    return M1_hat, H_hat
