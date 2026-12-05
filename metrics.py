"""Dependence measures, copula fitting and forecast scores from the paper."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import kendalltau, rankdata, spearmanr


def copula_table(M, O):
    """Add probability boundaries to the count-grid copula table.

    :param M: Marginal CDF in ascending count order.
    :param O: Joint CDF on that same grid.
    :return: Unique probability coordinates and their square CDF table.
    """
    u = np.r_[0.0, np.clip(M, 0, 1), 1.0]
    C = np.pad(O, 1)
    C[-1, :] = C[:, -1] = u
    keep = np.r_[0, np.flatnonzero((u[1:-1] > u[:-2]) & (u[1:-1] < 1)) + 1, len(u)-1]
    return u[keep], C[np.ix_(keep, keep)]


def copula_surface(M, O, u):
    """Evaluate the discrete copula's bilinear extension on a probability grid.

    :param M: Marginal CDF on the count grid.
    :param O: Joint CDF on the count grid.
    :param u: One-dimensional probability grid for both axes.
    :return: Square interpolated copula table.
    """
    knots, C = copula_table(M, O)
    rows = np.array([np.interp(u, knots, row) for row in C])
    return np.array([np.interp(u, knots, col) for col in rows.T]).T


def theoretical_dependence(M, O):
    """
    Compute model-based dependence between two arrival-count slots.

    The joint count CDF is mapped onto the marginal probability grid and
    extended by bilinear interpolation between grid points. Kendall's tau
    integrates the copula against probability mass; Spearman's rho integrates
    against the area of each probability-grid cell (paper Eqs. 1–2).

    :param M: One-dimensional marginal CDF of shape (K,), with M[x] equal
        to Pr(A_i <= x) for consecutive counts x = 0, ..., K-1. The same
        marginal is used for both slots.
    :param O: Lag-specific joint count CDF of shape (K, K). Entry O[x, y]
        is Pr(A_i <= x, A_{i+lag} <= y) on the same grid as M.
    :return: Dictionary with five float entries:

        - kendall_tau: Concordance measure, 4 times the integral of C dC minus 1.
        - spearman_rho: Rank association, 12 times the integral of C du dv minus 3.
        - upper_tail_099: (1 - 2u + C(u, u)) / (1 - u) at u = 0.99.
        - lower_tail_001: C(u, u) / u at u = 0.01.
        - pearson_rho: Linear correlation of the original counts, using
          the joint PMF obtained by differencing O along both axes. The
          PMF is normalized over the retained count grid. Returns NaN
          when either marginal has zero variance.

    The tail entries are finite-threshold probabilities. Pearson is a
    truncated-grid measure under the slotted model.
    """
    u, C = copula_table(M, O)
    corners = (C[:-1, :-1] + C[1:, :-1] + C[:-1, 1:] + C[1:, 1:]) / 4
    mass = np.diff(np.diff(C, axis=0), axis=1)
    width = np.diff(u)
    levels = np.array([0.01, 0.99])
    lower, upper = np.diag(copula_surface(M, O, levels))
    count_mass = np.diff(np.diff(np.pad(O, ((1, 0), (1, 0))), axis=0), axis=1)
    count_mass = count_mass.clip(min=0)
    count_mass /= count_mass.sum()
    x = np.arange(len(M))
    p, q = count_mass.sum(axis=1), count_mass.sum(axis=0)
    a, b = x - x @ p, x - x @ q
    scale = np.sqrt(((a*a) @ p) * ((b*b) @ q))
    return {
        "kendall_tau": float(4 * np.sum(corners * mass) - 1),
        "spearman_rho": float(12 * (width @ corners @ width) - 3),
        "upper_tail_099": float((upper - 0.98) / 0.01),
        "lower_tail_001": float(lower / 0.01),
        "pearson_rho": float(a @ count_mass @ b / scale) if scale else float("nan"),
    }


def pseudo_observations(x, y):
    """Convert paired samples to interior ranks with average ranks for ties.

    :param x: First observations in slot pairs.
    :param y: Second observations in slot pairs.
    :return: Tuple of probability-scale arrays.
    """
    return rankdata(x) / (len(x) + 1), rankdata(y) / (len(y) + 1)


def empirical_dependence(x, y):
    """Estimate rank, tail and linear dependence from paired counts.

    :param x: First observations in slot pairs.
    :param y: Second observations in slot pairs.
    :return: Kendall tau-b, Spearman rho, rank-based tails and Pearson rho.
    """
    u, v = pseudo_observations(x, y)
    upper = u > 0.99
    lower = u <= 0.01
    return {
        "kendall_tau": float(kendalltau(x, y).statistic),
        "spearman_rho": float(spearmanr(x, y).statistic),
        "upper_tail_099": float(np.mean(v[upper] > 0.99)) if upper.any() else float("nan"),
        "lower_tail_001": float(np.mean(v[lower] <= 0.01)) if lower.any() else float("nan"),
        "pearson_rho": float(np.corrcoef(x, y)[0, 1]),
    }


def frank_copula(u, v, theta, *, log_density=False):
    """Evaluate the Frank CDF or log-density, including independence.

    :param u: First probability coordinate or array.
    :param v: Second probability coordinate or array.
    :param theta: Frank parameter. Zero represents independence.
    :param log_density: Return log-density when True, CDF otherwise.
    :return: Broadcast probability or log-density array.
    """
    if abs(theta) < 1e-7:
        return np.zeros_like(u * v, dtype=float) if log_density else u * v
    if theta < 0:
        reflected = frank_copula(u, 1-v, -theta, log_density=log_density)
        return reflected if log_density else u - reflected
    denominator = -np.expm1(-theta)
    numerator = (
        np.exp(-theta*u) * -np.expm1(-theta*v)
        + np.exp(-theta*v) * -np.expm1(-theta*(1-v))
    )
    if log_density:
        return np.log(theta * denominator) - theta*(u+v) - 2*np.log(numerator)
    return (np.log(denominator) - np.log(numerator)) / theta


def fit_frank(x, y):
    """Fit Frank by maximum pseudo-likelihood on average rank pairs.

    :param x: First observations in training slot pairs.
    :param y: Second observations in training slot pairs.
    :return: Estimated theta in the numerical search interval [-50, 50].
    """
    u, v = pseudo_observations(x, y)

    def objective(theta):
        """Return negative rank log-likelihood for the proposed theta."""
        return -float(frank_copula(u, v, theta, log_density=True).sum())

    fit = minimize_scalar(objective, bounds=(-50, 50), method="bounded")
    if not fit.success:
        raise RuntimeError(f"Frank fit failed: {fit.message}")
    return float(fit.x)


def forecasts(A, M, O, lag, train_fraction, *, associated=False):
    """Fit four predictors and score the chronologically held-out targets.

    :param A: One-dimensional nonnegative arrival counts in time order.
    :param M: Model marginal CDF on consecutive counts starting at zero.
    :param O: Model lag-specific joint CDF on the same count grid.
    :param lag: Prediction horizon in slots.
    :param train_fraction: Initial fraction of the trace used for fitting.
    :param associated: Apply the trained models to log2-transformed counts.
    :return: Test indices, fitted Frank theta and predictions by method.
    """
    split = int(len(A) * train_fraction)
    train = A[:split].astype(float)
    theta = fit_frank(train[:-lag], train[lag:])
    indices = np.arange(max(split, lag), len(A))
    observed = A[indices-lag]
    rows, inverse = np.unique(np.minimum(observed, len(M)-1), return_inverse=True)
    mass = np.diff(np.diff(np.pad(O, ((1, 0), (1, 0))), axis=0), axis=1)
    theoretical = mass[rows].argmax(axis=1)[inverse]
    # Eqs. (17)–(18) use the copula density times the marginal count mass.
    p = np.diff(M, prepend=0)
    log_p = np.log(np.maximum(p, np.finfo(float).tiny))
    scores = frank_copula(M[rows, None], M[None, :], theta, log_density=True)
    frank = (scores + log_p).argmax(axis=1)[inverse]

    design = np.column_stack([np.ones(split-1), train[:-1]])
    intercept, phi = np.linalg.lstsq(design, train[1:], rcond=None)[0]
    inputs = observed.astype(float)
    if associated:
        inputs = associated_trace(inputs)
        theoretical = associated_trace(theoretical)
        frank = associated_trace(frank)
    ar = inputs.copy()
    for _ in range(lag):
        ar = intercept + phi * ar
    centered = train - train.mean()
    energy = centered @ centered
    gamma = float(centered[:-1] @ centered[1:] / energy) if energy else 0.0
    return indices, theta, {
        "theoretical": theoretical,
        "frank": frank,
        "ar1": ar,
        "lpc1": inputs * gamma**lag,
    }


def rmse(actual, prediction):
    """Return Eq. (21) root mean square error for paired values."""
    return float(np.sqrt(np.mean((np.asarray(actual) - prediction)**2)))


def improvement_ratio(armse, benchmark):
    """Return Eq. (22) percent improvement relative to LPC(1) aRMSE."""
    return 100 * (benchmark - armse) / benchmark if benchmark else float("nan")


def copula_l2(C, fitted):
    """Return the root mean squared copula gap on a common uniform lattice."""
    return rmse(C, fitted)


def arrival_covariance(A, lags):
    """Estimate positive-lag count covariance using the shared sample mean."""
    centered = np.asarray(A, dtype=float) - np.mean(A)
    return np.array([np.mean(centered[:-k] * centered[k:]) for k in lags])


def model_covariance(sim, lags):
    """Calculate slotted-MMPP covariance at positive lags."""
    mu = sim.lambdas * sim.delta
    centered = mu - sim.Pi @ mu
    return np.array([(sim.Pi*centered) @ np.linalg.matrix_power(sim.P_delta, k)
                     @ centered for k in lags])



def associated_trace(A):
    """Return Section 7.2.2's log2 transform on nonnegative counts.

    Zero is kept as zero so held-out zero-count predictions remain finite.
    """
    return np.log2(np.maximum(A, 1))
