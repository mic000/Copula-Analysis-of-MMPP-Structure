"""
Dependence measures, copula fitting and forecast scores from the paper.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import kendalltau, rankdata, spearmanr


def copula_table(M, O):
    uni = np.r_[0.0, np.clip(M, 0, 1), 1.0]
    CDF = np.pad(O, 1)
    CDF[-1, :] = CDF[:, -1] = uni
    keep = np.r_[0, np.flatnonzero((uni[1:-1] > uni[:-2]) & (uni[1:-1] < 1)) + 1, len(uni)-1]

    return uni[keep], CDF[np.ix_(keep, keep)]


def copula_surface(M, O, u):
    knots, CDF = copula_table(M, O)
    rows = np.array([np.interp(u, knots, row) for row in CDF])

    return np.array([np.interp(u, knots, col) for col in rows.T]).T


def theoretical_dependence(M, O):
    u, CDF = copula_table(M, O)
    corners = (CDF[:-1, :-1] + CDF[1:, :-1] + CDF[:-1, 1:] + CDF[1:, 1:]) / 4
    mass = np.diff(np.diff(CDF, axis = 0), axis = 1)
    width = np.diff(u)
    levels = np.array([0.01, 0.99])
    lower, upper = np.diag(copula_surface(M, O, levels))
    count_mass = np.diff(np.diff(np.pad(O, ((1, 0), (1, 0))), axis = 0), axis = 1)
    count_mass = count_mass.clip(min = 0)
    count_mass /= count_mass.sum()
    x = np.arange(len(M))
    p, q = count_mass.sum(axis = 1), count_mass.sum(axis = 0)
    a, b = x - x @ p, x - x @ q
    scale = np.sqrt(((a*a) @ p) * ((b*b) @ q))

    return {
        "kendall tau": float(4 * np.sum(corners * mass) - 1),
        "spearman rho": float(12 * (width @ corners @ width) - 3),
        "upper tail 0.99": float((upper - 0.98) / 0.01),
        "lower tail 0.01": float(lower / 0.01),
        "pearson rho": float(a @ count_mass @ b / scale) if scale else float("nan"),
    }


def pseudo_observations(x, y):
    return rankdata(x) / (len(x) + 1), rankdata(y) / (len(y) + 1)


def empirical_dependence(x, y):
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
    if abs(theta) < 1e-7:
        return np.zeros_like(u * v, dtype = float) if log_density else u * v

    if theta < 0:
        reflected = frank_copula(u, 1 - v, -theta, log_density = log_density)

        return reflected if log_density else u - reflected

    denominator = -np.expm1(-theta)
    numerator = (np.exp(-theta * u) * -np.expm1(-theta * v) + np.exp(-theta * v) * -np.expm1(-theta * (1 - v)))

    if log_density:
        return np.log(theta * denominator) - theta*(u + v) - 2 * np.log(numerator)

    return (np.log(denominator) - np.log(numerator)) / theta


def fit_frank(x, y):
    u, v = pseudo_observations(x, y)

    def objective(theta):
        return -float(frank_copula(u, v, theta, log_density = True).sum())

    fit = minimize_scalar(objective, bounds = (-50, 50), method="bounded")

    if not fit.success:
        raise RuntimeError(f"Frank fit failed: {fit.message}")

    return float(fit.x)


def forecasts(A, M, O, lag, train_fraction, *, associated = False):
    split = int(len(A) * train_fraction)
    train = A[:split].astype(float)
    theta = fit_frank(train[:-lag], train[lag:])
    indices = np.arange(max(split, lag), len(A))
    observed = A[indices-lag]
    rows, inverse = np.unique(np.minimum(observed, len(M)-1), return_inverse = True)
    mass = np.diff(np.diff(np.pad(O, ((1, 0), (1, 0))), axis = 0), axis = 1)
    theoretical = mass[rows].argmax(axis = 1)[inverse]
    p = np.diff(M, prepend = 0)
    log_p = np.log(np.maximum(p, np.finfo(float).tiny))
    scores = frank_copula(M[rows, None], M[None, :], theta, log_density = True)
    frank = (scores + log_p).argmax(axis = 1)[inverse]

    design = np.column_stack([np.ones(split-1), train[:-1]])
    intercept, phi = np.linalg.lstsq(design, train[1:], rcond = None)[0]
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

    return indices, theta, {"theoretical": theoretical, "frank": frank, "ar1": ar, "lpc1": inputs * gamma**lag,}


def rmse(actual, prediction):
    return float(np.sqrt(np.mean((np.asarray(actual) - prediction)**2)))


def improvement_ratio(armse, benchmark):
    return 100 * (benchmark - armse) / benchmark if benchmark else float("nan")


def copula_l2(C, fitted):
    return rmse(C, fitted)


def arrival_covariance(A, lags):
    centered = np.asarray(A, dtype = float) - np.mean(A)

    return np.array([np.mean(centered[:-k] * centered[k:]) for k in lags])


def model_covariance(sim, lags):
    mu = sim.lambdas * sim.delta
    centered = mu - sim.Pi @ mu

    return np.array([(sim.Pi*centered) @ np.linalg.matrix_power(sim.P_delta, k)
                     @ centered for k in lags])



def associated_trace(A):
    return np.log2(np.maximum(A, 1))
