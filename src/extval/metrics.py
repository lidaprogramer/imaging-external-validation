"""Discrimination, calibration and clinical-utility metrics.

Every function accepts optional non-negative ``weights``. That one design choice
serves two purposes: the cluster bootstrap passes patient multiplicities as
weights, and the prevalence analysis passes importance weights.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    x = np.clip(np.asarray(x, float), -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


def _prepare(y, p, weights):
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, float)
    if not (y.shape == p.shape == w.shape) or y.ndim != 1:
        raise ValueError("y, p and weights must be 1-D arrays of equal length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must be binary (0/1)")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("p must be probabilities in [0, 1]")
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    return y, p, w


def fit_logistic(X, y, weights=None, offset=None, max_iter=100, tol=1e-9, max_coef=50.0):
    """Unpenalised weighted logistic regression by Newton's method.

    Returns NaNs when the fit does not converge or the data are separated, so
    that a caller never mistakes a divergent estimate for a result. Coefficients
    beyond ``max_coef`` are treated as a sign of separation.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    beta = np.zeros(X.shape[1])
    nan = np.full(X.shape[1], np.nan)

    def loglik(b):
        eta = X @ b + off
        return np.sum(w * (y * eta - np.logaddexp(0, eta)))

    current = loglik(beta)
    for _ in range(max_iter):
        mu = expit(X @ beta + off)
        gradient = X.T @ (w * (y - mu))
        hessian = (X * (w * mu * (1 - mu))[:, None]).T @ X
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return nan
        scale = 1.0
        while scale > 1e-8:
            candidate = loglik(beta + scale * step)
            if candidate >= current - 1e-12:
                break
            scale /= 2
        beta = beta + scale * step
        if not np.isfinite(beta).all() or np.abs(beta).max() > max_coef:
            return nan
        current = loglik(beta)
        if np.abs(scale * step).max() < tol:
            return beta
    return nan


def auc(y, p, weights=None):
    """Weighted c-statistic; ties count one half."""
    y, p, w = _prepare(y, p, weights)
    pos_total, neg_total = w[y == 1].sum(), w[y == 0].sum()
    if pos_total == 0 or neg_total == 0:
        return np.nan
    _, index = np.unique(p, return_inverse=True)
    pos = np.bincount(index, w * y)
    neg = np.bincount(index, w * (1 - y))
    below = np.cumsum(neg) - neg
    return float(np.sum(pos * (below + 0.5 * neg)) / (pos_total * neg_total))


def brier(y, p, weights=None):
    y, p, w = _prepare(y, p, weights)
    return float(np.average((y - p) ** 2, weights=w))


def scaled_brier(y, p, weights=None):
    """1 - Brier / Brier of a model that always predicts the prevalence."""
    y, p, w = _prepare(y, p, weights)
    prevalence = np.average(y, weights=w)
    reference = prevalence * (1 - prevalence)
    return np.nan if reference == 0 else float(1 - brier(y, p, w) / reference)


def log_loss(y, p, weights=None):
    y, p, w = _prepare(y, p, weights)
    q = np.clip(p, EPS, 1 - EPS)
    return float(-np.average(y * np.log(q) + (1 - y) * np.log(1 - q), weights=w))


def oe_ratio(y, p, weights=None):
    """Observed / expected events. Above 1 the model under-predicts."""
    y, p, w = _prepare(y, p, weights)
    expected = np.sum(w * p)
    return np.nan if expected == 0 else float(np.sum(w * y) / expected)


def calibration_intercept(y, p, weights=None):
    """Calibration-in-the-large: intercept with the logit as an offset."""
    y, p, w = _prepare(y, p, weights)
    return float(fit_logistic(np.ones((len(y), 1)), y, w, offset=logit(p))[0])


def calibration_slope(y, p, weights=None):
    """Below 1: predictions too extreme. Above 1: too cautious."""
    y, p, w = _prepare(y, p, weights)
    X = np.column_stack([np.ones(len(y)), logit(p)])
    return float(fit_logistic(X, y, w)[1])


def _spline_basis(x, knots):
    """Restricted cubic spline basis (Harrell), linear beyond the outer knots."""
    k = len(knots)
    norm = (knots[-1] - knots[0]) ** 2

    def cube(v):
        return np.maximum(v, 0) ** 3

    columns = [np.ones_like(x), x]
    for j in range(k - 2):
        gap = knots[-1] - knots[-2]
        term = (
            cube(x - knots[j])
            - cube(x - knots[-2]) * (knots[-1] - knots[j]) / gap
            + cube(x - knots[-1]) * (knots[-2] - knots[j]) / gap
        )
        columns.append(term / norm)
    return np.column_stack(columns)


def flexible_calibration(y, p, weights=None, grid=None):
    """Spline-smoothed observed risk at ``grid`` (default: at every p).

    Falls back to a logistic line when the spline cannot be fitted, and to NaN
    when that fails too.
    """
    y, p, w = _prepare(y, p, weights)
    x = logit(p)
    knots = np.quantile(x[w > 0], [0.05, 0.35, 0.65, 0.95])
    target = x if grid is None else logit(grid)
    if np.min(np.diff(knots)) > 1e-6:
        beta = fit_logistic(_spline_basis(x, knots), y, w, max_coef=1e4)
        if not np.isnan(beta).any():
            return expit(_spline_basis(target, knots) @ beta)
    # Too few distinct predictions, or a separated spline: use a straight line.
    beta = fit_logistic(np.column_stack([np.ones_like(x), x]), y, w)
    return expit(np.column_stack([np.ones_like(target), target]) @ beta)


def ici(y, p, weights=None):
    """Integrated calibration index: mean |smoothed observed - predicted|."""
    y, p, w = _prepare(y, p, weights)
    return float(np.average(np.abs(flexible_calibration(y, p, w) - p), weights=w))


def ece(y, p, weights=None, n_bins=10):
    """Expected calibration error with equal-width bins. Depends on n_bins."""
    y, p, w = _prepare(y, p, weights)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    gap = np.bincount(bins, w * (y - p), minlength=n_bins)
    return float(np.abs(gap).sum() / w.sum())


def net_benefit(y, p, threshold, weights=None):
    """Net benefit of acting when p >= threshold."""
    y, p, w = _prepare(y, p, weights)
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    act = p >= threshold
    tp = np.sum(w * act * y) / w.sum()
    fp = np.sum(w * act * (1 - y)) / w.sum()
    return float(tp - fp * threshold / (1 - threshold))


def prevalence_weights(y, target):
    """Weights that make the weighted event proportion equal ``target``.

    Valid only under label shift: the image distribution within each class is
    assumed to be the same at the target prevalence.
    """
    y = np.asarray(y, float)
    if not 0 < target < 1:
        raise ValueError("target prevalence must be between 0 and 1")
    observed = y.mean()
    if observed in (0, 1):
        raise ValueError("both classes are required")
    return np.where(y == 1, target / observed, (1 - target) / (1 - observed))


def shift_prevalence(p, source, target):
    """Bayes correction of probabilities from one prevalence to another."""
    return expit(logit(p) + logit(target) - logit(source))


METRICS = {
    "auc": auc,
    "brier": brier,
    "scaled_brier": scaled_brier,
    "log_loss": log_loss,
    "oe_ratio": oe_ratio,
    "cal_intercept": calibration_intercept,
    "cal_slope": calibration_slope,
    "ici": ici,
    "ece": ece,
}


def evaluate(y, p, weights=None):
    return {name: function(y, p, weights) for name, function in METRICS.items()}
