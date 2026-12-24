"""Sample size for external validation with a binary outcome.

Closed-form criteria of Riley et al. (BMJ 2024;384:e074821), checked in the
tests against the authors' ``pmvalsampsize`` package.
"""

from __future__ import annotations

import math

import numpy as np

from .metrics import expit, logit

Z = 1.959963984540054


def n_for_oe(prevalence, ci_width=0.2, oe=1.0):
    """CI for O/E of the requested total width."""
    # width = oe * (exp(z se) - exp(-z se)) = 2 oe sinh(z se)
    se = math.asinh(ci_width / (2 * oe)) / Z
    return math.ceil((1 - prevalence) / (prevalence * se**2))


def _se_auc(n, c, prevalence):
    half = n / 2 - 1
    numerator = c * (1 - c) * (1 + half * (1 - c) / (2 - c) + half * c / (1 + c))
    return math.sqrt(numerator / (n**2 * prevalence * (1 - prevalence)))


def n_for_auc(prevalence, auc, ci_width=0.1):
    low, high = 4, 10_000_000
    while low < high:
        middle = (low + high) // 2
        if 2 * Z * _se_auc(middle, auc, prevalence) <= ci_width:
            high = middle
        else:
            low = middle + 1
    return low


def n_for_slope(linear_predictor, ci_width=0.2):
    """Uses the expected distribution of the logit, assuming a true slope of 1."""
    lp = np.asarray(linear_predictor, float)
    information = expit(lp) * (1 - expit(lp))
    a, b, c = information.mean(), (lp * information).mean(), (lp**2 * information).mean()
    se = ci_width / (2 * Z)
    return math.ceil(a / (se**2 * (a * c - b**2)))


def intraclass_correlation(values, clusters):
    """One-way ANOVA estimator, floored at zero."""
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    _, index = np.unique(clusters, return_inverse=True)
    sizes = np.bincount(index)
    k, n = len(sizes), len(values)
    if k < 2 or n <= k:
        return np.nan
    means = np.bincount(index, values) / sizes
    between = np.sum(sizes * (means - values.mean()) ** 2) / (k - 1)
    within = np.sum((values - means[index]) ** 2) / (n - k)
    size = (n - np.sum(sizes**2) / n) / (k - 1)
    total = between + (size - 1) * within
    return 0.0 if total <= 0 else float(max(0.0, (between - within) / total))


def required_sample_size(y, p, patients, auc_value, widths=None):
    """Independent n for each criterion, plus an approximate clustering penalty."""
    widths = {"oe": 0.2, "auc": 0.1, "slope": 0.2, **(widths or {})}
    y, p, patients = np.asarray(y), np.asarray(p, float), np.asarray(patients)
    prevalence = float(y.mean())
    independent = {
        "oe": n_for_oe(prevalence, widths["oe"]),
        "auc": n_for_auc(prevalence, auc_value, widths["auc"]),
        "slope": n_for_slope(logit(p), widths["slope"]),
    }
    icc = intraclass_correlation(y - p, patients)
    per_patient = len(y) / len(np.unique(patients))
    design_effect = 1 + (per_patient - 1) * icc
    n = max(independent.values())
    return {
        **{f"n_{key}": value for key, value in independent.items()},
        "n_independent": n,
        "icc_residual": icc,
        "patches_per_patient": per_patient,
        "design_effect": design_effect,
        "effective_n": len(y) / design_effect,
        "patients_available": len(np.unique(patients)),
        "patients_needed": math.ceil(n * design_effect / per_patient),
    }
