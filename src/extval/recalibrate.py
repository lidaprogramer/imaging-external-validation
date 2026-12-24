"""Updating a frozen model with a small amount of local data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .metrics import brier, calibration_slope, expit, fit_logistic, ici, log_loss, logit, oe_ratio


class Recalibrator:
    """method: 'none', 'intercept', 'logistic' (intercept + slope) or 'isotonic'."""

    METHODS = ("none", "intercept", "logistic", "isotonic")

    def __init__(self, method="logistic"):
        if method not in self.METHODS:
            raise ValueError(f"method must be one of {self.METHODS}")
        self.method = method

    def fit(self, y, p):
        y, x = np.asarray(y, float), logit(p)
        if self.method != "none" and len(np.unique(y)) < 2:
            raise ValueError("recalibration data must contain both classes")
        if self.method == "intercept":
            self.coef_ = np.array([fit_logistic(np.ones((len(y), 1)), y, offset=x)[0], 1.0])
        elif self.method == "logistic":
            self.coef_ = fit_logistic(np.column_stack([np.ones_like(x), x]), y)
        elif self.method == "isotonic":
            self.iso_ = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
        if self.method in ("intercept", "logistic") and np.isnan(self.coef_).any():
            raise ValueError("recalibration did not converge (separated data)")
        return self

    def transform(self, p):
        if self.method == "none":
            return np.asarray(p, float)
        if self.method == "isotonic":
            return self.iso_.predict(p)
        return expit(self.coef_[0] + self.coef_[1] * logit(p))


def local_update_curve(y, p, patients, sizes=(1, 2, 3, 5), repeats=100, seed=0):
    """How many local patients are needed before updating helps?

    For each size k, k patients are drawn to fit the update and *all remaining*
    patients are used to test it. No patient is ever on both sides. A draw whose
    update cannot be fitted is recorded as failed rather than silently dropped.
    """
    y, p, patients = np.asarray(y), np.asarray(p, float), np.asarray(patients)
    names = np.unique(patients)
    rng = np.random.default_rng(seed)
    rows = []
    for k in sizes:
        if len(names) - k < 2:
            continue
        for repeat in range(repeats):
            local = np.isin(patients, rng.choice(names, k, replace=False))
            if len(np.unique(y[~local])) < 2:
                continue
            for method in Recalibrator.METHODS:
                row = {"n_patients": k, "repeat": repeat, "method": method, "failed": False}
                try:
                    q = Recalibrator(method).fit(y[local], p[local]).transform(p[~local])
                    row.update(
                        log_loss=log_loss(y[~local], q),
                        brier=brier(y[~local], q),
                        ici=ici(y[~local], q),
                        cal_slope=calibration_slope(y[~local], q),
                        oe_ratio=oe_ratio(y[~local], q),
                    )
                except ValueError:
                    row["failed"] = True
                rows.append(row)
    return pd.DataFrame(rows)


def summarise_updates(curve):
    """Median Brier/ICI, and how often each update beats the original model."""
    if curve.empty:
        return curve
    keys = ["n_patients", "repeat"]
    base = curve[curve.method == "none"][keys + ["brier"]].rename(columns={"brier": "base"})
    merged = curve.merge(base, on=keys)
    merged["better"] = merged["brier"] < merged["base"]
    ok = merged[~merged.failed]
    summary = ok.groupby(["n_patients", "method"]).agg(
        brier_median=("brier", "median"),
        brier_p90=("brier", lambda s: s.quantile(0.9)),
        ici_median=("ici", "median"),
        better_than_original=("better", "mean"),
    )
    summary["failed_fits"] = merged.groupby(["n_patients", "method"])["failed"].sum()
    summary.loc[summary.index.get_level_values("method") == "none", "better_than_original"] = np.nan
    return summary.reset_index()
