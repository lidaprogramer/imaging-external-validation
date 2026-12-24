"""Patient-level (cluster) bootstrap.

Patches from one patient are correlated. Resampling patches as if they were
independent gives confidence intervals that are far too narrow, so whole
patients are resampled instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import evaluate


def cluster_bootstrap(y, p, clusters, n_boot=1000, seed=0, level=0.95):
    """Percentile intervals for every metric. One row per metric."""
    y, p = np.asarray(y), np.asarray(p, float)
    names, index = np.unique(np.asarray(clusters), return_inverse=True)
    if len(names) < 2:
        raise ValueError("at least two clusters are needed")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        weights = counts[index].astype(float)
        if len(np.unique(y[weights > 0])) < 2:
            continue
        draws.append(evaluate(y, p, weights))
    draws = pd.DataFrame(draws)
    point = evaluate(y, p)
    tail = (1 - level) / 2
    rows = []
    for metric, value in point.items():
        sample = draws[metric].dropna() if metric in draws else pd.Series(dtype=float)
        usable = len(sample) >= 0.8 * n_boot
        rows.append(
            {
                "metric": metric,
                "estimate": value,
                "lower": sample.quantile(tail) if usable else np.nan,
                "upper": sample.quantile(1 - tail) if usable else np.nan,
                "n_valid_draws": len(sample),
                "n_clusters": len(names),
            }
        )
    return pd.DataFrame(rows)
