"""Where, and on what kind of image, does the model fail?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import auc, brier, oe_ratio


def by_group(df, group, prob="p"):
    rows = []
    for name, part in df.groupby(group):
        rows.append(
            {
                group: name,
                "n": len(part),
                "prevalence": part.tumor.mean(),
                "auc": auc(part.tumor, part[prob]),
                "oe_ratio": oe_ratio(part.tumor, part[prob]),
                "brier": brier(part.tumor, part[prob]),
            }
        )
    return pd.DataFrame(rows).sort_values("brier", ascending=False).reset_index(drop=True)


def confident_errors(df, prob="p", top=12):
    """The predictions that were most confidently wrong."""
    out = df.assign(error=np.abs(df.tumor - df[prob]))
    out = out[out.error > 0.5].sort_values("error", ascending=False).head(top)
    return out[["center", "patient", "slide", "tumor", prob, "error", "path"]]


def feature_shift(X, names, centers, development):
    """Standardised mean difference of each feature versus development data."""
    centers = np.asarray(centers)
    reference = X[np.isin(centers, development)]
    mean, sd = reference.mean(0), reference.std(0)
    rows = {
        center: (X[centers == center].mean(0) - mean) / np.where(sd == 0, 1, sd)
        for center in np.unique(centers)
        if center not in development
    }
    return pd.DataFrame(rows, index=names)
