"""Penalised logistic regression, tuned and tested by patient."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PENALTIES = [1.0, 1e1, 1e2, 1e3, 1e4]  # larger means simpler
# scikit-learn 1.10 replaces C with alpha = 1 / C. Support both.
if "alpha" in LogisticRegression().get_params():
    GRID = {"logisticregression__alpha": PENALTIES}
else:
    GRID = {"logisticregression__C": [1 / a for a in PENALTIES]}


def fit(X, y, patients, folds=5):
    """Choose the penalty by patient-grouped CV on log loss, then refit."""
    folds = min(folds, len(np.unique(patients)))
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    search = GridSearchCV(pipeline, GRID, scoring="neg_log_loss", cv=GroupKFold(folds), n_jobs=-1)
    return search.fit(X, y, groups=patients)


def internal_predictions(X, y, patients, folds=5):
    """Nested, patient-grouped out-of-fold predictions for internal validation."""
    p = np.full(len(y), np.nan)
    for train, test in GroupKFold(folds).split(X, y, patients):
        assert not set(patients[train]) & set(patients[test])
        p[test] = fit(X[train], y[train], patients[train], folds).predict_proba(X[test])[:, 1]
    return p
