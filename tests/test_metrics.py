"""Metrics are checked against independent implementations, not against themselves."""

import numpy as np
import pytest
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from extval import metrics as m


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    lp = rng.normal(-0.4, 1.3, 1500)
    y = rng.binomial(1, m.expit(0.3 + 0.7 * lp))
    return y, m.expit(lp), rng.integers(0, 4, 1500).astype(float)


def test_auc_brier_logloss_match_sklearn(data):
    y, p, w = data
    p = p.round(2).clip(0.01, 0.99)  # force ties
    assert m.auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert m.auc(y, p, w) == pytest.approx(roc_auc_score(y, p, sample_weight=w))
    assert m.brier(y, p, w) == pytest.approx(brier_score_loss(y, p, sample_weight=w))
    assert m.log_loss(y, p, w) == pytest.approx(log_loss(y, p, sample_weight=w))


def test_calibration_matches_statsmodels(data):
    y, p, w = data
    lp = m.logit(p)
    family = sm.families.Binomial()
    slope = sm.GLM(y, sm.add_constant(lp), family=family, freq_weights=w).fit()
    intercept = sm.GLM(y, np.ones(len(y)), family=family, offset=lp, freq_weights=w).fit()
    assert m.calibration_slope(y, p, w) == pytest.approx(slope.params[1], abs=1e-6)
    assert m.calibration_intercept(y, p, w) == pytest.approx(intercept.params[0], abs=1e-6)


def test_integer_weights_equal_repeated_rows(data):
    y, p, w = data
    repeated = np.repeat(np.arange(len(y)), w.astype(int))
    for name in ("auc", "brier", "oe_ratio", "cal_slope", "cal_intercept", "ece"):
        f = m.METRICS[name]
        assert f(y, p, w) == pytest.approx(f(y[repeated], p[repeated]), abs=1e-6), name


def test_recovers_known_miscalibration():
    rng = np.random.default_rng(1)
    truth = rng.normal(0, 1, 200_000)
    y = rng.binomial(1, m.expit(truth))
    assert m.calibration_slope(y, m.expit(2 * truth)) == pytest.approx(0.5, abs=0.02)
    assert m.calibration_intercept(y, m.expit(truth - 1)) == pytest.approx(1.0, abs=0.02)
    assert m.ici(y, m.expit(truth)) < 0.005
    exact = np.mean(np.abs(m.expit(truth) - m.expit(2 * truth)))
    assert m.ici(y, m.expit(2 * truth)) == pytest.approx(exact, abs=0.005)


def test_net_benefit_by_hand():
    y, p = np.array([1, 1, 0, 0]), np.array([0.9, 0.1, 0.8, 0.2])
    assert m.net_benefit(y, p, 0.5) == pytest.approx(0.25 - 0.25)
    assert m.net_benefit(y, p, 0.2) == pytest.approx(0.25 - 0.5 * 0.25)


def test_separated_data_returns_nan_not_a_huge_number():
    y, p = np.array([0, 0, 0, 1, 1, 1]), np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert np.isnan(m.calibration_slope(y, p))


def test_prevalence_tools():
    rng = np.random.default_rng(2)
    y = rng.binomial(1, 0.5, 200_000)
    lp = rng.normal(np.where(y == 1, 1, -1), np.sqrt(2))  # calibrated at 50%
    p = m.expit(lp)
    w = m.prevalence_weights(y, 0.1)
    assert np.average(y, weights=w) == pytest.approx(0.1)
    corrected = m.shift_prevalence(p, 0.5, 0.1)
    assert m.oe_ratio(y, p, w) < 0.6
    assert m.oe_ratio(y, corrected, w) == pytest.approx(1, abs=0.03)


@pytest.mark.parametrize("bad", [[1.2, 0.1], [np.nan, 0.1], [-0.1, 0.1]])
def test_rejects_invalid_probabilities(bad):
    with pytest.raises(ValueError):
        m.brier([0, 1], bad)
