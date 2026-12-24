import numpy as np
import pytest
from pmvalsampsize.pmvalsampsize import pmvalsampsize

from extval.bootstrap import cluster_bootstrap
from extval.metrics import expit
from extval.pipeline import verdict
from extval.recalibrate import Recalibrator, local_update_curve
from extval.samplesize import (
    intraclass_correlation,
    n_for_auc,
    n_for_oe,
    n_for_slope,
    required_sample_size,
)


def clustered(seed=0, patients=12, size=80, spread=1.0):
    rng = np.random.default_rng(seed)
    ids = np.repeat(np.arange(patients), size)
    lp = rng.normal(0, 1.2, len(ids))
    y = rng.binomial(1, expit(lp + rng.normal(0, spread, patients)[ids]))
    return y, expit(lp), ids


def width(table, metric):
    row = table.set_index("metric").loc[metric]
    return row.upper - row.lower


def test_patient_intervals_are_wider_than_naive_ones():
    y, p, ids = clustered()
    by_patient = cluster_bootstrap(y, p, ids, 200)
    naive = cluster_bootstrap(y, p, np.arange(len(y)), 200)
    assert width(by_patient, "oe_ratio") > 2 * width(naive, "oe_ratio")


def test_bootstrap_is_reproducible():
    y, p, ids = clustered()
    a, b = (cluster_bootstrap(y, p, ids, 50, seed=3) for _ in range(2))
    assert a.equals(b)


def test_sample_size_agrees_with_reference_package(capsys):
    reference = pmvalsampsize(
        type="b",
        prevalence=0.43,
        cstatistic=0.77,
        oeciwidth=0.22,
        csciwidth=0.3,
        lpnormal=(-0.38, 1.08),
    )["results_table"]
    lp = np.random.default_rng(1).normal(-0.38, 1.08, 1_000_000)
    ours = [n_for_oe(0.43, 0.22), n_for_slope(lp, 0.3), n_for_auc(0.43, 0.77, 0.1)]
    for mine, row in zip(ours, reference[:3]):
        assert mine == pytest.approx(float(row[1]), rel=0.01)


def test_clustering_reduces_effective_sample_size():
    y, p, ids = clustered(spread=1.5)
    assert intraclass_correlation(y - p, ids) > 0.05
    result = required_sample_size(y, p, ids, 0.75)
    assert result["effective_n"] < len(y) / 3
    shuffled = np.random.default_rng(0).permutation(ids)
    assert intraclass_correlation(y - p, shuffled) < 0.02


def test_recalibration_repairs_a_known_distortion():
    rng = np.random.default_rng(4)
    lp = rng.normal(0, 1.2, 40_000)
    y = rng.binomial(1, expit(lp))
    distorted = expit(1 + 2 * lp)
    fixed = Recalibrator("logistic").fit(y, distorted).transform(distorted)
    assert np.abs(fixed - expit(lp)).max() < 0.03
    assert np.array_equal(Recalibrator("none").fit(y, distorted).transform(distorted), distorted)


def test_recalibration_needs_both_classes():
    with pytest.raises(ValueError):
        Recalibrator("intercept").fit([1, 1, 1], [0.2, 0.5, 0.7])


def test_update_curve_reports_failures():
    y, p, ids = clustered(patients=6)
    y = np.where(ids == 0, 1, y)  # one patient with a single class
    curve = local_update_curve(y, p, ids, sizes=(1, 2, 5), repeats=30)
    assert set(curve.n_patients) == {1, 2}  # 5 would leave only one test patient
    failed = curve[curve.failed]
    assert len(failed) and "none" not in set(failed.method)


@pytest.mark.parametrize(
    "interval, expected",
    [
        ((0.9, 1.1), "met"),
        ((0.7, 1.1), "inconclusive"),
        ((0.5, 0.7), "not met"),
        ((np.nan, np.nan), "not estimable"),
    ],
)
def test_verdict(interval, expected):
    assert verdict(*interval, (0.8, 1.25)) == expected
