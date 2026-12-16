"""ADWIN, IsolationForest and the performance tracker."""

import numpy as np
import pandas as pd

from sentinel.drift.adwin import ADWIN
from sentinel.drift.multivariate import IsolationForestDetector
from sentinel.drift.performance import PerformanceTracker

rng = np.random.default_rng(2)


def test_adwin_quiet_on_stationary_stream():
    a = ADWIN()
    assert not any(a.update(v) for v in rng.binomial(1, 0.05, 5000))


def test_adwin_detects_mean_jump_and_drops_old_data():
    a = ADWIN()
    for v in rng.binomial(1, 0.02, 3000):
        a.update(v)
    hits = [a.update(v) for v in rng.binomial(1, 0.20, 1000)]
    assert any(hits)
    assert a.mean > 0.1           # window now mostly holds the new regime
    assert hits.index(True) < 300  # and it noticed fast


def _frame(x):
    return pd.DataFrame(x, columns=["a", "b"])


def test_isolation_forest_normal_window_is_not_drift():
    det = IsolationForestDetector(["a", "b"]).fit(_frame(rng.normal(size=(20_000, 2))))
    r = det.check(_frame(rng.normal(size=(3000, 2))))
    assert not r.drifted and r.anomaly_rate < 0.02


def test_isolation_forest_catches_joint_change_per_feature_tests_miss():
    # Reference: clusters at (+2,+2) and (-2,-2). Current: (+2,-2) and (-2,+2).
    # Each feature alone is still "half at -2, half at +2" -> PSI/KS see nothing.
    # Together, the points sit where the reference never had any -> IsolationForest sees it.
    def clusters(n, flip):
        sign = rng.choice([-1, 1], size=n)
        pts = np.column_stack([2 * sign, (-2 if flip else 2) * sign]).astype(float)
        return _frame(pts + rng.normal(0, 0.5, (n, 2)))

    r = IsolationForestDetector(["a", "b"]).fit(clusters(20_000, False)).check(clusters(3000, True))
    assert r.drifted and r.rate_ratio > 5


def test_performance_tracker_needs_enough_frauds():
    r = PerformanceTracker(0.98).evaluate([0] * 995 + [1] * 5, rng.random(1000))
    assert r.status == "insufficient_labels" and r.roc_auc is None


def test_performance_tracker_flags_auc_drop():
    y = np.array([0] * 900 + [1] * 100)
    good = np.where(y == 1, 0.9, 0.1) + rng.normal(0, 0.05, 1000)
    assert PerformanceTracker(0.98).evaluate(y, good).status == "ok"
    noisy = rng.random(1000)                  # model now guesses: AUC ~0.5
    r = PerformanceTracker(0.98).evaluate(y, noisy)
    assert r.degraded and r.relative_drop > 0.3
