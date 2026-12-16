"""DriftInjector: each scenario changes what it promises and nothing else."""

import numpy as np
import pandas as pd
import pytest

from sentinel.data.split import FEATURES, TARGET
from sentinel.drift.injector import SCENARIOS, DriftInjector


@pytest.fixture
def window() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(2000, len(FEATURES))), columns=FEATURES)
    df["Amount"] = rng.exponential(80, 2000)
    df[TARGET] = (rng.random(2000) < 0.01).astype(int)
    return df


def test_every_scenario_returns_a_new_frame_same_columns(window):
    before = window.copy()
    for s in SCENARIOS:
        out = DriftInjector().inject(window, s)
        assert list(out.columns) == list(window.columns)
        assert len(out) == len(window)
    pd.testing.assert_frame_equal(window, before)  # input never edited


def test_unknown_scenario_is_rejected(window):
    with pytest.raises(ValueError, match="unknown scenario"):
        DriftInjector().inject(window, "nope")


def test_covariate_shift_moves_mean_by_magnitude_std(window):
    out = DriftInjector().covariate_shift(window, features=["V14"], magnitude=2.0)
    assert out["V14"].mean() - window["V14"].mean() == pytest.approx(2 * window["V14"].std())
    pd.testing.assert_series_equal(out["V1"], window["V1"])  # untouched feature


def test_scale_change_keeps_mean_and_scales_std(window):
    out = DriftInjector().scale_change(window, features=["V4"], factor=3.0)
    assert out["V4"].mean() == pytest.approx(window["V4"].mean())
    assert out["V4"].std() == pytest.approx(3 * window["V4"].std())


def test_feature_corruption_sets_fraction_to_value(window):
    out = DriftInjector().feature_corruption(window, fraction=0.3)
    assert (out["Amount"] == 0).mean() == pytest.approx(0.3, abs=0.03)


def test_prior_shift_hits_target_fraud_rate(window):
    out = DriftInjector().prior_shift(window, fraud_rate=0.1)
    assert out[TARGET].mean() == pytest.approx(0.1, abs=0.001)


def test_concept_drift_changes_labels_not_features(window):
    out = DriftInjector().concept_drift(window, fraction=0.05)
    pd.testing.assert_frame_equal(out[FEATURES], window[FEATURES])
    assert out[TARGET].sum() - window[TARGET].sum() == 100  # 5% of 2000 rows relabelled


def test_same_seed_same_rows(window):
    a = DriftInjector(seed=7).prior_shift(window)
    b = DriftInjector(seed=7).prior_shift(window)
    pd.testing.assert_frame_equal(a, b)
