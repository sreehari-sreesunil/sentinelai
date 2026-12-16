"""Severity scoring, the end-to-end engine on injected drift, and the JSONL log reader."""

import json

import numpy as np
import pandas as pd
import pytest

from sentinel.data.split import FEATURES, TARGET
from sentinel.drift.engine import MONITORED, DriftEngine, read_prediction_log
from sentinel.drift.injector import DriftInjector
from sentinel.drift.severity import score_severity

QUIET = {"max_psi": 0.05, "anomaly_ratio": 1.0, "prediction_change": False}


def test_severity_none_when_all_quiet():
    s = score_severity(**QUIET, relative_auc_drop=0.0)
    assert s.level == "none" and s.score == 0


def test_severity_one_loud_signal_is_high_several_is_critical():
    one = score_severity(**{**QUIET, "max_psi": 0.8}, relative_auc_drop=None)
    assert one.level == "high"
    many = score_severity(max_psi=0.8, anomaly_ratio=6, prediction_change=True,
                          relative_auc_drop=0.2)
    assert many.level == "critical"


def test_severity_degraded_performance_is_at_least_high():
    s = score_severity(**QUIET, relative_auc_drop=0.05, performance_degraded=True)
    assert s.score < 0.6 and s.level == "high"


def test_severity_without_labels_skips_performance():
    s = score_severity(**QUIET, relative_auc_drop=None)
    assert s.signals["performance"] is None


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(12_000, len(FEATURES))), columns=FEATURES)
    df["Time"] = np.arange(12_000, dtype=float)   # a clock: always "drifts"
    df[TARGET] = 0
    return df.iloc[:10_000], df.iloc[10_000:].reset_index(drop=True)


def test_engine_ignores_time_and_stays_quiet_on_clean_window(data):
    ref, cur = data
    assert "Time" not in MONITORED
    r = DriftEngine(ref).evaluate(cur)
    assert r.drifted_features == [] and r.severity.level == "none"


def test_engine_flags_covariate_shift(data):
    ref, cur = data
    r = DriftEngine(ref).evaluate(DriftInjector().covariate_shift(cur))
    assert set(r.drifted_features) == {"V14", "V17", "V12", "V10", "V4"}
    assert r.severity.level in {"high", "critical"}
    json.dumps(r.to_dict())   # the report must be JSON-ready for the API / agent


def test_read_prediction_log(tmp_path):
    path = tmp_path / "p.jsonl"
    feats = {f: 1.0 for f in FEATURES}
    lines = [
        {"ts": f"2026-12-15T10:0{i}:00+00:00", "request_id": str(i), "model_name": "m",
         "model_version": "1", "features": feats, "fraud_probability": 0.1 * i,
         "is_fraud": False, "latency_ms": 5.0}
        for i in range(3)
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    df = read_prediction_log(path)
    assert len(df) == 3 and set(FEATURES) <= set(df.columns)
    assert read_prediction_log(path, last_n=2)["fraud_probability"].tolist() == [0.1, 0.2]
