"""Agent policy (pure rules) and the LangGraph loop through the API."""

import numpy as np
import pandas as pd

from sentinel.agent.policy import decide, stuck_features


def report(level="none", drifted=(), perf=None, anomalies=False):
    return {"severity": {"level": level, "score": 0.0}, "drifted_features": list(drifted),
            "performance": perf, "multivariate": {"drifted": anomalies}}


def test_stuck_feature_means_data_quality_not_retrain():
    action, _ = decide(report("high", ["Amount"]), stuck=["Amount"])
    assert action == "data_quality_incident"


def test_measured_accuracy_drop_means_retrain():
    action, reason = decide(report("high", perf={"status": "degraded", "relative_drop": 0.08}), [])
    assert action == "retrain" and "8.0%" in reason


def test_fraud_wave_without_accuracy_drop_is_alert_only():
    assert decide(report("high", ["V2"], anomalies=True), [])[0] == "alert"


def test_input_drift_without_fraud_wave_means_retrain():
    assert decide(report("high", ["V14"]), [])[0] == "retrain"


def test_quiet_window_is_monitor():
    assert decide(report("low"), [])[0] == "monitor"


def test_stuck_features_detects_default_fill():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"Amount": rng.exponential(80, 5000), "V1": rng.normal(size=5000)})
    cur = ref.iloc[:1000].copy()
    cur.loc[cur.index[:300], "Amount"] = 0.0
    assert stuck_features(ref, cur, ["Amount", "V1"]) == ["Amount"]
