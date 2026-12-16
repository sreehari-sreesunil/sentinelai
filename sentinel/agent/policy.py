"""The deterministic policy: which action for which situation. No LLM decides anything here.

  situation                                         action
  ------------------------------------------------  -------------------------------
  a feature is stuck at one value (broken pipeline) data_quality_incident (NO retrain:
                                                    retraining on broken data bakes the
                                                    bug into the model)
  labels show the model got worse (AUC -5%)         retrain
  IsolationForest fired (fraud-mix change) and      alert (fraud wave: model is fine,
  labels do NOT show harm                           fraud-ops team must know)
  inputs drifted and severity high/critical         retrain
  severity medium                                   alert
  severity none/low                                 monitor
"""

import numpy as np
import pandas as pd

STUCK_SHARE = 0.20   # one exact value in >= 20% of current rows...
STUCK_REF_MAX = 0.05  # ...but in < 5% of reference rows


def stuck_features(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> list[str]:
    """Features where a single repeated value suddenly dominates (e.g. Amount = 0 default)."""
    out = []
    for f in features:
        cur = current[f]
        if cur.empty:
            continue
        counts = cur.value_counts(normalize=True)
        value, share = counts.index[0], float(counts.iloc[0])
        ref_share = float(np.mean(reference[f].to_numpy() == value))
        if share >= STUCK_SHARE and ref_share < STUCK_REF_MAX:
            out.append(f)
    return out


def decide(report: dict, stuck: list[str]) -> tuple[str, str]:
    """Return (action, reason) from a DriftReport dict."""
    level = report["severity"]["level"]
    perf = report.get("performance") or {}
    if stuck:
        return "data_quality_incident", (
            f"{', '.join(stuck)} stuck at a single value: fix the upstream pipeline, do not retrain")
    if perf.get("status") == "degraded":
        return "retrain", f"ROC-AUC fell {perf['relative_drop']:.1%} vs baseline (labels confirm harm)"
    if level in {"high", "critical"} and report.get("multivariate", {}).get("drifted"):
        return "alert", "fraud mix changed (IsolationForest/ADWIN) but model accuracy holds: notify fraud ops"
    if level in {"high", "critical"} and report["drifted_features"]:
        return "retrain", f"inputs drifted ({', '.join(report['drifted_features'][:5])}), severity {level}"
    if level in {"high", "critical"}:
        return "alert", "prediction stream shifted without input or accuracy evidence: investigate"
    if level == "medium":
        return "alert", "moderate drift: notify on-call, keep watching"
    return "monitor", f"severity {level}: nothing to do"
