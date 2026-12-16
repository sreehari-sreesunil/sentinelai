"""DriftEngine: fit once on the reference (train.parquet), then evaluate window after window.

    engine = DriftEngine.from_reference(train_df, ref_probs=train_probs)
    report = engine.evaluate(window_df, y_prob=window_probs, y_true=labels_or_None)

Windows come from the JSONL prediction log (read_prediction_log). ADWIN keeps its state
between windows, because it watches one continuous stream of predictions.
"""

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.data.split import FEATURES
from sentinel.drift.adwin import ADWIN
from sentinel.drift.multivariate import IsolationForestDetector, MultivariateDrift
from sentinel.drift.performance import PerformanceResult, PerformanceTracker
from sentinel.drift.severity import Severity, score_severity
from sentinel.drift.statistical import FeatureDrift, feature_drift, psi_bin_edges

# "Time" is seconds since the dataset started: it ALWAYS differs between past and present,
# so testing it would raise a permanent false alarm. Monitor the real features only.
MONITORED = [f for f in FEATURES if f != "Time"]


@dataclass
class DriftReport:
    n_rows: int
    features: list[FeatureDrift]
    multivariate: MultivariateDrift
    prediction_change: bool
    performance: PerformanceResult | None
    severity: Severity
    elapsed_ms: float
    window_start: str | None = None
    window_end: str | None = None
    drifted_features: list[str] = field(init=False)

    def __post_init__(self):
        """Automatically extracts the names of features where either PSI or KS detected drift."""
        self.drifted_features = [f.feature for f in self.features if f.drifted]

    def to_dict(self) -> dict:
        """Converts the report into a dictionary."""
        return {
            "n_rows": self.n_rows,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "drifted_features": self.drifted_features,
            "features": [f.to_dict() for f in self.features],
            "multivariate": self.multivariate.to_dict(),
            "prediction_change": self.prediction_change,
            "performance": self.performance.to_dict() if self.performance else None,
            "severity": self.severity.to_dict(),
            "elapsed_ms": self.elapsed_ms,
        }


class DriftEngine:
    def __init__(self, reference: pd.DataFrame, *, baseline_roc_auc: float = 0.9830,
                 psi_threshold: float = 0.2, ks_alpha: float = 0.01, ks_min_effect: float = 0.1,
                 adwin_delta: float = 0.002, iforest_alert_ratio: float = 2.0,
                 max_auc_drop: float = 0.05, features: list[str] = MONITORED, seed: int = 42):
        """Receives the historical reference DataFrame and monitoring configuration."""
        self.features = features
        self.psi_threshold, self.ks_alpha, self.ks_min_effect = psi_threshold, ks_alpha, ks_min_effect
        self._ref = {f: reference[f].to_numpy() for f in features}
        self._edges = {f: psi_bin_edges(v) for f, v in self._ref.items()}  # computed once
        self.iforest = IsolationForestDetector(features, alert_ratio=iforest_alert_ratio,
                                               seed=seed).fit(reference)
        self.adwin = ADWIN(delta=adwin_delta)
        self.tracker = PerformanceTracker(baseline_roc_auc, max_relative_drop=max_auc_drop)

    @classmethod
    def from_reference(cls, reference: pd.DataFrame, ref_probs=None, **kw) -> "DriftEngine":
        engine = cls(reference, **kw)
        if ref_probs is not None:      # warm ADWIN with "normal" predictions
            engine.warm_up(ref_probs)
        return engine

    def warm_up(self, probs) -> None:
        """Start a fresh ADWIN stream and fill it with "normal" predictions.
        ADWIN needs historical predictions to understand normal prediction behavior."""
        self.adwin = ADWIN(delta=self.adwin.delta, max_window=self.adwin.max_window)
        for p in np.asarray(probs)[-self.adwin.max_window:]:
            self.adwin.update(p)

    def evaluate(self, current: pd.DataFrame, y_prob=None, y_true=None) -> DriftReport:
        """It evaluates one incoming transaction window."""
        t0 = time.perf_counter()
        feats = [
            feature_drift(f, self._ref[f], current[f].to_numpy(), edges=self._edges[f],
                          psi_threshold=self.psi_threshold, ks_alpha=self.ks_alpha,
                          ks_min_effect=self.ks_min_effect)
            for f in self.features
        ]
        mv = self.iforest.check(current)
        changed = False
        if y_prob is not None:
            for p in np.asarray(y_prob):
                changed |= self.adwin.update(p)
        perf = None
        if y_true is not None and y_prob is not None:
            perf = self.tracker.evaluate(y_true, y_prob)
        drop = perf.relative_drop if perf is not None else None
        sev = score_severity(
            max_psi=max(f.psi for f in feats), anomaly_ratio=mv.rate_ratio,
            prediction_change=changed, relative_auc_drop=drop,
            performance_degraded=perf is not None and perf.degraded,
        )
        ts = current.get("ts")
        return DriftReport(
            n_rows=len(current), features=feats, multivariate=mv, prediction_change=changed,
            performance=perf, severity=sev,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            window_start=str(ts.min()) if ts is not None and len(ts) else None,
            window_end=str(ts.max()) if ts is not None and len(ts) else None,
        )


def read_prediction_log(path: Path, since: datetime | None = None,
                        last_n: int | None = None) -> pd.DataFrame:
    """JSONL prediction log -> one row per prediction: ts, model_version, features..., prob.

    Session 04's window aggregator replaces this for streaming; here it feeds tests and demos.
    """
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({"ts": r["ts"], "model_version": r["model_version"], **r["features"],
                         "fraud_probability": r["fraud_probability"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    if since is not None:
        df = df[df["ts"] >= pd.Timestamp(since)]
    if last_n is not None:
        df = df.tail(last_n)
    return df.reset_index(drop=True)
