"""Drift endpoints' brain: one DriftEngine fitted at startup on the deploy reference sample.

  GET  /drift/report?last_n=1000   -> drift of the last N real predictions (from the JSONL log)
  POST /drift/simulate             -> inject a scenario into a labelled demo window and report

Files (written by scripts/export_deploy_bundle.py):
  deploy/reference.parquet     drift baseline: recent known-good traffic (first 25k holdout rows)
  deploy/demo_window.parquet   10,000 later labelled holdout rows (what /drift/simulate breaks)
  deploy/train_sample.parquet  retraining base for the agent (falls back to the reference)
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.data.split import FEATURES, TARGET
from sentinel.drift.engine import DriftEngine, read_prediction_log
from sentinel.drift.injector import DriftInjector

log = logging.getLogger(__name__)


class DriftService:
    def __init__(self, deploy_dir: Path, log_path: Path, predict):
        self.log_path = log_path
        self.predict = predict          # DataFrame -> numpy array of fraud probabilities
        meta_path = deploy_dir / "model_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.baseline_roc_auc = float(meta.get("holdout_roc_auc", 0.9830))
        self.reference = pd.read_parquet(deploy_dir / "reference.parquet")
        self.demo = pd.read_parquet(deploy_dir / "demo_window.parquet")
        train_path = deploy_dir / "train_sample.parquet"
        self.train_base = pd.read_parquet(train_path) if train_path.exists() else self.reference
        self.ref_probs = predict(self.reference)
        self.engine = DriftEngine.from_reference(
            self.reference, ref_probs=self.ref_probs, baseline_roc_auc=self.baseline_roc_auc)
        log.info("drift engine ready: %d reference rows", len(self.reference))

    def report(self, last_n: int) -> dict:
        if not self.log_path.exists():
            return {"status": "no_predictions"}
        window = read_prediction_log(self.log_path, last_n=last_n)
        if len(window) < 50:
            return {"status": "not_enough_predictions", "n_rows": len(window), "min_rows": 50}
        self.engine.warm_up(self.ref_probs)   # judge this window on its own, not past calls
        r = self.engine.evaluate(window, y_prob=window["fraud_probability"])
        return {"status": "ok", **r.to_dict()}

    def window(self, scenario: str, n_rows: int, seed: int) -> pd.DataFrame:
        """A labelled demo window (time-ordered), with the scenario injected."""
        window = self.demo.sample(min(n_rows, len(self.demo)), random_state=seed)
        window = window.sort_values("Time").reset_index(drop=True)
        if scenario != "none":
            window = DriftInjector(seed=seed).inject(window, scenario)
        return window

    def simulate(self, scenario: str, n_rows: int, seed: int) -> dict:
        window = self.window(scenario, n_rows, seed)
        probs = self.predict(window)
        self.engine.warm_up(self.ref_probs)
        r = self.engine.evaluate(window, y_prob=probs, y_true=window[TARGET])
        return {"status": "ok", "scenario": scenario, **r.to_dict()}


def proba_fn(store):
    """Adapt the model store (lists + version) to what the engine wants (an array)."""
    def predict(df: pd.DataFrame) -> np.ndarray:
        probs, _ = store.predict_proba(df[FEATURES])
        return np.asarray(probs)
    return predict
