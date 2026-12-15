"""Append-only JSONL prediction log: one JSON object per line, one line per prediction.

This file is the contract between the API and the drift worker (D3): the API only appends,
the worker only reads. JSONL because a crash can cut off at most the last line, and any
reader (Pandas, Spark, `tail -f`) can consume it without a schema registry or a broker.
"""

import json
import threading
from datetime import UTC, datetime
from pathlib import Path


class PredictionLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Sync endpoints run in a thread pool, so two requests can log at the same moment.
        # The lock makes each line land whole instead of two lines interleaving.
        self._lock = threading.Lock()

    def log(self, *, request_id: str, model_name: str, model_version: str, features: dict,
            fraud_probability: float, is_fraud: bool, latency_ms: float) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(),  # UTC: windows in Session 04 are by this field
            "request_id": request_id,
            "model_name": model_name,
            "model_version": model_version,
            "features": features,                # raw inputs: needed for feature drift (PSI/KS)
            "fraud_probability": fraud_probability,  # needed for prediction drift
            "is_fraud": is_fraud,
            "latency_ms": round(latency_ms, 3),
        }
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line)
