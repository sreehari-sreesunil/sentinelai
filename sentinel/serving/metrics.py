"""Prometheus metrics, scraped from GET /metrics (Grafana reads them from Prometheus)."""

from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter("sentinel_predictions_total", "Predictions served", ["model_version"])
FRAUD_FLAGS = Counter("sentinel_fraud_flags_total", "Predictions with is_fraud=true")
LATENCY = Histogram("sentinel_predict_latency_seconds", "Server-side /predict latency",
                    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1))
DRIFT_SEVERITY = Gauge("sentinel_drift_severity_score", "Last drift severity score (0-1)")
DRIFTED_FEATURES = Gauge("sentinel_drifted_features", "Features flagged in the last drift check")
AGENT_ACTIONS = Counter("sentinel_agent_actions_total", "Agent decisions", ["action"])
PROMOTIONS = Counter("sentinel_promotions_total", "Challengers promoted to champion")
MODEL_VERSION = Gauge("sentinel_model_version", "Champion version currently served")
