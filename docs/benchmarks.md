# Benchmarks

Every README claim must point to a row here. Method column says how to reproduce it.

| Date | Area | Metric | Value | Method |
|------|------|--------|-------|--------|
| 2026-12-13 | Data | creditcard.csv rows / frauds | 284,807 / 492 (0.1727%) | `python -m sentinel.data.split` |
| 2026-12-13 | Data | Time-based train split (first 80% by Time) | 227,845 rows, 417 frauds (0.1830%) | same |
| 2026-12-13 | Data | Fixed holdout (last 20% by Time, t ≥ 145,248 s) | 56,962 rows, 75 frauds (0.1317%) | same |
| 2026-12-13 | Model quality | XGBoost holdout ROC-AUC / PR-AUC (baseline champion) | 0.9830 / 0.7933 | `python -m sentinel.models.train_xgb`, fixed time-based holdout, seed 42 |
| 2026-12-13 | Model quality | XGBoost holdout precision / recall at 0.5 | 0.9643 / 0.7200 | same |
| 2026-12-13 | Training | XGBoost train time (CPU, 16 threads), best_iteration | 3.3 s, 112 trees | same, laptop |
| 2026-12-15 | Serving | /predict latency p50 / p95 / p99 (client-side, sequential, 1 keep-alive connection, incl. JSONL write) | 11.9 / 14.6 / 19.9 ms (max 31.8 ms) | uvicorn on laptop (no Docker), `python scripts/bench_latency.py`, 1000 holdout rows after 50 warm-up |
| 2026-12-15 | Serving | /predict latency p50 / p95 / p99, API in Docker Compose, client on Windows host | 53.8 / 58.4 / 63.7 ms (max 1671.5 ms, 1 outlier) | `docker compose up -d`, `python scripts/bench_latency.py`, 1000 holdout rows after 50 warm-up |
| 2026-12-15 | Serving | /predict server-side latency p50 / p95 / p99 inside the container (validation + model + JSONL write) | 7.0 / 9.5 / 12.9 ms | `latency_ms` of the same 1000 requests in /data/logs/predictions.jsonl; the ~45 ms gap is the Windows → Docker Desktop (WSL2) port-forward hop, not the API |
| 2026-12-15 | Serving | API image size (python:3.12-slim + mlflow-skinny) | 838 MB on disk / 186 MB compressed | `docker images`, built in a Linux test env 15 Dec |
