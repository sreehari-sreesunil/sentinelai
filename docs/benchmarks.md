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
