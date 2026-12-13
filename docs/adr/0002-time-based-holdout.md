# ADR 0002: One fixed, time-based holdout for the fraud model

- Status: accepted (13 Dec 2026)
- Decision IDs: D12 (shared holdout), benchmarks table ("fixed time-based holdout")

## Context
Champion and challenger must be compared fairly (promotion rule: ROC-AUC relative gain >= 0.5%).
A fraud model in production always scores transactions that happen after its training data.

## Options
1. Random stratified 80/20 split.
2. Time-based split: sort by `Time`, first 80% train, last 20% holdout.

## Decision
Option 2. The holdout is written once to `data/processed/holdout.parquet`; every run logs its MD5
(`holdout_md5` tag in MLflow). Early stopping uses the last 15% of *train* (also by time); the
holdout is never seen during training.

## Consequences
- Honest, production-like score; no leakage of near-duplicate fraud bursts.
- Holdout fraud rate (0.1317%) differs from train (0.1830%): small, real label shift; accepted.
- The dataset spans only 2 days, so the holdout is ~7.6 hours of transactions (75 frauds); metric
  variance is high, which is another reason the 0.5% promotion margin matters.
