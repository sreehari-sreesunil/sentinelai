# ADR 0005: Experimentation strategy — one baseline now, search inside the retraining pipeline

- Status: accepted (13 Dec 2026)
- Related: D12 (promotion rule), ADR 0002 (time-based holdout), PRD retraining pipeline
  ("DVC pull -> Random Search -> train -> evaluate -> compare")

## Context
Session 01 trained a single, well-configured XGBoost (holdout ROC-AUC 0.9830, PR-AUC 0.7933)
without hyper-parameter search or model comparison. The project is assessed on the autonomous
MLOps loop (detect -> decide -> retrain -> compare -> promote), not on leaderboard accuracy, and
time to the 19 Dec review is short.

## Options
1. Tune and compare models by hand now, then build the retraining pipeline later.
2. Ship one strong baseline now; put the search inside the automated retraining pipeline (Session 07).

## Decision
Option 2.
- **Search space (Session 07):** random search over max_depth, learning_rate, subsample,
  colsample_bytree, min_child_weight, scale_pos_weight.
- **Where it tunes:** on the time-based validation slice (last 15% of train). Never on the holdout.
- **What the holdout is for:** only the champion vs challenger decision (ROC-AUC relative gain
  >= 0.5%, D12). Tuning on it would overfit it and make that decision dishonest.
- **Tracking:** every trial is an MLflow run in the same experiment -> run-comparison screenshot
  (required deliverable).
- **Simple-model baseline:** add one logistic-regression run on the same holdout so "why XGBoost?"
  is answered with a number.

## Consequences
- The loop is built once and reused: the same code produces the first experiments and every
  drift-triggered retrain.
- Until Session 07 there is no evidence that XGBoost beats a simpler model; the README must not
  claim it before the logistic-regression number is in docs/benchmarks.md.

## Review answer (2–3 sentences)
"I trained one well-configured baseline first, because the project's value is the automated loop.
Hyper-parameter search lives inside the retraining pipeline: it tunes on a time-based validation
slice, logs every trial to MLflow, and the fixed holdout is only used for the champion/challenger
decision, so it never gets overfit. A logistic-regression baseline on the same holdout justifies
choosing XGBoost."
