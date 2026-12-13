# ADR 0003: MLflow registry with aliases, SQLite backend

- Status: accepted (13 Dec 2026)
- Decision IDs: D11, D13

## Context
The API must always serve "the current best model" and switch without a redeploy; we need
rollback. MLflow 3 deprecates registry *stages* (Staging/Production) in favour of *aliases*.

## Decision
- Registered model `fraud-xgboost`; aliases `champion` (served), `challenger` (candidate),
  `rollback` (previous champion, Session 07). Serving loads `models:/fraud-xgboost@champion`.
- First registered version becomes `champion` automatically (bootstrap); later versions become
  `challenger` until the promotion rule (D12) runs.
- Tracking/registry store: SQLite (`mlflow.db`), artifacts in `mlartifacts/`; in Compose the same
  via an MLflow server + volume. All settings overridable with `SENTINEL_MLFLOW_TRACKING_URI`.

## Consequences
- Promotion and rollback are a single alias move; no image rebuild.
- SQLite allows one writer: fine for one retrainer; Postgres + S3 is the documented scale path.
