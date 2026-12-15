# ADR 0006: Serving: champion by alias, JSONL prediction log, polling hot-reload, Compose

- Status: accepted (15 Dec 2026)
- Decision IDs: D3, D11

## Context
The API must serve the current champion, survive the registry being down, hand every
prediction to the drift worker, and pick up a promoted model without a redeploy.

## Decision
- **Load by version, not alias.** Resolve `@champion` to a version number, then load
  `models:/fraud-xgboost/<n>` with the xgboost flavor and call `predict_proba` (pyfunc returns
  labels). The reported `model_version` is always the model that answered.
- **Hot-reload by polling every 30 s** (`SENTINEL_RELOAD_INTERVAL_S`). MLflow has no change
  events; one cheap alias lookup per 30 s is enough. Swap = one reference assignment; each
  request reads the reference once, so it never mixes two models. Refresh errors keep the old
  model. Only "not found" counts as "no champion"; other registry errors are logged.
- **Append-only JSONL log** (`SENTINEL_PREDICTION_LOG_PATH`): ts (UTC), request_id, model
  version, raw features, probability, decision, latency. Thread lock per line. It is the
  API -> drift-worker contract; in Compose it lives on a shared named volume.
- **Starts without a model**: `/health` = 503 `no_model` until a champion exists.
- **Images**: API on `python:3.12-slim` + `mlflow-skinny` (client only, no server/UI/SQLAlchemy),
  non-root user, deps layer before code layer. MLflow server = official image pinned to the venv
  version, SQLite + artifacts on a named volume, artifacts proxied over HTTP
  (`--artifacts-destination`), `--allowed-hosts` lists `mlflow:5000` and `localhost:5000`.
- **Compose registry is separate from the laptop `mlflow.db`**; the champion is registered into
  it by running the trainer against `http://localhost:5000`.

## Consequences
- Promotion reaches traffic in <= 30 s (verified in Compose: v1 -> v2 without restart).
- One log file grows without bound; rotation/retention is a Session 04 concern.
- `docker/requirements-api.txt` duplicates version ranges from `pyproject.toml`: keep in sync.
