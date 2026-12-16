# ADR 0008: Rules-based LangGraph agent, single-container Railway deploy, scope cut

- Status: accepted (16 Dec 2026)
- Decision IDs: D8, D12, D18

## Context
On 16 Dec the submission deadline moved from 19 Dec to the same day. Following the D18
priority list, the XGBoost self-healing loop and the mandatory stack stay; the rest is cut.

## Decision
- **Agent = LangGraph `StateGraph`, 5 nodes**: diagnose (drift engine + stuck-feature check)
  -> assess (template explanation) -> decide (deterministic policy) -> execute (retrain +
  promotion gate, only when the action is `retrain`) -> report (incident JSONL + metrics).
- **No LLM in this version**: the policy decides and templates explain. Groq would only reword
  the explanation; skipping it removes an API key, a network dependency and a failure mode.
- **Policy**: stuck feature -> `data_quality_incident` (never retrain on broken data); labels
  show >= 5% ROC-AUC drop -> `retrain`; inputs drifted + severity high -> `retrain`; only
  IsolationForest/ADWIN (fraud wave) -> `alert`; medium -> `alert`; else `monitor`.
- **Retrain**: reference + older 70% of the labelled window; champion and challenger scored on
  the newer 30% (one shared slice). Promote only if relative ROC-AUC gain >= 0.5% (D12).
  Registry mode: log + register, `rollback` alias -> old champion, `champion` -> new.
  File mode: atomic in-memory swap, version + 1.
- **Railway = one container, file mode**: `scripts/export_deploy_bundle.py` writes the champion
  (`champion.ubj`), its metadata, a 20k-row train sample (drift reference) and a 10k-row
  labelled holdout window (demo) into `deploy/`, committed to git (~7 MB). No MLflow server.
- **Observability**: Prometheus metrics at `/metrics/`; Prometheus + Grafana (6 provisioned
  panels) run locally under the Compose `monitoring` profile.
- **Cut**: DistilBERT, LSTM/Prophet forecaster, Spark, Streamlit, Groq LLM, MCP tools.

## Consequences
- The live demo shows the full loop: drift -> diagnosis -> decision -> retrain -> gate ->
  promotion, in about a second per run.
- A Railway redeploy resets promoted models and incidents (no persistent volume).
- The demo windows are simulated from the holdout; live traffic gets `/drift/report` only,
  because real labels do not exist there.

## Amendment (16 Dec 2026, evening): Groq explanations and MCP added back
- **Groq** (`sentinel/agent/explain.py`): after the policy decides, the report node asks Groq
  (`llama-3.3-70b-versatile`, temperature 0, JSON object with summary / root_cause /
  next_step, 600-char cap, 8 s timeout) to explain the incident. The action is passed in as a
  fact and cannot change. No key, timeout or malformed JSON -> template explanation.
  Key: `SENTINEL_GROQ_API_KEY` (Railway variable / `.env`).
- **MCP** (`sentinel/mcp_server.py`): FastMCP over stdio with 5 tools (model_health,
  drift_report, simulate_drift, run_agent, list_incidents) that call the HTTP API
  (`SENTINEL_API_URL`, default = Railway). Runs on the laptop, not on Railway.
- Still cut: Streamlit (the one-page dashboard at `/` covers it), DistilBERT, forecaster, Spark.
- Update: provider is switchable. `SENTINEL_GEMINI_API_KEY` (Gemini Flash free tier,
  OpenAI-compatible endpoint, JSON schema enforced) wins over `SENTINEL_GROQ_API_KEY`.
- Update: Streamlit added back as `streamlit_app/` (thin HTTP client of the API, own
  requirements file), deployed on Streamlit Community Cloud; the `/` dashboard stays as the
  zero-dependency fallback.
