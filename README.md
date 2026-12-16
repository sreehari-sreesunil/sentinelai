# SentinelAI

A fraud-detection model that watches itself. Every prediction is logged; a drift engine
compares live data with the training data; a LangGraph agent diagnoses the problem, decides
what to do, retrains a challenger when that helps, and promotes it only if it is measurably
better. Every number below is reproducible from [docs/benchmarks.md](docs/benchmarks.md).

**Live demo:** https://sentinelai-production-76e30aec.up.railway.app (dashboard: inject a drift scenario, watch the agent decide; API docs at [/docs](https://sentinelai-production-76e30aec.up.railway.app/docs))

## Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /predict| API[FastAPI<br/>XGBoost champion]
    API -->|append| LOG[(JSONL<br/>prediction log)]
    LOG --> DE
    REF[(Reference<br/>train sample)] --> DE
    subgraph DE[Drift engine]
        PSI[PSI] --- KS[KS<br/>effect-size gated]
        IF[IsolationForest] --- AD[ADWIN]
        PERF[Performance<br/>tracker]
    end
    DE --> SEV[Severity 0-1<br/>none..critical]
    SEV --> AG
    subgraph AG[LangGraph agent]
        D1[diagnose] --> D2[assess] --> D3[decide]
        D3 -->|retrain| D4[execute:<br/>retrain + gate]
        D3 -->|monitor / alert /<br/>data quality| D5[report]
        D4 --> D5
    end
    D4 -->|ROC-AUC gain >= 0.5%| REG[(MLflow registry<br/>champion / challenger / rollback)]
    REG -->|hot-reload 30 s| API
    D5 --> INC[(Incidents)]
    API -->|/metrics| PROM[Prometheus] --> GRAF[Grafana]
```

## Try it (live demo)

Open the live URL and click a scenario on the dashboard, or call the API from [/docs](https://sentinelai-production-76e30aec.up.railway.app/docs):

| Call | What you see |
|---|---|
| `POST /predict` | fraud probability for one transaction (30 features) |
| `POST /drift/simulate` `{"scenario": "covariate_shift"}` | every detector's verdict + severity |
| `POST /agent/run` `{"scenario": "concept_drift"}` | the agent detects a new fraud pattern, retrains, passes the gate, promotes v1 -> v2 |
| `POST /agent/run` `{"scenario": "feature_corruption"}` | data-quality incident, **no** retrain (never train on a broken pipeline) |
| `GET /incidents` | the agent's incident reports |
| `GET /drift/report` | drift of the last N real predictions |
| `GET /metrics/` | Prometheus metrics |

Scenarios: `none`, `covariate_shift`, `scale_change`, `feature_corruption`, `prior_shift`,
`concept_drift`.

## What each detector is for

| Scenario (DriftInjector) | What changes | Caught by | Agent action |
|---|---|---|---|
| covariate_shift | feature means move | PSI, KS | retrain -> promote if better |
| scale_change | feature spread grows | PSI, KS | retrain -> gate decides |
| feature_corruption | `Amount` stuck at 0 | PSI, KS + stuck-value check | data-quality incident |
| prior_shift | fraud wave (10% fraud) | IsolationForest, ADWIN | alert fraud ops, model is fine |
| concept_drift | labels change, inputs don't | performance tracker only | retrain -> promote |

## Key design decisions (full list in [docs/adr](docs/adr))

- **Time-based holdout** (last 20% by time): the model always predicts the future. ([0002](docs/adr/0002-time-based-holdout.md))
- **MLflow aliases** champion / challenger / rollback; the API loads by version and polls every 30 s. ([0003](docs/adr/0003-mlflow-aliases-sqlite.md), [0006](docs/adr/0006-serving-jsonl-hot-reload-compose.md))
- **KS gated by effect size** (p < 0.01 *and* D >= 0.1): with 200k reference rows the p-value alone flags nearly every feature on clean data. ([0007](docs/adr/0007-drift-engine.md))
- **`Time` is never monitored**: it is a clock, so it always looks drifted.
- **Deterministic policy decides, the agent explains**: no LLM in the decision path. ([0008](docs/adr/0008-agent-deploy-scope-cut.md))
- **Promotion gate**: challenger must beat the champion by >= 0.5% relative ROC-AUC on the same recent slice.

## Run locally

```bash
py -3.12 -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -e ".[dev]" && pip install "pyopenssl>=25"
dvc pull                                   # creditcard.csv (Google Drive remote)
python -m sentinel.data.split              # time-based train / holdout
python -m sentinel.models.train_xgb        # train + register v1 as champion
uvicorn sentinel.serving.api:app --port 8000
pytest -q
```

Full stack with MLflow server, Prometheus and Grafana (dashboard at http://localhost:3000):

```bash
docker compose --profile monitoring up -d --build
SENTINEL_MLFLOW_TRACKING_URI=http://localhost:5000 python -m sentinel.models.train_xgb
```

Railway runs one container: the champion and a reference sample are exported into `deploy/`
by `python scripts/export_deploy_bundle.py` (no MLflow server needed in production demo).

## LLM explanations (Gemini / Groq) and MCP

- **LLM explanations**: after the policy decides, the agent asks an LLM (Gemini Flash free
  tier via `SENTINEL_GEMINI_API_KEY`, or Groq via `SENTINEL_GROQ_API_KEY`; temperature 0, JSON
  output) to explain the incident for the on-call engineer. The decided action is passed in as
  a fact and cannot be changed; no key or any failure falls back to a template.
- **MCP server** (FastMCP): live over HTTP at `<live URL>/mcp/` (dashboard panel 4 calls it), or locally over stdio with `python -m sentinel.mcp_server`; it exposes `model_health`,
  `drift_report`, `simulate_drift`, `run_agent`, `list_incidents` to an AI assistant. Claude
  Desktop config:

```json
{"mcpServers": {"sentinelai": {"command": "python", "args": ["-m", "sentinel.mcp_server"],
  "env": {"SENTINEL_API_URL": "https://sentinelai-production-76e30aec.up.railway.app"}}}}
```

## Streamlit UI

Live: https://sentinelai-f7bqummu7tzrhmqekwjmcg.streamlit.app/ . `streamlit_app/app.py` is a thin client over the API (inject drift, run the agent, detector
table, PSI chart, champion vs challenger, incident history):

```bash
pip install -r streamlit_app/requirements.txt
SENTINEL_API_URL=http://localhost:8000 streamlit run streamlit_app/app.py
```

## Stack

Python 3.12, XGBoost, scikit-learn, SciPy, FastAPI, MLflow, LangGraph, Gemini/Groq, FastMCP, Streamlit, Prometheus, Grafana,
Docker Compose, GitHub Actions, DVC, Railway.

## Scope and honest limits

Cut on 16 Dec to ship on time (ADR 0008): DistilBERT sentiment and LSTM/Prophet forecaster
models, Spark aggregation. Limits: the live demo
simulates labelled drift windows from the holdout (real chargeback labels don't exist here);
on Railway promoted models live in memory and reset on redeploy.
