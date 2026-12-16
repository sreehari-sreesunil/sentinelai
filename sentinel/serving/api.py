"""FastAPI app: /health and /predict for the fraud champion.

Run locally:  uvicorn sentinel.serving.api:app --port 8000
"""

import asyncio
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from fastmcp import Client
from prometheus_client import make_asgi_app
from pydantic import BaseModel, Field

from sentinel.agent.explain import explain, pick_llm
from sentinel.agent.graph import Sentinel, read_incidents
from sentinel.config import Settings, get_settings
from sentinel.drift.injector import SCENARIOS
from sentinel.mcp_server import mcp
from sentinel.serving import metrics as m
from sentinel.serving.drift_service import DriftService, proba_fn
from sentinel.serving.model_store import ChampionStore, FileModelStore
from sentinel.serving.prediction_log import PredictionLogger
from sentinel.serving.schemas import HealthResponse, PredictResponse, Transaction
from sentinel.serving.ui import PAGE

# uvicorn configures only its own loggers; this makes our "loaded fraud-xgboost v2" lines visible
# in `docker compose logs api`.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


async def reload_loop(store: ChampionStore, interval_s: float) -> None:
    """Every `interval_s`, ask the registry which version is champion; swap if it moved.

    Polling (not a push/webhook) because MLflow has no change notifications, and a 30 s
    delay after a promotion is fine for this use case (D11). The registry call and model
    load are blocking I/O, so they run in a worker thread to keep the event loop free.
    """
    while True:
        await asyncio.sleep(interval_s)
        try:
            await asyncio.to_thread(store.refresh)
        except Exception:  # registry briefly down: keep serving the old model, try again later
            log.exception("champion refresh failed; keeping v%s", store.version)


class SimulateRequest(BaseModel):
    scenario: str = Field("covariate_shift", description=f"one of: none, {', '.join(SCENARIOS)}")
    n_rows: int = Field(5000, ge=100, le=10_000)
    seed: int = 42


class McpCall(BaseModel):
    tool: str
    arguments: dict = Field(default_factory=dict)


MCP_DEMO_TOOLS = ("model_health", "list_incidents", "simulate_drift", "run_agent",
                  "drift_report")


async def _mcp_list() -> list[dict]:
    async with Client(mcp) as c:   # in-memory MCP session: real protocol, no network hop
        return [{"name": t.name, "description": t.description} for t in await c.list_tools()]


async def _mcp_call(tool: str, arguments: dict) -> dict:
    async with Client(mcp) as c:
        r = await c.call_tool(tool, arguments)
        data = r.data if r.data is not None else json.loads(r.content[0].text)
        return {"tool": tool, "arguments": arguments, "result": data}


def make_store(s: Settings):
    """Registry mode (laptop, Compose) or file mode (Railway: one container, no MLflow)."""
    if s.model_source == "file":
        meta = json.loads((s.deploy_dir / "model_meta.json").read_text())
        return FileModelStore(s.deploy_dir / "champion.ubj", str(meta["version"]))
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    return ChampionStore(s.registered_model, experiment=s.mlflow_experiment)


def create_app(settings: Settings | None = None) -> FastAPI:
    """App factory: tests pass their own Settings; production uses the env-based defaults."""
    s = settings or get_settings()
    # MCP over HTTP at /mcp/: remote AI clients can use the same 5 tools as the stdio server.
    # stateless + JSON responses = plain request/response, works behind Railway's proxy.
    mcp_http = mcp.http_app(path="/", stateless_http=True, json_response=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once at startup (before the first request) and once at shutdown (after `yield`).
        store = make_store(s)
        try:
            store.refresh()
        except Exception:  # registry down -> start anyway; /health says no_model
            log.exception("could not load champion at startup")
        app.state.store = store
        app.state.pred_log = PredictionLogger(s.prediction_log_path)
        app.state.drift = app.state.agent = None
        app.state.agent_lock = threading.Lock()   # one agent run at a time
        if store.version is not None and (s.deploy_dir / "reference.parquet").exists():
            try:
                d = DriftService(s.deploy_dir, s.prediction_log_path, proba_fn(store))
                llm_provider, llm_key, llm_model = pick_llm(s)
                log.info("incident explanations: %s", llm_provider or "template (no LLM key)")
                app.state.drift = d
                app.state.agent = Sentinel(d.engine, store, d.reference, d.predict, d.ref_probs,
                                           s.incident_log_path, train_base=d.train_base,
                                           explainer=lambda inc: explain(
                                               inc, llm_key, llm_model, s.groq_timeout_s,
                                               provider=llm_provider or "groq"))
            except Exception:  # drift is an extra: never stop /predict from serving
                log.exception("drift engine / agent failed to start")
        if store.version and store.version.isdigit():
            m.MODEL_VERSION.set(int(store.version))
        # File mode has nothing to poll: the model only changes with a new deploy.
        reloader = None
        if s.model_source != "file":
            reloader = asyncio.create_task(reload_loop(store, s.reload_interval_s))
        async with mcp_http.lifespan(app):   # the MCP app needs its own startup/shutdown
            yield
        if reloader:
            reloader.cancel()  # shutdown: stop the background loop cleanly

    app = FastAPI(
        title="SentinelAI",
        version="0.2.0",
        description="Fraud model that watches itself: /predict, drift detection "
                    "(/drift/*), and a LangGraph agent that diagnoses, decides, retrains and "
                    "promotes (/agent/run). Try POST /agent/run with scenario=concept_drift.",
        lifespan=lifespan,
    )
    app.mount("/metrics", make_asgi_app())   # Prometheus scrapes this
    app.mount("/mcp", mcp_http)               # MCP endpoint for AI clients

    @app.get("/mcp-tools")
    def mcp_tools() -> list[dict]:
        """The tools an AI assistant sees through MCP (read from the MCP server itself)."""
        return asyncio.run(_mcp_list())

    @app.post("/mcp-call")
    def mcp_call(body: McpCall) -> dict:
        """Call one MCP tool exactly like an AI client would (MCP client -> MCP server -> API).

        Sync def on purpose: it runs in a worker thread with its own event loop, so the tool's
        HTTP call back into this API never blocks the main loop.
        """
        if body.tool not in MCP_DEMO_TOOLS:
            raise HTTPException(status_code=422, detail=f"tool must be one of {MCP_DEMO_TOOLS}")
        return asyncio.run(_mcp_call(body.tool, body.arguments))

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request, response: Response) -> HealthResponse:
        store: ChampionStore = request.app.state.store
        if store.version is None:
            response.status_code = 503  # load balancers / Compose treat non-2xx as not ready
        return HealthResponse(
            status="ok" if store.version else "no_model",
            model_name=s.registered_model,
            model_version=store.version,
        )

    # Plain `def`, not `async def`: predict_proba is CPU work that would block the event loop.
    # FastAPI runs sync endpoints in a thread pool, so other requests keep being served.
    @app.post("/predict", response_model=PredictResponse)
    def predict(tx: Transaction, request: Request) -> PredictResponse:
        t0 = time.perf_counter()
        store: ChampionStore = request.app.state.store
        if store.version is None:
            raise HTTPException(status_code=503, detail="no champion model loaded")
        features = tx.model_dump()
        [proba], version = store.predict_proba(pd.DataFrame([features]))
        resp = PredictResponse(
            request_id=uuid.uuid4().hex,
            fraud_probability=proba,
            is_fraud=proba >= s.fraud_threshold,
            threshold=s.fraud_threshold,
            model_version=version,
        )
        request.app.state.pred_log.log(
            request_id=resp.request_id, model_name=s.registered_model, model_version=version,
            features=features, fraud_probability=proba, is_fraud=resp.is_fraud,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        m.PREDICTIONS.labels(model_version=version).inc()
        m.FRAUD_FLAGS.inc(resp.is_fraud)
        m.LATENCY.observe(time.perf_counter() - t0)
        return resp

    def drift_service(request: Request) -> DriftService:
        svc = request.app.state.drift
        if svc is None:
            raise HTTPException(status_code=503, detail="drift engine not available")
        return svc

    @app.get("/", include_in_schema=False)
    def root() -> HTMLResponse:
        return HTMLResponse(PAGE)   # one-page dashboard; it calls the endpoints below

    @app.get("/drift/report")
    def drift_report(request: Request, last_n: int = Query(1000, ge=50, le=20_000)) -> dict:
        """Drift of the last `last_n` real predictions vs the training reference (no labels)."""
        result = drift_service(request).report(last_n)
        if result.get("status") == "ok":
            m.DRIFT_SEVERITY.set(result["severity"]["score"])
            m.DRIFTED_FEATURES.set(len(result["drifted_features"]))
        return result

    @app.post("/drift/simulate")
    def drift_simulate(body: SimulateRequest, request: Request) -> dict:
        """Inject a drift scenario into a labelled holdout window and run every detector."""
        if body.scenario != "none" and body.scenario not in SCENARIOS:
            raise HTTPException(status_code=422, detail=f"scenario must be none or {SCENARIOS}")
        return drift_service(request).simulate(body.scenario, body.n_rows, body.seed)

    @app.post("/agent/run")
    def agent_run(body: SimulateRequest, request: Request) -> dict:
        """Self-healing loop on a simulated window: diagnose -> assess -> decide -> execute
        (retrain + promote if >= 0.5% better) -> report. Returns the incident record."""
        if body.scenario != "none" and body.scenario not in SCENARIOS:
            raise HTTPException(status_code=422, detail=f"scenario must be none or {SCENARIOS}")
        agent: Sentinel | None = request.app.state.agent
        if agent is None:
            raise HTTPException(status_code=503, detail="agent not available")
        window = drift_service(request).window(body.scenario, body.n_rows, body.seed)
        with request.app.state.agent_lock:
            incident = agent.run(window, scenario=body.scenario)
        m.AGENT_ACTIONS.labels(action=incident["action"]).inc()
        m.DRIFT_SEVERITY.set(incident["severity"]["score"])
        if incident["model_version_after"] != incident["model_version_before"]:
            m.PROMOTIONS.inc()
            if str(incident["model_version_after"]).isdigit():
                m.MODEL_VERSION.set(int(incident["model_version_after"]))
        return incident

    @app.get("/incidents")
    def incidents(last_n: int = Query(20, ge=1, le=200)) -> list[dict]:
        """Most recent agent incident reports (newest last)."""
        return read_incidents(s.incident_log_path, last_n)

    return app


app = create_app()
