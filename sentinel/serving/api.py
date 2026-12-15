"""FastAPI app: /health and /predict for the fraud champion.

Run locally:  uvicorn sentinel.serving.api:app --port 8000
"""

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response

from sentinel.config import Settings, get_settings
from sentinel.serving.model_store import ChampionStore
from sentinel.serving.prediction_log import PredictionLogger
from sentinel.serving.schemas import HealthResponse, PredictResponse, Transaction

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


def create_app(settings: Settings | None = None) -> FastAPI:
    """App factory: tests pass their own Settings; production uses the env-based defaults."""
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once at startup (before the first request) and once at shutdown (after `yield`).
        mlflow.set_tracking_uri(s.mlflow_tracking_uri)
        store = ChampionStore(s.registered_model)
        try:
            store.refresh()
        except Exception:  # registry down -> start anyway; /health says no_model
            log.exception("could not load champion at startup")
        app.state.store = store
        app.state.pred_log = PredictionLogger(s.prediction_log_path)
        reloader = asyncio.create_task(reload_loop(store, s.reload_interval_s))
        yield
        reloader.cancel()  # shutdown: stop the background loop cleanly

    app = FastAPI(title="SentinelAI", version="0.1.0", lifespan=lifespan)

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
        return resp

    return app


app = create_app()
