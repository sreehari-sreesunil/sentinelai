"""API: loads the champion by alias, /predict returns a probability, bad input is a 422,
with no champion the API still starts but reports 503, every prediction lands in the JSONL
log, and a champion promotion is picked up without a restart."""

import json
import time

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient
from xgboost import XGBClassifier

from sentinel.config import Settings
from sentinel.data.split import FEATURES
from sentinel.models.registry import assign_first_champion_or_challenger, setup_mlflow
from sentinel.serving.api import create_app


def make_settings(tmp_path) -> Settings:
    return Settings(
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        mlflow_experiment="test-exp",
        registered_model="test-fraud",
        prediction_log_path=tmp_path / "logs" / "predictions.jsonl",
        reload_interval_s=0.2,  # fast reload so the promotion test takes < 1 s
    )


def register_tiny_model(s: Settings, seed: int = 0) -> str:
    """Train a 5-tree XGBoost on random data and register it: first call -> v1 champion,
    later calls -> challenger. Returns the version number."""
    setup_mlflow(s)
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    y = (X["V1"] > 0).astype(int)
    model = XGBClassifier(n_estimators=5, max_depth=2).fit(X, y)
    with mlflow.start_run():
        info = mlflow.xgboost.log_model(model, name="model", registered_model_name=s.registered_model)
    version = str(info.registered_model_version)
    assign_first_champion_or_challenger(s.registered_model, version)
    return version


def sample_tx() -> dict:
    return {name: 0.1 for name in FEATURES}


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def client(settings):
    register_tiny_model(settings)
    with TestClient(create_app(settings)) as c:  # `with` runs the lifespan (model load)
        yield c


def test_health_reports_champion_version(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_name": "test-fraud", "model_version": "1"}


def test_predict_returns_probability(client):
    r = client.post("/predict", json=sample_tx())
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["is_fraud"] == (body["fraud_probability"] >= 0.5)
    assert body["model_version"] == "1"
    assert len(body["request_id"]) == 32


def test_bad_payload_is_422(client):
    missing = sample_tx()
    del missing["Amount"]
    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict", json={**sample_tx(), "extra": 1.0}).status_code == 422
    assert client.post("/predict", json={**sample_tx(), "V1": "abc"}).status_code == 422


def test_no_champion_starts_but_503(tmp_path):
    s = make_settings(tmp_path)
    setup_mlflow(s)  # empty registry
    with TestClient(create_app(s)) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=sample_tx()).status_code == 503


def test_prediction_is_logged_as_jsonl(client, settings):
    body = client.post("/predict", json=sample_tx()).json()
    client.post("/predict", json=sample_tx())
    lines = settings.prediction_log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["request_id"] == body["request_id"]  # log line <-> API response join key
    assert first["model_version"] == "1"
    assert first["features"] == sample_tx()
    assert first["fraud_probability"] == body["fraud_probability"]
    assert first["latency_ms"] > 0


def test_hot_reload_picks_up_new_champion(client, settings):
    assert client.get("/health").json()["model_version"] == "1"
    v2 = register_tiny_model(settings, seed=1)  # lands as challenger
    MlflowClient().set_registered_model_alias(settings.registered_model, "champion", v2)

    deadline = time.time() + 10
    while client.get("/health").json()["model_version"] != v2 and time.time() < deadline:
        time.sleep(0.1)
    assert client.get("/health").json()["model_version"] == "2"
    assert client.post("/predict", json=sample_tx()).json()["model_version"] == "2"
