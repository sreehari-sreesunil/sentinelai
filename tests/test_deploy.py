"""Railway mode: the API serves a model FILE (no MLflow server) and the drift endpoints work."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from sentinel.config import Settings
from sentinel.data.split import FEATURES, TARGET
from sentinel.serving.api import create_app


@pytest.fixture
def client(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(6000, len(FEATURES))), columns=FEATURES)
    df[TARGET] = (df["V14"] < -2).astype(int)           # ~2% "fraud", learnable
    model = XGBClassifier(n_estimators=10, max_depth=3).fit(df[FEATURES], df[TARGET])
    d = tmp_path / "deploy"
    d.mkdir()
    model.save_model(d / "champion.ubj")
    (d / "model_meta.json").write_text(json.dumps({"version": "7", "holdout_roc_auc": 0.99}))
    df.iloc[:4000].to_parquet(d / "reference.parquet")
    df.iloc[4000:].to_parquet(d / "demo_window.parquet")
    s = Settings(model_source="file", deploy_dir=d,
                 prediction_log_path=tmp_path / "logs" / "p.jsonl")
    with TestClient(create_app(s)) as c:
        yield c


def test_file_mode_serves_the_exported_model(client):
    assert client.get("/health").json()["model_version"] == "7"
    r = client.post("/predict", json={f: 0.0 for f in FEATURES})
    assert r.status_code == 200 and r.json()["model_version"] == "7"


def test_drift_simulate_detects_covariate_shift(client):
    clean = client.post("/drift/simulate", json={"scenario": "none", "n_rows": 2000}).json()
    shifted = client.post("/drift/simulate", json={"scenario": "covariate_shift",
                                                   "n_rows": 2000}).json()
    assert clean["severity"]["level"] == "none"
    assert "V14" in shifted["drifted_features"] and shifted["severity"]["level"] != "none"


def test_drift_report_reads_the_prediction_log(client):
    assert client.get("/drift/report?last_n=100").json()["status"] in {"no_predictions",
                                                                     "not_enough_predictions"}
    rng = np.random.default_rng(1)
    for row in rng.normal(size=(60, len(FEATURES))):
        client.post("/predict", json=dict(zip(FEATURES, row.tolist(), strict=True)))
    r = client.get("/drift/report?last_n=100").json()
    assert r["status"] == "ok" and r["n_rows"] == 60


def test_unknown_scenario_is_422(client):
    assert client.post("/drift/simulate", json={"scenario": "bogus"}).status_code == 422


def test_agent_run_writes_an_incident(client):
    r = client.post("/agent/run", json={"scenario": "feature_corruption", "n_rows": 2000})
    incident = r.json()
    assert r.status_code == 200
    assert incident["action"] == "data_quality_incident"
    assert client.get("/incidents").json()[-1]["incident_id"] == incident["incident_id"]
    assert "sentinel_agent_actions_total" in client.get("/metrics/").text


def test_dashboard_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/agent/run" in r.text   # the page drives the agent endpoint


def test_mcp_tools_listed_and_callable_from_the_api(client, monkeypatch):
    from sentinel import mcp_server
    monkeypatch.setattr(mcp_server, "_call", lambda path, body=None, timeout=60: {"path": path})
    names = {t["name"] for t in client.get("/mcp-tools").json()}
    assert {"model_health", "run_agent", "list_incidents"} <= names
    r = client.post("/mcp-call", json={"tool": "model_health", "arguments": {}}).json()
    assert r["result"] == {"path": "/health"}
