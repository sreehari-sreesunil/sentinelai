"""Config: defaults are sane and env vars override them."""

from sentinel.config import Settings


def test_defaults():
    s = Settings()
    assert s.raw_csv.name == "creditcard.csv"
    assert 0 < s.holdout_fraction < 1
    assert s.mlflow_tracking_uri.startswith("sqlite:///")


def test_env_override(monkeypatch):
    monkeypatch.setenv("SENTINEL_HOLDOUT_FRACTION", "0.3")
    monkeypatch.setenv("SENTINEL_MLFLOW_TRACKING_URI", "http://mlflow:5000")
    s = Settings()
    assert s.holdout_fraction == 0.3  # string "0.3" was validated into a float
    assert s.mlflow_tracking_uri == "http://mlflow:5000"
