"""Central settings for SentinelAI.

One Settings object, read once. Every value has a safe default for the laptop and can be
overridden by an environment variable with the SENTINEL_ prefix (or a line in .env).
Example: SENTINEL_MLFLOW_TRACKING_URI=http://mlflow:5000 inside Docker Compose.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = two levels up from this file (sentinel/config.py -> sentinelai/)
ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SENTINEL_", env_file=".env", extra="ignore")

    # Data
    raw_csv: Path = ROOT / "data" / "raw" / "creditcard.csv"
    processed_dir: Path = ROOT / "data" / "processed"
    holdout_fraction: float = 0.2  # one shared holdout for every champion/challenger compare
    seed: int = 42

    # MLflow
    mlflow_tracking_uri: str = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow_experiment: str = "fraud-xgboost"
    registered_model: str = "fraud-xgboost"

    # Serving (Session 02)
    fraud_threshold: float = 0.5  # probability >= threshold -> is_fraud=True
    prediction_log_path: Path = ROOT / "logs" / "predictions.jsonl"  # API -> drift worker (D3)
    reload_interval_s: float = 30.0  # how often the API asks the registry "new champion?" (D11)

    # Deploy (Railway): "registry" = load the champion from MLflow (laptop, Compose);
    # "file" = load the champion exported into deploy/ (one container, no MLflow server).
    model_source: str = "registry"
    incident_log_path: Path = ROOT / "logs" / "incidents.jsonl"   # agent reports, one per line

    # LLM explanations (Gemini or Groq). No key -> template text; the policy decides either way.
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    groq_timeout_s: float = 25.0  # also used for Gemini
    # Gemini (free tier, OpenAI-compatible endpoint). If set, it is used instead of Groq.
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash-lite"  # fast, free tier; override SENTINEL_GEMINI_MODEL
    deploy_dir: Path = ROOT / "deploy"


@lru_cache
def get_settings() -> Settings:
    """Return the one shared Settings instance (cached, so env is read once)."""
    return Settings()
