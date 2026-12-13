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


@lru_cache
def get_settings() -> Settings:
    """Return the one shared Settings instance (cached, so env is read once)."""
    return Settings()
