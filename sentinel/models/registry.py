"""MLflow helpers: where runs go, and which registered version holds which alias.

Aliases (D11): `champion` = the version the API serves; `challenger` = a new candidate
waiting for comparison; `rollback` (Session 07) = the previous champion.
"""

import hashlib
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from sentinel.config import ROOT, Settings

CHAMPION = "champion"
CHALLENGER = "challenger"


def setup_mlflow(s: Settings) -> None:
    """Point MLflow at our tracking store and make sure the experiment exists."""
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    if mlflow.get_experiment_by_name(s.mlflow_experiment) is None:
        # Local SQLite: keep artifacts in a fixed repo folder, not wherever you ran the command.
        # Remote server (Compose/Railway): let the server decide.
        location = (
            (ROOT / "mlartifacts").as_uri() if s.mlflow_tracking_uri.startswith("sqlite") else None
        )
        mlflow.create_experiment(s.mlflow_experiment, artifact_location=location)
    mlflow.set_experiment(s.mlflow_experiment)


def file_md5(path: Path) -> str:
    """Fingerprint of a data file, logged with each run to prove both models used the same holdout."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def current_alias_version(name: str, alias: str) -> str | None:
    """Version number holding `alias`, or None if the alias (or the model) does not exist yet."""
    try:
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def assign_first_champion_or_challenger(name: str, version: str) -> str:
    """No champion yet -> this version becomes champion (bootstrap).
    A champion exists -> this version becomes challenger; Session 07 decides promotion (D12).
    """
    alias = CHAMPION if current_alias_version(name, CHAMPION) is None else CHALLENGER
    MlflowClient().set_registered_model_alias(name, alias, version)
    return alias
