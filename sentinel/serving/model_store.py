"""Holds the champion model in memory and knows which registry version it is.

Flow: ask the registry "which version has alias `champion`?" -> load THAT version number.
Loading by number (not by alias) means the version we report is guaranteed to be the
model we loaded, even if someone moves the alias between the two calls.
"""

import logging
from dataclasses import dataclass

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from xgboost import XGBClassifier

from sentinel.data.split import FEATURES
from sentinel.models.registry import CHAMPION

log = logging.getLogger(__name__)

# What the registry answers when the model or the alias does not exist yet. SQLite store and
# the HTTP server differ for "model exists, alias doesn't", so accept both.
NOT_FOUND_CODES = {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}


@dataclass(frozen=True)
class LoadedModel:
    version: str
    model: XGBClassifier


class ChampionStore:
    def __init__(self, model_name: str, alias: str = CHAMPION):
        self.model_name = model_name
        self.alias = alias
        self._current: LoadedModel | None = None

    @property
    def version(self) -> str | None:
        return self._current.version if self._current else None

    def alias_version(self) -> str | None:
        """Version the registry currently points the alias at (None if no champion yet).

        Only "model/alias not found" means "no champion". Anything else (server down, 403
        from a wrong Host header) is re-raised, so it gets logged instead of looking like
        an empty registry.
        """
        try:
            mv = MlflowClient().get_model_version_by_alias(self.model_name, self.alias)
            return str(mv.version)
        except MlflowException as e:
            if e.error_code in NOT_FOUND_CODES:
                return None
            raise

    def refresh(self) -> bool:
        """Load the alias's version if it differs from what we hold. Returns True if it changed."""
        target = self.alias_version()
        if target is None or target == self.version:
            return False
        # xgboost flavor, not pyfunc: pyfunc.predict returns 0/1 labels, we need probabilities
        model = mlflow.xgboost.load_model(f"models:/{self.model_name}/{target}")
        old = self.version
        self._current = LoadedModel(version=target, model=model)  # one assignment = atomic swap
        log.info("loaded %s v%s (was v%s)", self.model_name, target, old)
        return True

    def predict_proba(self, rows: pd.DataFrame) -> tuple[list[float], str]:
        """Fraud probability for each row, plus the version that produced it."""
        current = self._current  # read once, so a swap mid-request can't mix two models
        if current is None:
            raise RuntimeError("no champion model loaded")
        proba = current.model.predict_proba(rows[FEATURES])[:, 1]
        return proba.tolist(), current.version
