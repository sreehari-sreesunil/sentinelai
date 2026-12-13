"""Registry: first version becomes champion, the next becomes challenger, and
the champion loads back by alias. Uses a throwaway SQLite store in tmp_path."""

import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression

from sentinel.config import Settings
from sentinel.models.registry import (
    CHALLENGER,
    CHAMPION,
    assign_first_champion_or_challenger,
    current_alias_version,
    setup_mlflow,
)


def test_bootstrap_champion_then_challenger(tmp_path):
    s = Settings(
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        mlflow_experiment="test-exp",
        registered_model="test-model",
    )
    setup_mlflow(s)
    X, y = np.random.default_rng(0).normal(size=(20, 2)), np.array([0, 1] * 10)
    model = LogisticRegression().fit(X, y)

    aliases = []
    for _ in range(2):
        with mlflow.start_run():
            info = mlflow.sklearn.log_model(model, name="model", registered_model_name="test-model")
        aliases.append(assign_first_champion_or_challenger("test-model", str(info.registered_model_version)))

    assert aliases == [CHAMPION, CHALLENGER]
    assert current_alias_version("test-model", CHAMPION) == "1"
    loaded = mlflow.pyfunc.load_model("models:/test-model@champion")
    assert loaded.predict(X).shape == (20,)
