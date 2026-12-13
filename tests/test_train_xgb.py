"""Training runs end to end on a tiny fake dataset and returns metrics in [0, 1]."""

import numpy as np
import pandas as pd

from sentinel.data.split import FEATURES, TARGET
from sentinel.models.train_xgb import PARAMS, evaluate, train


def fake_frame(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df["Time"] = np.arange(n, dtype=float)
    df[TARGET] = (df["V1"] + rng.normal(scale=0.5, size=n) > 1.5).astype(int)  # learnable signal
    return df


def test_train_and_evaluate():
    df = fake_frame()
    small = {**PARAMS, "n_estimators": 50, "early_stopping_rounds": 10}
    model = train(df.iloc[:500], seed=0, params=small)
    m = evaluate(model, df.iloc[500:])
    assert set(m) == {"roc_auc", "pr_auc", "precision_at_0.5", "recall_at_0.5"}
    assert all(0.0 <= v <= 1.0 for v in m.values())
    assert m["roc_auc"] > 0.8  # it actually learned the V1 signal
