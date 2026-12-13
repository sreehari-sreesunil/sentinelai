"""Train the XGBoost fraud classifier and score it on the fixed holdout.

Run:  python -m sentinel.models.train_xgb
"""

import time

import mlflow
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from sentinel.config import get_settings
from sentinel.data.split import FEATURES, TARGET, time_split
from sentinel.models.registry import assign_first_champion_or_challenger, file_md5, setup_mlflow

# Sensible, conservative defaults. Session 07's retrainer searches around these.
PARAMS = {
    "n_estimators": 2000,  # upper bound; early stopping picks the real number
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "tree_method": "hist",
    "eval_metric": "aucpr",  # PR-AUC: the metric that cares about the rare class
    "early_stopping_rounds": 50,
    "n_jobs": -1,
}
VALID_FRACTION = 0.15  # last 15% of TRAIN (by time) is used only for early stopping


def train(train_df: pd.DataFrame, seed: int, params: dict | None = None) -> XGBClassifier:
    """Fit on the earlier part of train; stop when PR-AUC on the later part stops improving."""
    fit_df, valid_df = time_split(train_df, VALID_FRACTION)
    model = XGBClassifier(**(params or PARAMS), random_state=seed)
    model.fit(
        fit_df[FEATURES], fit_df[TARGET],
        eval_set=[(valid_df[FEATURES], valid_df[TARGET])],
        verbose=False,
    )
    return model


def evaluate(model: XGBClassifier, df: pd.DataFrame, threshold: float = 0.5) -> dict[str, float]:
    """Ranking metrics (threshold-free) plus precision/recall at one decision threshold."""
    proba = model.predict_proba(df[FEATURES])[:, 1] #[:, 1] mean? predict_proba() returns two probabilities Column 0: Probability of legitimate, Probability of fraud.
    pred = (proba >= threshold).astype(int)
    y = df[TARGET]
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "precision_at_0.5": precision_score(y, pred, zero_division=0),
        "recall_at_0.5": recall_score(y, pred, zero_division=0),
    }


def main() -> None:
    s = get_settings()
    train_path, holdout_path = s.processed_dir / "train.parquet", s.processed_dir / "holdout.parquet"
    train_df, holdout_df = pd.read_parquet(train_path), pd.read_parquet(holdout_path)

    setup_mlflow(s)
    with mlflow.start_run(run_name="xgb-baseline") as run:
        t0 = time.perf_counter()
        model = train(train_df, seed=s.seed)
        train_seconds = time.perf_counter() - t0
        metrics = evaluate(model, holdout_df)

        # What went in: hyper-parameters + exactly which data
        mlflow.log_params({**PARAMS, "seed": s.seed, "valid_fraction": VALID_FRACTION})
        mlflow.set_tags({
            "model_type": "xgboost",
            "train_rows": len(train_df),
            "holdout_rows": len(holdout_df),
            "holdout_md5": file_md5(holdout_path),
        })
        # What came out: holdout metrics + cost
        mlflow.log_metrics({
            **{f"holdout_{k}": v for k, v in metrics.items()},
            "best_iteration": model.best_iteration,
            "train_seconds": train_seconds,
        })
        # The model itself, with an input example so MLflow records the column schema
        info = mlflow.xgboost.log_model(
            model,
            name="model",
            input_example=holdout_df[FEATURES].head(5),
            registered_model_name=s.registered_model,
        )

    version = str(info.registered_model_version)
    alias = assign_first_champion_or_challenger(s.registered_model, version)

    print(f"run_id={run.info.run_id}  best_iteration={model.best_iteration}  "
          f"train_seconds={train_seconds:.1f}")
    for k, v in metrics.items():
        print(f"holdout {k:18s} {v:.4f}")
    print(f"registered {s.registered_model} v{version} -> alias '{alias}'")


if __name__ == "__main__":
    main()
