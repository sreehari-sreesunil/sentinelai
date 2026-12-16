"""Retrain a challenger on recent labelled data and compare it with the champion.

Train set = train sample (what the champion learned from) + the OLDER 70% of the drifted window.
Eval set  = the NEWER 30% of the window: the data the model must handle from now on. Both
models are scored on exactly this slice (one shared holdout, D12).
Promote only if challenger ROC-AUC >= champion ROC-AUC * 1.005 (>= 0.5% relative gain).
"""

import time

import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from sentinel.data.split import FEATURES, TARGET, time_split
from sentinel.models.train_xgb import PARAMS, train

MIN_GAIN = 0.005
RETRAIN_PARAMS = {**PARAMS, "n_estimators": 500}   # fast enough for a live demo (~seconds)


def retrain_and_compare(reference: pd.DataFrame, window: pd.DataFrame, champion_predict,
                        seed: int = 42) -> dict:
    recent_train, recent_eval = time_split(window, 0.3)
    if recent_eval[TARGET].nunique() < 2:
        return {"status": "skipped", "reason": "eval slice has a single class"}
    t0 = time.perf_counter()
    train_df = pd.concat([reference, recent_train], ignore_index=True)
    challenger: XGBClassifier = train(train_df, seed=seed, params=RETRAIN_PARAMS)
    y = recent_eval[TARGET]
    champ_auc = float(roc_auc_score(y, champion_predict(recent_eval)))
    chall_auc = float(roc_auc_score(y, challenger.predict_proba(recent_eval[FEATURES])[:, 1]))
    gain = (chall_auc - champ_auc) / champ_auc
    return {
        "status": "done",
        "model": challenger,
        "champion_roc_auc": round(champ_auc, 4),
        "challenger_roc_auc": round(chall_auc, 4),
        "relative_gain": round(gain, 4),
        "promote": gain >= MIN_GAIN,
        "train_rows": len(train_df),
        "eval_rows": len(recent_eval),
        "eval_frauds": int(y.sum()),
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
