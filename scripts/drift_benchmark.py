
"""Drift engine benchmark on the real data and the real champion model.

Reference = recent known-good traffic: the first 25,000 holdout rows by time (same as the
Railway bundle). Current = the LATER holdout rows, cut into 10,000-row windows.
`--reference train` uses the full train set instead (shows why that raises false alarms):
  1) clean windows  -> how often does the engine cry wolf? (false alarms)
  2) each of the 5 injected scenarios on the first window -> which detectors fire?
Also: the KS effect-size gate (feature flags with vs without it), fit and evaluate time.

Run:  python scripts/drift_benchmark.py
"""

import argparse
import time

import pandas as pd

from sentinel.config import get_settings
from sentinel.data.split import FEATURES, TARGET
from sentinel.drift.engine import DriftEngine
from sentinel.drift.injector import SCENARIOS, DriftInjector

# Each incoming batch contains 10,000 credit-card transactions.
# The engine evaluates each batch separately against the historical reference.
WINDOW = 10_000


def run(ref: pd.DataFrame, cur: pd.DataFrame, predict, baseline_roc_auc: float) -> None:
    """
    Benchmark the drift engine using historical and holdout transactions.

    ref:
        Historical training data. This is the normal behaviour (reference)
        against which future transactions are compared.

    cur:
        Holdout data. Represents incoming transactions that the engine
        needs to monitor.

    predict:
        Function that takes transaction features and returns fraud probabilities.

    baseline_roc_auc:
        Expected ROC-AUC of the model under normal conditions.
    """

    # Get fraud probabilities for historical transactions.
    # These are used to warm up ADWIN with a normal prediction stream.
    ref_probs = predict(ref)

    # Measure how long it takes to initialise the drift engine.
    t0 = time.perf_counter()

    # Build the engine using historical data.
    # This prepares PSI reference distributions, fits Isolation Forest,
    # initialises ADWIN, and creates the performance tracker.
    engine = DriftEngine.from_reference(ref, ref_probs=ref_probs, baseline_roc_auc=baseline_roc_auc)

    # Print the total time taken to prepare the engine.
    print(f"engine fit on {len(ref):,} reference rows: {time.perf_counter() - t0:.2f} s\n")

    # TEST 1: CLEAN HOLDOUT DATA (no artificial drift injected)
    # Purpose: Find out whether the engine raises alerts even when
    # transactions come from the normal holdout distribution.
    # These incorrect alerts are called false alarms.

    print("CLEAN holdout windows (no injection)")

    # alarms = number of windows classified as medium, high, or critical.
    # times = stores the evaluation time for each window.
    alarms, times = 0, []

    # Move through the holdout dataset in chunks of 10,000 rows.
    # Example: rows 0-9999, 10000-19999, etc.
    for i in range(0, len(cur) - WINDOW + 1, WINDOW):

        # Extract the current 10,000 transactions.
        w = cur.iloc[i:i + WINDOW]

        # Evaluate this window:
        # 1. w contains transaction features.
        # 2. predict(w) contains the model's fraud probabilities.
        # 3. w[TARGET] contains the actual fraud labels.
        #
        # Actual labels allow the performance tracker to measure
        # how well the model is detecting fraud.
        r = engine.evaluate(w, predict(w), w[TARGET])

        # Store the time taken by the engine to evaluate this window.
        times.append(r.elapsed_ms)

        # Count how many features would be flagged by KS if we used
        # only its p-value (< 0.01), without the effect-size condition.
        #
        # This helps us see whether tiny distribution changes are
        # generating unnecessary statistical warnings.
        ungated = sum(f.ks_pvalue < engine.ks_alpha for f in r.features)

        # Count this window as a false alarm if severity is medium
        # or higher. This benchmark treats clean holdout windows
        # as normal, so these alerts are considered false alarms.
        alarms += r.severity.level in {"medium", "high", "critical"}

        # Get the performance monitoring result for this window.
        perf = r.performance

        # Print the results for this window:
        # drifted       = features flagged by PSI or KS.
        # ungated       = KS flags using only the p-value.
        # gated         = KS flags using both p-value and effect size.
        # IF x          = current anomaly rate / expected anomaly rate.
        # ADWIN         = whether ADWIN detected a prediction-stream change.
        # perf.status   = model performance monitoring status.
        # auc           = actual ROC-AUC measured on this window.
        # severity      = final combined severity score and level.
        print(f"  rows {i:>6}-{i + WINDOW:<6} drifted={r.drifted_features} "
              f"KS p<0.01 ungated={ungated:>2} gated={sum(f.ks_drift for f in r.features)} "
              f"IF x{r.multivariate.rate_ratio:.2f} ADWIN={r.prediction_change} "
              f"perf={perf.status} auc={perf.roc_auc and round(perf.roc_auc, 4)} "
              f"-> {r.severity.level} ({r.severity.score})")

    # Summarise the clean-data test.
    # A low false-alarm count means the engine is not constantly
    # reporting drift when the data is behaving normally.
    #
    # Mean evaluation time tells us the average time needed to
    # process one 10,000-transaction window.
    print(f"  false alarms (>= medium): {alarms}/{len(times)} windows; "
          f"evaluate time mean {sum(times) / len(times):.0f} ms\n")

    # TEST 2: INJECTED DRIFT SCENARIOS
    # Purpose: Deliberately modify normal transactions and check
    # whether the expected detectors identify those changes.
    #
    # Unlike Test 1, these transactions are intentionally modified.

    print("INJECTED scenarios (first holdout window)")

    # Take only the first 10,000 transactions from the holdout.
    # Every injected scenario starts with this same original window.
    w = cur.iloc[:WINDOW]

    # Run through all five artificial drift scenarios.
    for s in SCENARIOS:

        # Create a modified copy of the original window.
        # Examples:
        # covariate_shift     -> transaction feature values move.
        # scale_change        -> feature spread increases.
        # feature_corruption  -> a feature gets incorrect values.
        # prior_shift         -> fraud percentage changes.
        # concept_drift       -> feature/label relationship changes.
        d = DriftInjector().inject(w, s)

        # Reset ADWIN's prediction history before each scenario.
        # Otherwise, a previous scenario could influence the next one.
        # Warm-up with historical probabilities so ADWIN starts
        # from a representation of normal model behaviour.
        engine.warm_up(ref_probs)  # fresh prediction stream per scenario

        # Evaluate the artificially modified transactions.
        # The model generates new fraud probabilities for the modified data.
        # Actual labels are also supplied for performance evaluation.
        r = engine.evaluate(d, predict(d), d[TARGET])

        # Build a list containing only the detectors that raised an alert.
        #
        # PSI/KS:
        # At least one individual feature was flagged.
        #
        # IsolationForest:
        # The proportion of unusual transaction patterns exceeded
        # the configured anomaly-rate threshold.
        #
        # ADWIN:
        # The prediction stream changed significantly.
        #
        # Performance:
        # Actual model performance was marked as degraded.
        fired = [name for name, hit in [
            ("PSI/KS", bool(r.drifted_features)), ("IsolationForest", r.multivariate.drifted),
            ("ADWIN", r.prediction_change),
            ("Performance", r.performance is not None and r.performance.degraded)] if hit]

        # Print the scenario name, detectors that fired, affected features,
        # and the final combined severity.
        #
        # This helps verify whether each detector catches the type
        # of drift it was designed to detect.
        print(f"  {s:<19} fired={fired} features={r.drifted_features} "
              f"-> {r.severity.level} ({r.severity.score})")


def main() -> None:
    """
    Load the real champion model and datasets, then start the benchmark.

    MLflow is imported here rather than at the top of the file.
    This keeps the run() function importable without requiring
    an MLflow model registry connection.
    """

    import mlflow  # only needed here; keeps run() importable without a registry

    # Load application configuration.
    # This provides paths and MLflow connection settings.
    s = get_settings()

    # Tell MLflow where the model registry and tracking data are stored.
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)

    # Load the model currently assigned the "champion" alias.
    # This ensures the benchmark uses the model selected for production,
    # rather than an arbitrary model version.
    model = mlflow.xgboost.load_model(f"models:/{s.registered_model}@champion")

    # Load the historical training dataset.
    # This is the reference distribution used by the drift detectors.
    ref = pd.read_parquet(s.processed_dir / "train.parquet")

    # Load the holdout dataset.
    # This represents unseen transactions used to test the engine.
    cur = pd.read_parquet(s.processed_dir / "holdout.parquet")

    # Default ("recent"): reference = first 25k holdout rows, current = the later rows.
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", choices=["recent", "train"], default="recent")
    if ap.parse_args().reference == "recent":
        ref, cur = cur.iloc[:25_000], cur.iloc[25_000:].reset_index(drop=True)

    # Pass the datasets and prediction function to the benchmark.
    #
    # lambda df:
    #   1. Select only the model's input features.
    #   2. Run predict_proba() to get probabilities for both classes.
    #   3. [:, 1] selects the probability of class 1 (fraud).
    #
    # baseline_roc_auc=0.9830 is the expected ROC-AUC used
    # by the performance tracker to assess model degradation.
    run(ref, cur, lambda df: model.predict_proba(df[FEATURES])[:, 1], baseline_roc_auc=0.9830)


# Python executes main() only when this file is run directly.
# Importing this file from another Python module will not automatically
# start the benchmark.
if __name__ == "__main__":
    main()
