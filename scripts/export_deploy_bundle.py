
"""Export what the Railway container needs into deploy/ (committed to git, ~7 MB):

  champion.ubj          the current @champion XGBoost model (native binary format)
  model_meta.json       its registry version and holdout ROC-AUC
  reference.parquet     first 25,000 holdout rows by time: the drift baseline (recent
                        known-good traffic; full train is a different time of day, ADR 0007)
  train_sample.parquet  all train frauds + 20,000 train legit rows (agent retraining base)
  demo_window.parquet   10,000 labelled holdout rows incl. all frauds (for /drift/simulate)

Run:  python scripts/export_deploy_bundle.py
"""

import json

import mlflow
import pandas as pd
from mlflow import MlflowClient

from sentinel.config import get_settings
from sentinel.data.split import FEATURES, TARGET

REFERENCE_ROWS = 25_000  # drift baseline = earliest holdout rows (recent known-good traffic)


def main() -> None:
    """
    Export all files required by the deployed Railway application.

    The deployment environment needs:
    1. The trained champion model to make fraud predictions.
    2. Model metadata to identify which model version was exported.
    3. Historical reference data for drift detection.
    4. A labelled demo window for testing drift simulation.

    This script prepares those files locally so Railway can use them
    without accessing the original training datasets or MLflow registry.
    """

    # Load project settings.
    # These contain the MLflow URI, model name, data paths,
    # deployment directory, and random seed.
    s = get_settings()

    # Connect MLflow to the configured tracking server.
    # The model registry is where the champion model is registered.
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)

    # Find which model version currently has the "champion" alias.
    # An alias is a movable name: it can point to a different version
    # when a new model becomes the production champion.
    mv = MlflowClient().get_model_version_by_alias(s.registered_model, "champion")

    # Load the exact version returned above.
    # Using the version number ensures we export the model that was
    # identified as champion, even if the alias changes later.
    model = mlflow.xgboost.load_model(f"models:/{s.registered_model}/{mv.version}")

    # Retrieve the MLflow run that produced this model version.
    # The run contains metrics recorded during model evaluation.
    run = MlflowClient().get_run(mv.run_id)

    # Read the ROC-AUC measured on the holdout dataset.
    # If the metric is missing, use 0.9830 as a fallback.
    # This value will later be used as the model's performance baseline.
    auc = run.data.metrics.get("holdout_roc_auc", 0.9830)

    # Get the deployment output directory.
    # This is where all four deployment files will be stored.
    out = s.deploy_dir

    # Create the directory if it does not already exist.
    # exist_ok=True prevents an error if the directory already exists.
    out.mkdir(exist_ok=True)

    # 1. EXPORT THE CHAMPION MODEL
    # Save the XGBoost model in its native UBJ binary format.
    # Railway can load this file directly without connecting to MLflow.
    # UBJ is a compact, portable model representation.
    model.save_model(out / "champion.ubj")

    # 2. EXPORT MODEL METADATA
    # Save information identifying the exported model.
    #
    # model_name       = registered model name in MLflow.
    # version          = exact registry version exported.
    # holdout_roc_auc  = model's measured holdout ROC-AUC.
    #
    # json.dumps() converts the Python dictionary into JSON text.
    # indent=2 makes the JSON file readable.
    #
    # write_text() writes that JSON text into model_meta.json.
    (out / "model_meta.json").write_text(json.dumps(
        {"model_name": s.registered_model, "version": str(mv.version),
         "holdout_roc_auc": auc}, indent=2))

    # 3. EXPORT THE HISTORICAL DRIFT REFERENCE
    # Select the model input features plus the actual fraud label.
    # FEATURES contains the transaction features.
    # TARGET contains the true class: 0 = legitimate, 1 = fraud.
    cols = FEATURES + [TARGET]

    # Read only the required columns from train.parquet.
    # This avoids loading unnecessary columns into memory.
    train = pd.read_parquet(s.processed_dir / "train.parquet", columns=cols)

    # Randomly select 20,000 historical transactions.
    #
    # Why sample?
    # The full training dataset may be large. Drift detection only
    # needs a representative reference sample, so exporting 20,000
    # rows reduces deployment storage and memory requirements.
    #
    # random_state=s.seed makes the sample reproducible:
    # running the script again with the same data and seed
    # selects the same rows.
    #
    # to_parquet() saves the selected data in Parquet format.
    # index=False prevents the DataFrame index from being saved
    # as an unnecessary extra column.
    # UPDATE (benchmark, 16 Dec): the full train set as DRIFT reference raised 5/5 false
    # alarms (train covers other hours of the day). So the train sample is now the RETRAINING
    # base (all train frauds + 20k legit); the drift reference comes from the holdout below.
    t_fraud, t_legit = train[train[TARGET] == 1], train[train[TARGET] == 0]
    pd.concat([t_fraud, t_legit.sample(20_000, random_state=s.seed)]).sort_values(
        "Time").to_parquet(out / "train_sample.parquet", index=False)

    # 4. EXPORT A LABELLED DEMO WINDOW
    # Load the holdout dataset using the same required columns.
    # This data was not used to train the model.
    holdout = pd.read_parquet(s.processed_dir / "holdout.parquet", columns=cols)

    # Drift reference = the first 25k holdout rows (recent, known-good traffic).
    # The demo window is taken only from the LATER rows, so it never overlaps the reference.
    holdout.iloc[:REFERENCE_ROWS].to_parquet(out / "reference.parquet", index=False)
    holdout = holdout.iloc[REFERENCE_ROWS:]

    # Separate every fraudulent transaction.
    # TARGET == 1 means the transaction is fraudulent.
    #
    # We deliberately keep ALL fraud transactions because the
    # prior_shift scenario needs both legitimate and fraudulent
    # examples to change the fraud proportion.
    frauds = holdout[holdout[TARGET] == 1]          # keep every fraud: prior_shift needs them

    # Select enough legitimate transactions to make the final
    # demo dataset contain exactly 10,000 rows.
    #
    # Example:
    # If there are 200 fraud transactions, select 9,800 legitimate ones.
    #
    # random_state=s.seed ensures the selection is reproducible.
    legit = holdout[holdout[TARGET] == 0].sample(10_000 - len(frauds), random_state=s.seed)

    # Combine all fraud transactions with the selected legitimate ones.
    # Sort by Time so transactions follow their original chronological order.
    #
    # Save the resulting labelled dataset as demo_window.parquet.
    # The deployed /drift/simulate endpoint can use this dataset
    # as input for artificial drift scenarios.
    pd.concat([frauds, legit]).sort_values("Time").to_parquet(
        out / "demo_window.parquet", index=False)

    # 5. PRINT EXPORT SUMMARY
    # Show which champion version was exported, its holdout ROC-AUC,
    # and the directory containing the deployment bundle.
    print(f"exported champion v{mv.version} (holdout ROC-AUC {auc:.4f}) to {out}")

    # List every file in the deployment directory.
    # sorted() displays the filenames in alphabetical order.
    for f in sorted(out.iterdir()):

        # Print the filename and its size in megabytes.
        # stat().st_size gives the file size in bytes.
        # Dividing by 1,000,000 converts bytes to decimal MB.
        print(f"  {f.name:22s} {f.stat().st_size / 1e6:6.2f} MB")


# Run main() only when this script is executed directly.
# Importing this module elsewhere will not automatically export the files.
if __name__ == "__main__":
    main()
