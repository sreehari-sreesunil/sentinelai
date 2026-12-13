"""Load creditcard.csv and make one fixed, time-based train/holdout split.

Why time-based: in production the model always predicts the FUTURE. So we train on the
earlier transactions and test on the later ones. A random split would let the model "see"
transactions from the same minutes as the test rows, which flatters the score.

Run:  python -m sentinel.data.split
"""

from pathlib import Path

import pandas as pd

from sentinel.config import get_settings

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"


def load_raw(path: Path) -> pd.DataFrame:
    """Read the CSV and fail loudly if the schema is not what the model expects."""
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError(f"{path} has missing values")
    # All features as float64: the API will receive JSON numbers, and MLflow's input schema
    # would otherwise record `Time` as an integer column and reject 12.5 at serving time.
    df[FEATURES] = df[FEATURES].astype("float64")
    return df


def time_split(df: pd.DataFrame, holdout_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort by Time; the last `holdout_fraction` of rows becomes the holdout."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1")
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    cut = int(len(df) * (1 - holdout_fraction))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def summary(name: str, df: pd.DataFrame) -> str:
    frauds = int(df[TARGET].sum())
    return (
        f"{name:8s} rows={len(df):>7,}  frauds={frauds:>4}  fraud_rate={frauds / len(df):.4%}  "
        f"time={df['Time'].min():.0f}..{df['Time'].max():.0f}s"
    )


def main() -> None:
    s = get_settings()
    df = load_raw(s.raw_csv)
    train, holdout = time_split(df, s.holdout_fraction)

    s.processed_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(s.processed_dir / "train.parquet", index=False)
    holdout.to_parquet(s.processed_dir / "holdout.parquet", index=False)

    print(summary("all", df))
    print(summary("train", train))
    print(summary("holdout", holdout))
    print(f"wrote {s.processed_dir}")


if __name__ == "__main__":
    main()
