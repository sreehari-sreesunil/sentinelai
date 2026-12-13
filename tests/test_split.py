"""Split: no time overlap, correct sizes, schema check. Uses a tiny fake frame (CI has no CSV)."""

import numpy as np
import pandas as pd
import pytest

from sentinel.data.split import FEATURES, TARGET, load_raw, time_split


def fake_frame(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df["Time"] = rng.permutation(n).astype(float)  # shuffled on purpose
    df[TARGET] = (rng.random(n) < 0.1).astype(int)
    return df


def test_holdout_is_strictly_later_than_train():
    train, holdout = time_split(fake_frame(), 0.2)
    assert len(train) == 80 and len(holdout) == 20
    assert train["Time"].max() < holdout["Time"].min()  # no future leaks into training


def test_bad_fraction_rejected():
    with pytest.raises(ValueError):
        time_split(fake_frame(), 1.5)


def test_load_raw_rejects_wrong_schema(tmp_path):
    bad = tmp_path / "bad.csv"
    fake_frame().drop(columns=["Amount"]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="Amount"):
        load_raw(bad)
