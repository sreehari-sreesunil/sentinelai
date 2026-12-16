"""DriftInjector: make a drifted copy of a data window, on purpose, for demos and tests.

Five scenarios, each aimed at a different detector, so the demo shows every detector earn
its place:

  scenario            what changes                    who should catch it
  ------------------  ------------------------------  ------------------------------------
  covariate_shift     feature MEANS move              PSI, KS
  scale_change        feature SPREAD grows            KS, PSI (tails)
  feature_corruption  a feature gets stuck at 0       PSI, KS (broken upstream pipeline)
  prior_shift         many more frauds (fraud wave)   IsolationForest, ADWIN on predictions
  concept_drift       labels change, inputs don't     ONLY the performance tracker

Every scenario returns a NEW DataFrame (never edits the input) and is seeded, so the same
call gives the same rows every time.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from sentinel.data.split import TARGET

SCENARIOS = (
    "covariate_shift",
    "scale_change",
    "feature_corruption",
    "prior_shift",
    "concept_drift",
)

# V14, V17, V12, V10, V4 separate fraud from legit the most in this dataset, so moving them
# actually matters to the model. "Time" is never touched: it is a clock, not a feature.
DEFAULT_FEATURES = ("V14", "V17", "V12", "V10", "V4")


class DriftInjector:
    def __init__(self, seed: int = 42):
        self.seed = seed

    def inject(self, df: pd.DataFrame, scenario: str, **kwargs) -> pd.DataFrame:
        """Run one scenario by name, e.g. inject(df, "covariate_shift", magnitude=2.0)."""
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose one of {SCENARIOS}")
        return getattr(self, scenario)(df, **kwargs)

    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def covariate_shift(
        self, df: pd.DataFrame, features: Sequence[str] = DEFAULT_FEATURES, magnitude: float = 1.0
    ) -> pd.DataFrame:
        """Add `magnitude` standard deviations to each feature (the whole distribution slides)."""
        out = df.copy()
        for f in features:
            out[f] = out[f] + magnitude * out[f].std()
        return out

    def scale_change(
        self, df: pd.DataFrame, features: Sequence[str] = DEFAULT_FEATURES, factor: float = 2.0
    ) -> pd.DataFrame:
        """Stretch each feature around its mean: same centre, `factor` x wider spread."""
        out = df.copy()
        for f in features:
            mean = out[f].mean()
            out[f] = mean + factor * (out[f] - mean)
        return out

    def feature_corruption(
        self, df: pd.DataFrame, features: Sequence[str] = ("Amount",), fraction: float = 0.3,
        value: float = 0.0,
    ) -> pd.DataFrame:
        """Set `fraction` of rows to a constant (an upstream job filling a default)."""
        out = df.copy()
        rows = self._rng().random(len(out)) < fraction
        for f in features:
            out.loc[rows, f] = value
        return out

    def prior_shift(self, df: pd.DataFrame, fraud_rate: float = 0.10) -> pd.DataFrame:
        """Resample (same row count) so frauds make up `fraud_rate` of the window.

        Rows are real rows, only their mix changes: P(x | y) stays, P(y) jumps.
        """
        if not 0 < fraud_rate < 1:
            raise ValueError("fraud_rate must be between 0 and 1")
        fraud, legit = df[df[TARGET] == 1], df[df[TARGET] == 0]
        if fraud.empty:
            raise ValueError("prior_shift needs at least one fraud row in the window")
        n_fraud = round(len(df) * fraud_rate)
        rng = self._rng()
        picked = pd.concat([
            fraud.sample(n_fraud, replace=True, random_state=rng),
            legit.sample(len(df) - n_fraud, replace=len(legit) < len(df) - n_fraud,
                         random_state=rng),
        ])
        # shuffle, so the frauds are spread through the window like a real stream
        return picked.sample(frac=1.0, random_state=rng).reset_index(drop=True)

    def concept_drift(self, df: pd.DataFrame, fraction: float = 0.02,
                      feature: str = "Amount") -> pd.DataFrame:
        """Relabel the legit rows with the highest `feature` (top `fraction` of the window) as
        fraud: a NEW fraud pattern ("big-ticket fraud") the model never saw.

        Inputs are untouched, so every input-based detector stays quiet. Only comparing
        predictions with (late-arriving) labels reveals it. The pattern is learnable, so a
        model retrained on the new labels can recover.
        """
        out = df.copy()
        legit = out[out[TARGET] == 0]
        n = min(round(len(out) * fraction), len(legit))
        flip = legit[feature].nlargest(n).index
        out.loc[flip, TARGET] = 1
        return out
