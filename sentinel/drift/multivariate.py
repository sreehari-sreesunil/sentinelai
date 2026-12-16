"""IsolationForest: catches drift in the JOINT distribution that per-feature tests miss.

Fit once on the reference. score_samples gives each row a normality score (lower = easier to
isolate = more unusual). The threshold is the reference's 1st percentile, so by construction
~1% of normal traffic is "anomalous". If a window has many more (e.g. 2x) we call it drift.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


@dataclass(frozen=True)
class MultivariateDrift:
    anomaly_rate: float
    expected_rate: float
    rate_ratio: float
    drifted: bool

    def to_dict(self) -> dict:
        return asdict(self)


class IsolationForestDetector:
    def __init__(self, features: list[str], expected_rate: float = 0.01, alert_ratio: float = 2.0,
                 fit_sample: int = 20_000, seed: int = 42):
        self.features = features
        self.expected_rate = expected_rate
        self.alert_ratio = alert_ratio
        self.fit_sample = fit_sample
        self.seed = seed
        self.model: IsolationForest | None = None
        self.threshold: float | None = None

    def fit(self, reference: pd.DataFrame) -> "IsolationForestDetector":
        ref = reference[self.features]
        if len(ref) > self.fit_sample:
            ref = ref.sample(self.fit_sample, random_state=self.seed)
        self.model = IsolationForest(n_estimators=100, max_samples=256, random_state=self.seed,
                                     n_jobs=-1).fit(ref.to_numpy())
        scores = self.model.score_samples(ref.to_numpy())
        self.threshold = float(np.quantile(scores, self.expected_rate))
        return self

    def check(self, current: pd.DataFrame) -> MultivariateDrift:
        if self.model is None:
            raise RuntimeError("call fit() first")
        scores = self.model.score_samples(current[self.features].to_numpy())
        rate = float(np.mean(scores < self.threshold))
        ratio = rate / self.expected_rate
        return MultivariateDrift(rate, self.expected_rate, ratio, ratio >= self.alert_ratio)
