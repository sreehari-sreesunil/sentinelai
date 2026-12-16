"""Performance tracker: the only detector that sees concept drift (labels change, inputs don't).

Fraud labels arrive late (chargebacks take days), so it runs on whatever window has labels.
ROC-AUC is the primary signal: it ignores the fraud rate, so a fraud wave (prior shift) does
not look like the model got worse. It needs enough frauds in the window to mean anything.
"""

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score


@dataclass(frozen=True)
class PerformanceResult:
    status: str                    # "ok" | "degraded" | "insufficient_labels"
    n: int
    n_positive: int
    roc_auc: float | None = None
    pr_auc: float | None = None
    recall: float | None = None
    baseline_roc_auc: float | None = None
    relative_drop: float | None = None   # (baseline - current) / baseline

    @property
    def degraded(self) -> bool:
        return self.status == "degraded"

    def to_dict(self) -> dict:
        return asdict(self)


class PerformanceTracker:
    def __init__(self, baseline_roc_auc: float, max_relative_drop: float = 0.05,
                 threshold: float = 0.5, min_positives: int = 10):
        self.baseline_roc_auc = baseline_roc_auc
        self.max_relative_drop = max_relative_drop
        self.threshold = threshold
        self.min_positives = min_positives

    def evaluate(self, y_true, y_prob) -> PerformanceResult:
        y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
        n, n_pos = len(y_true), int(y_true.sum())
        if n_pos < self.min_positives or n_pos == n:
            return PerformanceResult("insufficient_labels", n, n_pos)
        auc = float(roc_auc_score(y_true, y_prob))
        drop = (self.baseline_roc_auc - auc) / self.baseline_roc_auc
        return PerformanceResult(
            status="degraded" if drop >= self.max_relative_drop else "ok",
            n=n, n_positive=n_pos, roc_auc=auc,
            pr_auc=float(average_precision_score(y_true, y_prob)),
            recall=float(recall_score(y_true, y_prob >= self.threshold, zero_division=0)),
            baseline_roc_auc=self.baseline_roc_auc, relative_drop=float(drop),
        )
