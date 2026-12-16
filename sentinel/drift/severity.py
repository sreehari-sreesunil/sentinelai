"""Severity: turn the detector outputs into ONE score (0-1) and a level the agent acts on.

Step 1, signals: each detector output becomes a number in 0-1 with a DEAD ZONE (below its
normal noise it counts as 0) and a SATURATION point (clearly bad = 1):

  signal        0 at or below           1 at or above        why
  ------------  ----------------------  -------------------  -------------------------------
  data          max PSI 0.1             max PSI 0.5          0.1 = "watch" line of PSI
  multivariate  1.5x normal anomalies   5x normal            clean windows reach ~1.4x
  prediction    ADWIN quiet             ADWIN fired          yes/no detector
  performance   ROC-AUC drop 2%         drop 10%             small drops are label noise

Step 2, score = 0.6 * strongest signal + 0.4 * weighted average. One loud detector is enough
for "high"; several agreeing push it to "critical". Missing labels -> performance is left out
and the weights re-normalise.

Step 3, floor rule: a measured accuracy drop (>= 5%, "degraded") is at least "high", because
that is real business harm, not a suspicion.

Deterministic on purpose: the LLM agent explains the score, it never invents it.
"""

from dataclasses import asdict, dataclass

WEIGHTS = {"performance": 0.40, "data": 0.25, "multivariate": 0.20, "prediction": 0.15}
LEVELS = ((0.8, "critical"), (0.6, "high"), (0.4, "medium"), (0.2, "low"), (0.0, "none"))
LEVEL_ORDER = [name for _, name in reversed(LEVELS)]  # none, low, medium, high, critical


def _ramp(x: float, zero_at: float, one_at: float) -> float:
    """Convert detector results into 0–1, 0 below zero_at, 1 above one_at, straight line in between."""
    return max(0.0, min(1.0, (x - zero_at) / (one_at - zero_at)))


@dataclass(frozen=True)
class Severity:
    score: float
    level: str
    signals: dict[str, float | None]

    def to_dict(self) -> dict:
        return asdict(self)


def level_for(score: float) -> str:
    """Convert score into a level"""
    return next(name for cut, name in LEVELS if score >= cut)


def score_severity(
    *, max_psi: float, anomaly_ratio: float, prediction_change: bool,
    relative_auc_drop: float | None, performance_degraded: bool = False,
) -> Severity:
    signals: dict[str, float | None] = {
        "data": _ramp(max_psi, 0.1, 0.5),
        "multivariate": _ramp(anomaly_ratio, 1.5, 5.0),
        "prediction": 1.0 if prediction_change else 0.0,
        "performance": None if relative_auc_drop is None else _ramp(relative_auc_drop, 0.02, 0.10),
    }
    used = {k: w for k, w in WEIGHTS.items() if signals[k] is not None} # remove missing signals and their weights.
    weighted = sum(w * signals[k] for k, w in used.items()) / sum(used.values()) #calculate the weighted average.
    strongest = max(signals[k] for k in used) #find the strongest signal.
    score = round(0.6 * strongest + 0.4 * weighted, 4) #calculate the final score.
    level = level_for(score)
    if performance_degraded and LEVEL_ORDER.index(level) < LEVEL_ORDER.index("high"):
        level = "high"
    return Severity(score, level, signals)
