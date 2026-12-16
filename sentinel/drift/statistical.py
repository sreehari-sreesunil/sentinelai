"""Per-feature drift tests: PSI and KS (effect-size gated).

PSI (Population Stability Index): cut the REFERENCE into 10 equal-count bins, count how the
current window falls into the same bins, and add up  (cur% - ref%) * ln(cur% / ref%).
Rule of thumb: < 0.1 stable, 0.1-0.2 watch, >= 0.2 drifted.

KS (two-sample Kolmogorov-Smirnov): D = the biggest vertical gap between the two empirical
CDFs (0 = identical, 1 = no overlap). Its p-value shrinks with sample size, so with 200k
reference rows even a meaningless gap is "significant". Gate: call it drift only if
p < alpha AND D >= min_effect (the gap is big enough to matter).
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import ks_2samp

EPS = 1e-4  # stands in for an empty bin, so ln(0) never happens


def psi_bin_edges(reference: np.ndarray, bins: int = 10) -> np.ndarray:
    """Quantile edges from the reference; outer edges open to -inf/+inf."""
    inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.concatenate([[-np.inf], inner, [np.inf]])


def psi(reference: np.ndarray, current: np.ndarray, edges: np.ndarray | None = None) -> float:
    """Calculate PSI, If bin boundaries are not provided, calculate them using historical data."""
    edges = psi_bin_edges(reference) if edges is None else edges
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct, cur_pct = np.clip(ref_pct, EPS, None), np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

# This class stores the drift results for one feature.
@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    ks_stat: float
    ks_pvalue: float
    psi_drift: bool
    ks_drift: bool

    @property
    def drifted(self) -> bool:
        """Returns True if either PSI or KS detects drift."""
        return self.psi_drift or self.ks_drift

    def to_dict(self) -> dict:
        """Converts the result into a dictionary, including the combined drifted status."""
        return {**asdict(self), "drifted": self.drifted}


def feature_drift(
    feature: str, reference: np.ndarray, current: np.ndarray, *, edges: np.ndarray | None = None,
    psi_threshold: float = 0.2, ks_alpha: float = 0.01, ks_min_effect: float = 0.1,
) -> FeatureDrift:
    """This is the main function that runs both detectors for one feature."""
    p = psi(reference, current, edges)
    ks = ks_2samp(reference, current)
    return FeatureDrift(
        feature=feature,
        psi=p,
        ks_stat=float(ks.statistic),
        ks_pvalue=float(ks.pvalue),
        psi_drift=p >= psi_threshold,
        ks_drift=bool(ks.pvalue < ks_alpha and ks.statistic >= ks_min_effect),
    )
