"""PSI and the effect-size-gated KS test."""

import numpy as np

from sentinel.drift.statistical import feature_drift, psi, psi_bin_edges

rng = np.random.default_rng(1)
REF = rng.normal(size=50_000)


def test_psi_near_zero_for_same_distribution():
    assert psi(REF, rng.normal(size=5000)) < 0.02


def test_psi_large_for_shifted_distribution():
    assert psi(REF, rng.normal(loc=1.0, size=5000)) > 0.2


def test_psi_survives_empty_bins():
    # everything lands in the top bin: no division by zero, no inf, a big finite number
    value = psi(REF, np.full(1000, 10.0))
    assert np.isfinite(value) and value > 1


def test_bin_edges_are_open_ended_and_unique():
    edges = psi_bin_edges(np.array([0.0] * 900 + list(range(100))))  # many ties
    assert edges[0] == -np.inf and edges[-1] == np.inf
    assert len(np.unique(edges)) == len(edges)


def test_ks_gate_ignores_tiny_but_significant_shift():
    # n is huge, so a 0.05-std shift gives a tiny p-value... but D is too small to matter
    big_ref, cur = rng.normal(size=200_000), rng.normal(loc=0.05, size=50_000)
    r = feature_drift("x", big_ref, cur)
    assert r.ks_pvalue < 0.01      # "statistically significant"
    assert not r.ks_drift          # but gated out: effect size < 0.1


def test_ks_flags_real_shift():
    r = feature_drift("x", REF, rng.normal(loc=0.5, size=5000))
    assert r.ks_drift and r.drifted
