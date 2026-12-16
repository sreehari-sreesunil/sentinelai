# ADR 0007: Drift engine: five detectors, one deterministic severity score

- Status: accepted (15 Dec 2026)
- Decision IDs: D5 (drift methods), D8 (LLM explains, policy decides)

## Context
The agent (Session 06) needs one trustworthy answer per window: "is the fraud model in
trouble, how badly, and why?". Fraud data is 0.17% positive, labels arrive late, and the
reference set is large (227,845 train rows), which makes naive significance tests noisy.

## Decision
- **Reference = `train.parquet`**, current = windows of the JSONL prediction log. Bin edges,
  reference arrays and the IsolationForest are fitted once (`DriftEngine`), then reused.
- **`Time` is not monitored**: it is a clock (seconds since start), so it always "drifts".
- **PSI** per feature, 10 quantile bins from the reference, open-ended outer bins, empty bins
  clipped to 1e-4. Drift at PSI >= 0.2.
- **KS gated by effect size**: drift only if p < 0.01 AND D >= 0.1. With 200k reference rows
  the p-value alone flags almost every feature on clean data.
- **IsolationForest** on all monitored features (100 trees, 256 samples, fit on 20k reference
  rows). Threshold = reference 1st percentile score; drift if a window has >= 2x that rate.
  Catches joint-distribution changes and fraud waves that per-feature tests miss.
- **ADWIN** (own ~40-line implementation, Bernstein bound, max window 5000) on the stream of
  `fraud_probability`; state persists across windows. Own code instead of `river`: no extra
  dependency, and every line can be explained.
- **Performance tracker** on labelled windows: ROC-AUC vs the champion baseline (0.9830),
  "degraded" at >= 5% relative drop; needs >= 10 frauds, else `insufficient_labels`.
  ROC-AUC, not PR-AUC: it ignores the fraud rate, so a fraud wave is not mistaken for decay.
- **Severity** = 0.6 x strongest signal + 0.4 x weighted mean (performance 0.40, data 0.25,
  multivariate 0.20, prediction 0.15), each signal ramped 0..1 with a dead zone below its
  noise level. Levels none/low/medium/high/critical at 0.2 steps; a degraded performance is at
  least "high". Deterministic: the LLM agent explains it, never sets it.
- **DriftInjector**, 5 seeded scenarios, each aimed at a different detector: covariate_shift,
  scale_change, feature_corruption, prior_shift, concept_drift.

## Consequences
- Each scenario is caught by the detector designed for it (see benchmarks.md).
- Performance is blind in small windows (a 10k window holds ~13 frauds); input detectors cover
  the gap until labels arrive.
- Thresholds are constructor defaults in `DriftEngine`; Session 04 wires them to Settings.

## Amendment (16 Dec 2026): reference = recent known-good traffic
Benchmark: with the full train set as reference, 5/5 CLEAN holdout windows were flagged
(11-15 features, gated KS) while model ROC-AUC stayed 0.98-0.999: train covers other hours of
the day than the holdout, so time-of-day differences looked like drift. The drift reference is
now the first 25,000 holdout rows (recent traffic the champion was validated on): 0/3 false
alarms. The train sample is kept only as the agent's retraining base.
