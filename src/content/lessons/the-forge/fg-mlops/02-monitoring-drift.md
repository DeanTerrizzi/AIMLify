---
id: monitoring-drift
title: Monitoring and Drift
summary: What to monitor once a model is live (data, predictions, quality, business metrics), data drift versus concept drift, PSI and KS statistics, delayed labels and retraining strategies.
minutes: 22
xp: 90
tags: mlops, monitoring, drift, psi
---

Models decay. Users change, products change, fraudsters adapt, the economy shifts, and an upstream team renames a field. A model that was excellent at launch can be quietly mediocre six months later. Monitoring is how you notice before your users do.

## What to monitor

1. **Service health**: latency, errors, throughput. Necessary, but a model can be wrong while perfectly healthy.
2. **Input data**: missing values, out-of-range values, new categories, and **distribution shifts** in each feature.
3. **Predictions**: the distribution of scores, the share of each predicted class, average confidence. A sudden jump in the fraud-flag rate is a red flag even before any labels arrive.
4. **Model quality**: accuracy, precision, recall and calibration on labelled traffic, sliced by segment.
5. **Business outcomes**: the metric the model exists to move.

## Kinds of drift

- **Data (covariate) drift**: the inputs change, $P(x)$ shifts. More mobile users, a new market, a marketing campaign bringing different customers.
- **Concept drift**: the relationship changes, $P(y \mid x)$ shifts. The same behaviour now means something different, as when fraudsters change tactics or a pandemic changes purchasing.
- **Label drift**: the base rate of the outcome changes.
- **Upstream breakage**: not real-world drift at all, just a pipeline bug (units changed, a feature constant at zero). It's surprisingly common.

## Measuring distribution shift

- **Population stability index (PSI)**: bin the reference data (by quantiles), compare the shares in each bin:

$$\text{PSI} = \sum_b (a_b - e_b)\ln\frac{a_b}{e_b},$$

with $e_b$ the reference share and $a_b$ the current share. Rules of thumb: below 0.1 stable, 0.1–0.25 worth a look, above 0.25 a significant shift.
- **Kolmogorov–Smirnov statistic**: the largest gap between the two empirical CDFs.
- **Category shares** and new-category counts for categorical features.

:::widget drift
:::

With huge traffic, statistical tests flag tiny, harmless shifts as "significant", so set thresholds on effect sizes like PSI and prioritise the features the model relies on most.

## The delayed-label problem

Quality metrics need labels, and labels often arrive late: a loan defaults months later, a chargeback weeks later. Meanwhile, use proxies: input drift, prediction drift, early signals (first payment missed), and human review of samples. Build the pipeline that joins labels back to logged predictions as soon as they arrive.

## Retraining

- **Scheduled** retraining (weekly, monthly): simple and predictable.
- **Triggered** retraining when drift or quality metrics cross thresholds.
- **Continuous** (online) learning: updated constantly. Powerful but risky; it needs strong safeguards against poisoning and feedback loops.

Whatever the trigger, a retrained model goes through the same evaluation and release process as a new one. Automate the pipeline, not the trust.

:::exercise
id: mlops-psi
title: Population stability index
--- prompt
Write `psi(reference, current, bins=10)`: use the reference data's quantiles to make `bins` bins (the inner edges are the quantiles at $1/\text{bins}, 2/\text{bins}, \dots$; use `np.quantile`), count the share of reference and current values in each bin (`np.searchsorted(edges, x, side="right")` gives each value's bin index), replace zero shares with $10^{-4}$, and return $\sum (a - e)\ln(a/e)$.
--- starter
import numpy as np

def psi(reference, current, bins=10):
    return 0.0
--- solution
import numpy as np

def psi(reference, current, bins=10):
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.quantile(ref, np.arange(1, bins) / bins)
    e = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=bins) / len(ref)
    a = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=bins) / len(cur)
    e = np.where(e == 0, 1e-4, e)
    a = np.where(a == 0, 1e-4, a)
    return float(np.sum((a - e) * np.log(a / e)))
--- tests
import numpy as np
rng = np.random.default_rng(0)
ref = rng.normal(0, 1, 20000)
same = rng.normal(0, 1, 20000)
shifted = rng.normal(0.5, 1, 20000)
assert psi(ref, same) < 0.01, "The same distribution gives a PSI near 0"
assert psi(ref, shifted) > 0.2, "A half-standard-deviation shift gives a PSI above 0.2"
assert psi(ref, rng.normal(1.0, 1, 20000)) > psi(ref, shifted), "Bigger shifts give bigger PSI"
assert psi(ref, rng.normal(0, 2, 20000)) > 0.1, "PSI also notices a change in spread"
hundred = np.arange(100)
assert abs(psi(hundred, np.r_[np.zeros(60), np.full(40, 99)], bins=2) - 0.0405) < 1e-3, "Shares of 50/50 against 60/40: 0.1 ln 1.2 - 0.1 ln 0.8 = 0.041"
assert abs(psi(hundred, np.full(50, 99), bins=4) - 6.9054) < 1e-3, "Everything in the top quarter: the three empty bins count as 0.0001 each"
assert abs(psi([0, 1, 2, 3, 4], [0, 2, 2, 2, 2], bins=2) - 0.1962) < 1e-3, 'A value equal to an edge belongs to the bin above it (side="right")'
--- hint
Edges from `np.quantile(ref, np.arange(1, bins) / bins)`; bin indices with `np.searchsorted(..., side="right")`; shares with `np.bincount(..., minlength=bins) / n`.
:::

:::quiz
Q: The share of transactions flagged as fraud jumps from 0.5% to 4% overnight, before any labels arrive. What should you suspect first?
+ An upstream data problem, or a shift in the inputs
- The model got better, and now finds fraud that it had missed before
- Nothing; prediction distributions don't matter
E: Prediction drift is an early warning even without labels, and pipeline bugs are a common cause.

Q: Fraudsters change tactics so that the same features now mean something different. What kind of drift is this?
- Covariate drift
+ Concept drift
- Label drift
E: P(y | x) changed: the mapping the model learned no longer holds.

Q: A feature's PSI is 0.32. What does the common rule of thumb say?
+ A significant shift
- Stable, with normal variation
- Too small to measure reliably
E: Above 0.25 is usually treated as a major change. It needs investigating.

Q: Why can't you rely only on accuracy to monitor a loan-default model?
+ Defaults are only known months later
- Accuracy can't be computed for loans, because every loan has a different size
- The model has no labels at all
E: Delayed labels mean you need proxies like input and prediction drift in the meantime.
:::
