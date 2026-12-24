---
id: data-leakage
title: Data Leakage
summary: The many ways information from the answer sneaks into training, how to spot a leak from suspiciously good results, and how to prevent it.
minutes: 18
xp: 70
tags: evaluation, leakage, pitfalls
---

**Leakage** means a model is trained with information it won't have when it makes real predictions. Leaky models post spectacular offline numbers and then fail in production, often after expensive launches. Spotting and preventing leakage is a defining skill of a trustworthy ML engineer.

## Kinds of leakage

**Target leakage.** A feature is a consequence of the label, not a predictor of it. Predicting whether a customer will default, with "number of collection calls" as a feature: collection calls happen *because* of default. Predicting pneumonia, with "was prescribed antibiotics" as a feature. Ask of every feature: *would I know this value at the moment I need the prediction?*

**Train–test contamination.** The same or near-identical examples appear in both sets: duplicate rows, the same patient's scans, the same photo at a different size, the same product described twice. The test set then measures memory, not generalisation.

**Preprocessing leakage.** Fitting a scaler, an imputer or feature selection on the *full* dataset before splitting lets test-set statistics shape training. Feature selection is the most dangerous case, as the lab shows.

**Temporal leakage.** Random splits on time-series data, or features computed with windows that extend past the prediction time.

**Tuning leakage.** Choosing models, thresholds or features by repeatedly looking at the test set.

:::widget leakage
{"features": 500, "samples": 60}
:::

Here the labels are coin flips, so no model can beat 50%. Yet selecting the "best" features on all the data and *then* cross-validating reports an impressive accuracy. The selection step has already seen the validation folds.

## Red flags

- A result that is much better than prior work or your own intuition.
- One feature carrying almost all the predictive power. Check what it really measures.
- Validation performance far above training performance.
- A big gap between offline metrics and an online test.

When you see these, assume a leak until proven otherwise. One quick check: train a model on each feature alone. A single feature that nearly separates the classes is either a breakthrough or, far more often, a leak.

## Prevention checklist

1. Split **first**, before any data-dependent processing, and split the way the model will be used: by time, by user, by group.
2. Fit every preprocessing step **inside** the training folds, using a pipeline.
3. Build features **point-in-time**: only from data available at the prediction timestamp.
4. **Deduplicate** across splits, including near-duplicates.
5. Lock the test set away and use it **once**.

:::callout history A famous leak
In the KDD Cup 2008 challenge on detecting breast cancer from medical images, the patient ID numbers turned out to be predictive of the diagnosis, an artefact of how the dataset had been assembled from different sources. A model could score well by "learning" the ID while knowing nothing about cancer. Competition organisers now scrub identifiers, and you should treat every ID-like column with suspicion too.
:::

:::exercise
id: leak-single-feature-auc
title: A leak detector
--- prompt
Write `suspicious_features(X, y, names, threshold=0.95)` that computes, for each column of `X`, the ROC AUC of that single feature as a score for the binary label `y`, takes $\max(\text{AUC}, 1 - \text{AUC})$ (a feature can be predictive in either direction), and returns the names of the columns at or above `threshold`, in their original order. Compute AUC as the probability that a random positive's value beats a random negative's, ties counting one half.
--- starter
import numpy as np

def suspicious_features(X, y, names, threshold=0.95):
    return []
--- solution
import numpy as np

def _auc(s, y):
    pos, neg = s[y], s[~y]
    diff = pos[:, None] - neg[None, :]
    return (np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg))

def suspicious_features(X, y, names, threshold=0.95):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(bool)
    out = []
    for j, name in enumerate(names):
        a = _auc(X[:, j], y)
        if max(a, 1 - a) >= threshold:
            out.append(name)
    return out
--- tests
import numpy as np
rng = np.random.default_rng(3)
n = 600
y = rng.random(n) < 0.3
honest = rng.normal(size=n) + 0.8 * y
noise = rng.normal(size=n)
leak = y * 5.0 + rng.normal(0, 0.1, n)
inverse_leak = -leak
X = np.column_stack([honest, noise, leak, inverse_leak])
names = ["sessions_last_week", "random_id_hash", "refund_issued", "days_until_refund"]
assert suspicious_features(X, y, names) == ["refund_issued", "days_until_refund"], "Flag the near-perfect features in either direction, and only those"
assert suspicious_features(X, y, names, threshold=0.6) == ["sessions_last_week", "refund_issued", "days_until_refund"], "A lower threshold also flags the honest but useful feature"
constant = np.ones((6, 1))
assert suspicious_features(constant, [0, 1, 0, 1, 1, 0], ["same_for_everyone"]) == [], "A constant column ranks nothing: ties count one half, so its AUC is 0.5"
--- hint
Write a helper that computes pairwise AUC for one column, then test `max(auc, 1 - auc) >= threshold`.
:::

:::quiz
Q: You predict hospital readmission. Which feature is target leakage?
+ Whether a follow-up procedure was booked on readmission
- The patient's age at admission
- Number of previous admissions before this one, counted on the day of discharge
E: Anything caused by the outcome, or recorded after it, leaks the label.

Q: You standardise all features using the mean and standard deviation of the full dataset, then split into train and test. What is the problem?
+ Test-set statistics influence training, so the evaluation is optimistic
- Standardisation should only be applied to the test set
- Nothing; scaling never leaks information
E: Fit preprocessing on the training data only, then apply it unchanged to validation and test.

Q: In the leakage lab, the labels were coin flips but leaky cross-validation reported high accuracy. Why?
+ The features were selected on all the data
- The classifier was too small to find the noise
- Cross-validation always overestimates accuracy
E: That included the validation folds. Choosing features that happen to correlate with the labels everywhere, then testing on the same labels, guarantees optimism.

Q: Which practices prevent leakage? (Select all that apply.)
+ Splitting by time or by entity when appropriate
+ Fitting preprocessing inside a pipeline within each fold
+ Removing duplicates across the splits
- Tuning hyperparameters on the test set
E: Using the test set for tuning is itself a form of leakage.
:::
