---
id: calibration-imbalance
title: Imbalanced Data and Calibration
summary: Rare classes, resampling and class weights, thresholds, and making predicted probabilities mean what they say.
minutes: 18
xp: 70
tags: evaluation, imbalance, calibration
---

Real problems are rarely balanced: fraud, disease, defects, churn and clicks are all rare. And when a model says "70% chance", decisions often depend on that number being right. This lesson handles both problems.

## Working with imbalanced data

Start with the right evaluation: precision, recall and PR curves for the rare class, not accuracy (earlier lessons). Then:

- **Class weights**: multiply the loss on rare-class examples by a factor (often the inverse class frequency). Most libraries support it (`class_weight="balanced"` in scikit-learn).
- **Resampling**: **undersample** the common class (fast, throws data away) or **oversample** the rare one (keeps data, risks overfitting duplicates). Synthetic methods like SMOTE interpolate new rare examples, with mixed results.
- **Move the threshold**: often the simplest fix. Train normally, then choose the decision threshold on validation data to hit your precision or recall target.

Resampling and class weights distort predicted probabilities: if you train on a 50/50 sample of a 1% problem, the model believes positives are common. Correct the probabilities afterwards, or recalibrate.

:::callout warning Resample inside the folds
Oversampling before splitting puts copies of the same rare example in both training and validation, which is a leak. Resample only the training part of each fold.
:::

## Calibration

A model is **calibrated** if, among all the examples it scores 0.7, about 70% are positive. Ranking quality (AUC) and calibration are different properties: a model can rank perfectly while its probabilities are all squeezed towards 0 and 1.

Calibration matters when probabilities feed decisions: expected-value calculations, pricing, risk thresholds, or combining a model with other signals.

**Reliability diagrams** show it: bin predictions by confidence, then plot the observed positive rate in each bin against the average prediction. A calibrated model hugs the diagonal. The **expected calibration error** (ECE) summarises the gaps:

$$\text{ECE} = \sum_{b} \frac{n_b}{n}\,\big|\text{acc}_b - \text{conf}_b\big|.$$

:::widget calibration
{"overconfidence": 2.5}
:::

## Fixing calibration

Fit a small mapping from scores to probabilities on held-out data:

- **Platt scaling**: a one-feature logistic regression on the model's scores.
- **Temperature scaling**: divide all logits by a single fitted temperature $T$. It's the standard fix for overconfident neural networks, and it doesn't change the ranking.
- **Isotonic regression**: a flexible monotone curve. It needs more data, and it can overfit small validation sets.

Modern deep networks trained with cross-entropy tend to be overconfident, so check calibration before trusting their probabilities.

:::exercise
id: eval-ece
title: Expected calibration error
--- prompt
Write `ece(probs, labels, n_bins=10)` for binary problems: put each probability in one of `n_bins` equal-width bins over [0, 1] (a probability of exactly 1.0 goes in the last bin), and return the sum over non-empty bins of $\frac{n_b}{n}\,|\text{mean label}_b - \text{mean prob}_b|$.
--- starter
import numpy as np

def ece(probs, labels, n_bins=10):
    return 0.0
--- solution
import numpy as np

def ece(probs, labels, n_bins=10):
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)
--- tests
import numpy as np
rng = np.random.default_rng(1)
p = rng.random(50000)
y = (rng.random(50000) < p).astype(float)
assert ece(p, y) < 0.01, "A perfectly calibrated model has ECE near 0"
over = np.clip(0.5 + (p - 0.5) * 1.8, 0, 1)
assert ece(over, y) > 0.1, "An overconfident model has a large ECE"
assert abs(ece([0.9, 0.9, 0.9, 0.9], [1, 1, 1, 0]) - 0.15) < 1e-12, "One bin: |0.75 − 0.9| = 0.15"
assert abs(ece([1.0, 0.0], [1, 0])) < 1e-12, "Probabilities of exactly 0 and 1 that are right give ECE 0"
--- hint
Bin with `np.minimum((p * n_bins).astype(int), n_bins - 1)`, then for each non-empty bin add `fraction_in_bin * |mean(y) − mean(p)|`.
:::

:::quiz
Q: Among predictions of 0.8, only 55% are positive. What is wrong with the model?
+ It is overconfident (miscalibrated)
- It has poor ranking ability
- It is underfitting
E: Predicted confidence (0.8) exceeds the observed frequency (0.55).

Q: Which calibration method changes no prediction's rank order?
+ Temperature scaling
- Retraining with oversampling
- Adding more features
E: Dividing every logit by the same positive T preserves their order, so AUC is unchanged.

Q: You trained on a 50/50 undersample of a problem where positives are 1%. What happens to the predicted probabilities?
+ They are too high, and need correcting
- They are unaffected, because undersampling only changes how long training takes
- They become perfectly calibrated
E: The model learned a 50% base rate. Adjust the probabilities or recalibrate on data with the true rate.

Q: Which approaches address class imbalance? (Select all that apply.)
+ Class weights in the loss
+ Tuning the decision threshold on validation data
+ Undersampling the majority class in the training folds
- Reporting accuracy instead of recall
E: Accuracy hides poor performance on the rare class; it is part of the problem, not the fix.
:::
