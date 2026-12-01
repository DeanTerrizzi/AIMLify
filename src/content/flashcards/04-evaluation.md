---
id: evaluation
title: Metrics & Evaluation
description: Choosing metrics, validating honestly and catching leakage before it catches you.
icon: ShieldCheck
---

Q: Precision and recall
A: Precision $= \frac{TP}{TP + FP}$: of the positive predictions, how many were right. Recall $= \frac{TP}{TP + FN}$: of the actual positives, how many were found.

Q: F1 score
A: The harmonic mean of precision and recall: $\frac{2PR}{P + R} = \frac{2TP}{2TP + FP + FN}$.

Q: What ROC AUC measures
A: The probability that a random positive is scored above a random negative. Threshold-independent ranking quality; can look optimistic under heavy class imbalance.

Q: When to prefer the precision–recall curve over ROC
A: When positives are rare and you care about the positive class, as in fraud, disease screening or retrieval. PR curves expose false positives that ROC hides.

Q: Calibration
A: Predicted probabilities match observed frequencies: of the cases scored 0.8, about 80% are positive. Measure with reliability diagrams or ECE; fix with temperature scaling or isotonic regression.

Q: Expected calibration error
A: The bin-size-weighted average of $|\text{accuracy} - \text{confidence}|$ across confidence bins.

Q: Choosing a classification threshold from costs
A: Flag when $p \cdot C_{FN} > (1 - p)\cdot C_{FP}$, i.e. $p > \frac{C_{FP}}{C_{FP} + C_{FN}}$. Requires calibrated probabilities.

Q: Data leakage
A: Information unavailable at prediction time leaking into training features, preprocessing or validation, inflating offline metrics. Common sources: future data, target-derived features, preprocessing fitted on all data, duplicates across splits.

Q: Cross-validation for time series
A: Forward-chaining (rolling-origin): always train on the past and validate on the period that follows. Never shuffle across time.

Q: Grouped data (several rows per user or patient)
A: Split by group (GroupKFold) so the same entity never appears in both training and validation; otherwise the model is rewarded for memorising entities.

Q: Comparing two models on the same test set
A: Use a paired test: McNemar's test on disagreements, or a paired bootstrap over examples. Paired designs are far more sensitive than comparing two independent accuracies.

Q: NDCG
A: Normalised discounted cumulative gain: sums graded relevance discounted by $\log_2(\text{rank} + 1)$, divided by the ideal ordering's score. The standard metric for ranking.

Q: Mean reciprocal rank
A: The average of $1/\text{rank}$ of the first relevant result. Suits tasks with one right answer, such as retrieval for question answering.

Q: Why keep a test set untouched until the end?
A: Every decision tuned on it (models, features, thresholds) leaks information, and its estimate becomes optimistic. Tune on validation data; report test results once.

Q: Macro versus micro averaging
A: Macro averages per-class metrics equally, so rare classes count as much as common ones. Micro pools all decisions, so it's dominated by frequent classes.
