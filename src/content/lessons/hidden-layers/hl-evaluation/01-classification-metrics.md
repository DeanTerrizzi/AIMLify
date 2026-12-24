---
id: classification-metrics
title: Classification Metrics
summary: The confusion matrix, precision, recall, F1, specificity and their trade-offs, plus macro versus micro averaging for many classes.
minutes: 18
xp: 70
tags: evaluation, metrics, precision, recall
---

"The model is 97% accurate" might be excellent or worthless. Which one depends on the class balance, the costs of different mistakes and what the model will be used for. Choosing and explaining metrics is one of the most tested skills in ML interviews.

## The confusion matrix

For a binary classifier, every prediction lands in one of four cells:

| | Predicted positive | Predicted negative |
|---|---|---|
| **Actually positive** | True positive (TP) | False negative (FN) |
| **Actually negative** | False positive (FP) | True negative (TN) |

Every common metric is a ratio of these four counts.

## The metrics

| Metric | Formula | Question it answers |
|---|---|---|
| **Accuracy** | $\frac{TP + TN}{\text{all}}$ | What fraction of all predictions were right? |
| **Precision** | $\frac{TP}{TP + FP}$ | When the model says positive, how often is it right? |
| **Recall** (sensitivity, TPR) | $\frac{TP}{TP + FN}$ | Of the real positives, how many did it catch? |
| **Specificity** (TNR) | $\frac{TN}{TN + FP}$ | Of the real negatives, how many did it clear? |
| **F1** | $\frac{2PR}{P + R} = \frac{2TP}{2TP + FP + FN}$ | One balanced number for precision and recall |

F1 is the **harmonic** mean, which punishes imbalance: precision 1.0 with recall 0.1 gives F1 of only 0.18. The $F_\beta$ score weights recall $\beta$ times as much as precision when misses are costlier.

## Accuracy's trap

If 1% of transactions are fraud, a model that always says "legitimate" is 99% accurate and catches nothing. On imbalanced data, report precision and recall (or the precision–recall curve) for the rare class instead of accuracy.

:::widget roc
{"positiveRate": 0.05, "separation": 2}
:::

## Precision versus recall

You can almost always trade one for the other by moving the decision threshold. Which matters more depends on the costs:

- **Spam filtering**: a false positive hides an important email, so favour **precision**.
- **Cancer screening**: a false negative misses a disease, so favour **recall** and send positives for a second test.
- **Fraud review**: analysts can review only 200 cases a day, so maximise **precision at a fixed budget** (precision@k).

## Many classes

With $K$ classes, compute precision, recall and F1 per class, then average:

- **Macro average**: the plain mean over classes. Every class counts equally, so rare classes matter.
- **Weighted average**: the mean weighted by each class's frequency.
- **Micro average**: pool all TP, FP and FN first. For single-label multi-class problems it equals accuracy.

If you care about rare classes, report macro F1; micro numbers hide them.

:::callout interview Interview insight
When asked "which metric would you use?", tie it to a decision and a cost: "Missing a fraud costs us about \$500 on average and a manual review costs \$5, so I'd pick the threshold that minimises expected cost, and report recall at the precision our review team can handle." That beats naming a metric from memory.
:::

:::exercise
id: eval-binary-metrics
title: A metrics report from scratch
--- prompt
Write `binary_report(y_true, y_pred)` for 0/1 labels that returns a dict with keys `tp`, `fp`, `fn`, `tn`, `accuracy`, `precision`, `recall` and `f1`. When a ratio's denominator is 0, return 0.0 for it.
--- starter
import numpy as np

def binary_report(y_true, y_pred):
    return {}
--- solution
import numpy as np

def binary_report(y_true, y_pred):
    t = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    div = lambda a, b: a / b if b else 0.0
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": div(tp + tn, tp + fp + fn + tn),
        "precision": precision,
        "recall": recall,
        "f1": div(2 * precision * recall, precision + recall),
    }
--- tests
r = binary_report([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 4), "Check the four confusion-matrix counts"
assert abs(r["accuracy"] - 0.75) < 1e-12 and abs(r["precision"] - 2 / 3) < 1e-12 and abs(r["recall"] - 2 / 3) < 1e-12, "accuracy 6/8, precision 2/3, recall 2/3"
assert abs(r["f1"] - 2 / 3) < 1e-12, "F1 is the harmonic mean of precision and recall"
z = binary_report([1, 0, 0], [0, 0, 0])
assert z["precision"] == 0.0 and z["f1"] == 0.0, "With no positive predictions, precision and F1 are 0.0, not an error"
u = binary_report([1, 1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 1, 1, 0])
assert (u["tp"], u["fp"], u["fn"], u["tn"]) == (1, 2, 3, 1), "Count every false positive (2) and every false negative (3)"
assert abs(u["f1"] - 2 / 7) < 1e-12, "Precision 1/3 and recall 1/4 give F1 = 2/7"
--- hint
Convert to boolean arrays and count `t & p`, `~t & p`, `t & ~p`, `~t & ~p`. Guard each division.
:::

:::quiz
Q: A model has TP = 40, FP = 10, FN = 40, TN = 910. What is its precision?
= 0.8
E: Precision = 40 / (40 + 10) = 0.8.

Q: Same model: what is its recall?
= 0.5
E: Recall = 40 / (40 + 40) = 0.5. High precision, but it misses half the positives.

Q: Precision is 0.9 and recall is 0.3. What is F1?
= 0.45
E: F1 = 2 × 0.9 × 0.3 / (0.9 + 0.3) = 0.54 / 1.2 = 0.45.

Q: Which averaging gives a rare class the same influence as a common one?
+ Macro averaging
- Micro averaging
- Weighted averaging
E: Macro averages per-class scores with equal weight, so rare classes count fully.
:::
