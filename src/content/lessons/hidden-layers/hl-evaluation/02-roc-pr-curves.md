---
id: roc-pr-curves
title: ROC and Precision–Recall Curves
summary: Evaluating a model across every threshold, what AUC really means, why PR curves are honest about rare classes, and how to choose a threshold.
minutes: 18
xp: 70
tags: evaluation, roc, auc, precision-recall
---

Most classifiers output a score, and a threshold turns scores into decisions. Picking a threshold before you understand the model throws information away. Curves let you evaluate the model across *every* threshold at once, and then choose one for the job.

## The ROC curve

Sweep the threshold from high to low. At each setting, plot the **true positive rate** (recall) against the **false positive rate** $\frac{FP}{FP + TN}$. A perfect model shoots straight up to (0, 1); a random one follows the diagonal.

The **area under the ROC curve (AUC)** summarises it in one number with a lovely interpretation:

$$\text{AUC} = P\big(s_+ > s_-\big)$$

Here $s_+$ is the score of a randomly chosen positive and $s_-$ the score of a randomly chosen negative, so AUC is the chance that the model ranks a random positive above a random negative. AUC 0.5 is random ranking; 1.0 is perfect separation. AUC doesn't depend on any threshold or on class balance, which makes it a good number for comparing models on how well they **rank**.

:::widget roc
{"positiveRate": 0.2, "separation": 1.5}
:::

## Why ROC can flatter rare-class models

Because the FPR divides by the number of negatives, a model on a 1-in-1,000 problem can have a tiny FPR and a great AUC while most of its positive predictions are still false alarms. Drag the share of positives down to 1% in the lab: AUC barely moves while precision collapses.

## Precision–recall curves

The **precision–recall curve** plots precision against recall across thresholds. Its baseline is the positive rate (a random classifier's precision), not a diagonal, so it shows exactly the pain of rare classes. Its summary is **average precision (AP)**. For fraud, disease screening, search and any needle-in-a-haystack problem, report PR curves and AP alongside ROC AUC.

## Choosing a threshold

The curves tell you what's possible; the business decides where to sit:

- **Fixed capacity**: a team can review 500 alerts a day, so take the top 500 scores. The metric that matters is precision at 500.
- **Required recall**: regulation demands catching 95% of positives, so pick the highest threshold that reaches it and accept the resulting precision.
- **Costs**: with cost $c_{FP}$ per false positive and $c_{FN}$ per false negative, choose the threshold that minimises total expected cost on validation data. For calibrated probabilities the optimal rule is to predict positive when $p > \frac{c_{FP}}{c_{FP} + c_{FN}}$.

Pick the threshold on validation data, never on the test set.

:::exercise
id: eval-auc-rank
title: AUC as a ranking probability
--- prompt
Write `roc_auc(scores, labels)` that computes ROC AUC as the probability that a randomly chosen positive scores higher than a randomly chosen negative, counting ties as one half. Use NumPy (broadcasting over all positive–negative pairs is fine for the sizes in the tests).
--- starter
import numpy as np

def roc_auc(scores, labels):
    return 0.5
--- solution
import numpy as np

def roc_auc(scores, labels):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    pos, neg = s[y], s[~y]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))
--- tests
import numpy as np
assert roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0, "Perfect ranking gives AUC 1"
assert roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0, "Reversed ranking gives AUC 0"
assert roc_auc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5, "All ties give AUC 0.5"
assert abs(roc_auc([0.9, 0.3, 0.6, 0.4, 0.8, 0.1], [1, 1, 0, 0, 1, 0]) - 7 / 9) < 1e-12, "7 of the 9 positive–negative pairs are ordered correctly"
rng = np.random.default_rng(0)
y = rng.random(400) < 0.3
s = rng.normal(size=400) + 1.2 * y
from sklearn.metrics import roc_auc_score
assert abs(roc_auc(s, y) - roc_auc_score(y, s)) < 1e-12, "Should match scikit-learn's roc_auc_score"
--- hint
Split the scores into positives and negatives, form all pairwise differences with broadcasting, then count `> 0` plus half of `== 0`.
:::

:::quiz
Q: A model has ROC AUC 0.8. What does that mean?
+ A random positive outranks a random negative 80% of the time
- 80% of its predictions are correct when the threshold is set at its best value
- Its precision is 0.8
E: AUC is a ranking probability, not an accuracy.

Q: On a dataset with 0.1% positives, which curve is more informative about the experience of people acting on the alerts?
- The ROC curve, because it uses every example
+ The precision–recall curve
E: PR curves show precision directly, and precision is what collapses when positives are rare.

Q: A false negative costs 9 times as much as a false positive. With calibrated probabilities, above what probability should you predict positive?
= 0.1
E: Threshold = c_FP / (c_FP + c_FN) = 1 / (1 + 9) = 0.1.

Q: Which statements about ROC AUC are true? (Select all that apply.)
+ It does not depend on a decision threshold
+ 0.5 corresponds to random ranking
- It changes a lot when you change the class balance
- It equals accuracy at the 0.5 threshold
E: AUC is threshold-free and largely insensitive to class balance, which is both its strength and its blind spot.
:::
