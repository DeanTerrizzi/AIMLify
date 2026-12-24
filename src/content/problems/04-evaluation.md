---
topic: evaluation
---

:::problem
id: eval-f1-by-hand
title: F1 from a Confusion Matrix
difficulty: 1
tags: precision, recall, f1
answer: 2*40/(2*40 + 10 + 20)
tolerance: 0.5%
source: AIMLify
--- prompt
A classifier produces 40 true positives, 10 false positives and 20 false negatives. What is its F1 score?
--- hint
$F_1 = \frac{2TP}{2TP + FP + FN}$, the harmonic mean of precision and recall.
--- solution
Precision is $40/50 = 0.8$ and recall is $40/60 \approx 0.667$. Then
$$F_1 = \frac{2 \times 40}{2 \times 40 + 10 + 20} = \frac{80}{110} \approx 0.727.$$
:::

:::problem
id: eval-accuracy-paradox
title: 99% Accuracy, Zero Value
difficulty: 1
tags: imbalance, metrics
source: Classic
--- prompt
Fraud makes up 1% of transactions. A model that predicts "not fraud" for everything scores 99% accuracy. Which metric would expose it best?
--- choices
- Accuracy on a larger test set
+ Recall on the fraud class (or the area under the precision–recall curve)
- Mean squared error
- Training loss
--- hint
How many frauds does it catch?
--- solution
The model catches no fraud at all, so its recall on the fraud class is 0 and its precision–recall curve is useless. With rare positives, accuracy is dominated by the majority class; use recall at a fixed precision, the PR curve or expected cost instead.
:::

:::problem
id: eval-auc-meaning
title: What AUC Measures
difficulty: 1
tags: roc, auc
source: Classic
--- prompt
A model's ROC AUC is 0.85. What does that number mean?
--- choices
- 85% of predictions are correct
+ A randomly chosen positive is scored above a randomly chosen negative 85% of the time
- The model is calibrated to within 15%
- The precision at the best threshold is 0.85
--- hint
AUC can be computed by comparing every positive–negative pair.
--- solution
AUC equals the probability that a random positive receives a higher score than a random negative (ties count half). It measures **ranking** quality across all thresholds, says nothing about calibration, and can look flattering on heavily imbalanced data, where the PR curve is more informative.
:::

:::problem
id: eval-auc-by-hand
title: AUC by Counting Pairs
difficulty: 2
tags: auc, ranking
answer: 5/6
tolerance: 0.5%
source: AIMLify
--- prompt
Positives receive scores 0.9 and 0.6; negatives receive 0.7, 0.3 and 0.2. What is the ROC AUC?
--- hint
Count positive–negative pairs where the positive scores higher.
--- solution
There are $2 \times 3 = 6$ pairs. The 0.9 positive beats all three negatives; the 0.6 positive beats 0.3 and 0.2 but not 0.7. That's 5 correctly ordered pairs out of 6, so AUC $= 5/6 \approx 0.833$.
:::

:::problem
id: eval-leakage-spot
title: Spot the Leak
difficulty: 2
tags: leakage, validation
source: AIMLify
--- prompt
A churn model reaches 0.99 AUC in validation but performs near chance after launch. Which feature is the most likely culprit?
--- choices
- Number of support tickets in the 30 days before the prediction date
+ "Account closed date is set", taken from the current database snapshot
- Customer tenure in months at the prediction date
- Plan type at the prediction date
--- hint
Which feature would only be known **after** the customer churned?
--- solution
A closing date exists only once the customer has churned, so the feature encodes the label. Taking features from the current snapshot rather than as they were at prediction time is a classic leak. Build features point-in-time, and be suspicious of any single feature with near-perfect predictive power.
:::

:::problem
id: eval-time-series-cv
title: Cross-Validating a Forecaster
difficulty: 1
tags: cross-validation, time series
source: Classic
--- prompt
You're validating a model that forecasts tomorrow's demand from past data. Which validation scheme is appropriate?
--- choices
- Shuffled k-fold cross-validation
+ Forward-chaining splits: train on earlier periods, validate on the period that follows
- Leave-one-out on random days
- Validate on the training data
--- hint
In production, the model never sees the future.
--- solution
Shuffled folds let the model train on days after the ones it's tested on, which leaks future information and overstates accuracy. Rolling-origin (forward-chaining) evaluation mimics deployment: train on the past, test on what comes next, and repeat across several cut-off dates.
:::

:::problem
id: eval-ece-by-hand
title: Expected Calibration Error
difficulty: 2
tags: calibration, ece
answer: (100*0.1 + 100*0 + 200*0.1)/400
tolerance: 0.5%
source: AIMLify
--- prompt
A model's predictions fall into three bins. Bin A: 100 predictions with average confidence 0.9 and accuracy 0.8. Bin B: 100 predictions, confidence 0.6, accuracy 0.6. Bin C: 200 predictions, confidence 0.2, accuracy 0.3. What is the expected calibration error?
--- hint
ECE is the average of $|\text{accuracy} - \text{confidence}|$ over bins, weighted by the number of predictions in each bin.
--- solution
$$\begin{aligned} \text{ECE} &= \frac{100 \times 0.1 + 100 \times 0 + 200 \times 0.1}{400} \\[0.8em] &= \frac{30}{400} = 0.075. \end{aligned}$$
Bin A is overconfident and bin C underconfident; temperature scaling or isotonic regression on a validation set can fix both.
:::

:::problem
id: eval-accuracy-ci
title: How Precise Is Your Test Accuracy?
difficulty: 2
tags: confidence intervals, binomial
answer: 1.96*sqrt(0.8*0.2/2500)
tolerance: 1%
source: AIMLify
--- prompt
A model scores 80% accuracy on 2,500 independent test examples. Using the normal approximation, what is the half-width of the 95% confidence interval for its true accuracy? Give a decimal.
--- hint
The standard error of a proportion is $\sqrt{p(1 - p)/n}$.
--- solution
$\text{SE} = \sqrt{0.8 \times 0.2 / 2500} = 0.008$, so the half-width is $1.96 \times 0.008 \approx 0.0157$: about $\pm 1.6$ percentage points. Two models whose accuracies differ by one point on this test set may not differ at all; compare them with a paired test.
:::

:::problem
id: eval-cost-threshold
title: A Threshold from Costs
difficulty: 2
tags: thresholds, expected cost, decisions
answer: 1/51
tolerance: 0.5%
source: AIMLify
--- prompt
A missed defect costs 50 units; a false alarm costs 1 unit. Your model outputs calibrated probabilities $p$ that an item is defective. Above what probability should you flag an item to minimise expected cost?
--- hint
Flag when the expected cost of not flagging exceeds the expected cost of flagging.
--- solution
Flag when $50p > 1 \cdot (1 - p)$, i.e. $p > 1/51 \approx 0.0196$. When misses are expensive, the right threshold is far below 0.5, which only works if the probabilities are calibrated.
:::

:::problem
id: eval-ndcg-by-hand
title: NDCG for One Query
difficulty: 3
tags: ranking, ndcg
answer: (7 + 3/2)/(7 + 3/log2(3))
tolerance: 0.5%
source: AIMLify
--- prompt
A search engine returns three results with graded relevance 3, 0 and 2, in that order. Using gains $2^{rel} - 1$ and discounts $\log_2(i + 1)$ for position $i$, what is NDCG@3?
--- hint
Compute the DCG of this order, then of the ideal order (3, 2, 0), and divide.
--- solution
DCG $= \frac{7}{1} + \frac{0}{\log_2 3} + \frac{3}{\log_2 4} = 7 + 1.5 = 8.5$. The ideal order (3, 2, 0) has DCG $= 7 + \frac{3}{\log_2 3} \approx 8.893$. NDCG $= 8.5 / 8.893 \approx 0.956$.
:::

:::problem
id: eval-compare-classifiers
title: Comparing Two Models on One Test Set
difficulty: 2
tags: significance, paired tests
source: Classic
--- prompt
Two classifiers are evaluated on the same 1,000 test examples. Which approach correctly tests whether their accuracies differ?
--- choices
- An unpaired two-sample t-test on the two accuracy numbers
+ McNemar's test (or a paired bootstrap) on the examples where they disagree
- Compare the accuracies; any difference is significant
- A chi-squared test on the training data
--- hint
The two models' errors on the same examples are not independent.
--- solution
Because both models see the same examples, their results are paired. McNemar's test uses only the examples where exactly one model is right; a paired bootstrap resamples examples and recomputes the difference. Both account for the pairing, which makes them far more sensitive than unpaired tests.
:::

:::problem
id: eval-mcnemar-statistic
title: McNemar's Test by Hand
difficulty: 3
tags: significance, paired tests, mcnemar
answer: (60 - 40)^2/(60 + 40)
tolerance: 0.5%
source: Classic
--- prompt
Two classifiers are evaluated on the same 1,000 examples. They disagree on 100: model A is right and B wrong on 60, and B is right and A wrong on 40. What is McNemar's chi-squared statistic $\frac{(b - c)^2}{b + c}$ (without continuity correction)?
--- hint
Only the disagreements matter: $b = 60$, $c = 40$.
--- solution
$\frac{(60 - 40)^2}{60 + 40} = \frac{400}{100} = 4$. With one degree of freedom, that's $p \approx 0.046$: just significant at 5%. With the continuity correction, $\frac{(|b - c| - 1)^2}{b + c} = 3.61$ and $p \approx 0.057$, just **not** significant. When a conclusion flips on a correction like that, the honest summary is "weak evidence of a difference".
:::
