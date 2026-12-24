---
id: take-homes
title: Take-Home Assignments
summary: Take-home assignments from start to finish. Deciding whether one is reasonable, scoping it to the time you have, what graders look for, the traps planted in the data, writing it up, and defending it on the review call.
minutes: 24
xp: 90
tags: interviews, take-home, data science, leakage, careers
added: 0.5.0
---

A take-home gives you a task, some data or a small codebase, and a few hours or days to work on it alone. It's closer to real work than a timed puzzle, which is why many teams hiring data scientists and ML engineers use one, usually followed by a call where you walk them through what you did. It also rewards different habits: judgement, scope and honesty count for more than speed.

## Typical tasks

- **Modelling**: "Here are 50,000 customers. Predict who will cancel next month."
- **Analysis**: "Here are the results of an A/B test. Should we launch?"
- **Engineering**: "Build a small service that serves this model", or "add retrieval to this question-answering prototype and measure whether it helps".
- **Debugging**: "This pipeline's accuracy dropped last week. Find out why."

## Before you start

- **Ask about what the brief leaves open**: how long it should take, how it will be judged, which languages and libraries are fine, whether AI assistants are allowed, and whether the data is real or synthetic.
- **Set a time budget, and keep to it.** If the brief says four hours, a tidy four-hour submission with a clear "next steps" section beats a sprawling twenty-hour one. Graders often notice the extra hours, and they rarely reward them.
- **Check that it's reasonable.** A few hours is normal. A multi-day project that looks like real work on the company's product is a warning sign. It's fair to ask for a smaller version, or whether longer work is paid; some companies do pay for multi-day trials.

## What graders look for

Rubrics differ, but most check the same things:

1. **Framing**: the question restated in your own words, and a metric that fits the decision being made.
2. **A baseline first**: the majority class, a simple rule or a linear model. Without one, nobody can tell whether 0.81 is good.
3. **Honest validation**: a split that matches how the model would be used (by time, or by customer), no leakage, and uncertainty on the headline number.
4. **Error analysis**: where the model fails, and what that suggests.
5. **Code that runs**: one command from a clean checkout, pinned dependencies, fixed seeds, a few tests for the tricky functions, and notebooks re-run from top to bottom before you submit.
6. **A clear write-up**: the answer first, then the evidence, then the limitations.
7. **Judgement about scope**: what you chose not to do, and why.

## The traps are often deliberate

Many take-home datasets contain a problem planted to see whether you notice it. A suspiciously good score is the usual clue. Common traps:

- **Target leakage**: a feature recorded after the outcome, such as "refund issued" in a churn dataset, or "number of follow-up visits" when predicting a diagnosis.
- **Leaky identifiers**: an ID or row number that encodes the label, because the file was sorted by outcome before the IDs were assigned.
- **Duplicates across splits**: the same rows in the training and test data, so the test score measures memory.
- **The wrong split**: data collected over time but split at random, so the model learns from the future to predict the past.
- **Imbalance**: 95% of rows in one class, so "95% accuracy" is the score of a model that always says no.
- **Messy values**: impossible ages, mixed units, or codes like -999 that mean "missing".

Say in the write-up what you found, how you handled it and what you'd ask the data's owners. Finding a planted leak and reporting it plainly is often worth more than a few extra points of AUC.

## A feature that does too well on its own

A quick screen for leaks is to treat each feature, on its own, as if it were a model's score, and compute its AUC. A feature with an AUC very close to 1 is suspicious, because real problems are rarely that easy. So is one close to 0, which is just as predictive with its sign flipped. Use $\max(\text{AUC}, 1 - \text{AUC})$ as the feature's strength.

A high strength isn't proof of a leak, only the first place to look, and the screen can miss leaks that appear only in combinations of features. It's still a five-minute check that catches the most common traps.

## Writing it up

Keep it to one or two pages, in this order:

1. **The answer**: the recommendation or result, with its key number and the uncertainty around it.
2. **Approach**: the data, the split and the models you compared, including the baseline.
3. **Results**: a small table against the baseline, and one or two figures that earn their place.
4. **What could be wrong**: leaks you found, assumptions you made, worries about data quality.
5. **Next steps**: what you'd do with another week, and what data you'd ask for.
6. **How to run it**: the one command, and the environment.

## The review call

Expect to present your work for five to ten minutes, then answer questions such as "Why this metric?", "What if the data were a hundred times bigger?", "What would you do with more time?" and "How would this go into production?". Be open about your shortcuts: you took them on purpose, to stay within the budget. If you used an AI assistant where it was allowed, say so, and be ready to explain every line.

:::exercise
id: take-home-audit
title: Audit a take-home dataset
--- prompt
You've been sent a churn take-home: training and test feature arrays, labels `y` (1 means the customer cancelled), the feature names, and the date of each row in days. Before modelling anything, audit the data. Write:

1. `auc(x, y)`: the probability that a random positive (`y == 1`) has a higher `x` than a random negative, with ties counting as one half. Use average ranks (the rank-sum method) so that it runs fast on large arrays.
2. `leaky_features(X, y, names, threshold=0.9)`: compute each column's strength, $\max(\text{AUC}, 1 - \text{AUC})$. Return a list of `(name, strength rounded to 3 decimals)` for the columns whose strength is at least `threshold`, strongest first.
3. `duplicate_rate(train, test)`: the fraction of test rows that also appear, exactly, among the training rows.
4. `time_overlap(train_times, test_times)`: the fraction of test rows dated on or before the latest training row. A proper split by time gives 0.
5. `majority_baseline(y)`: the accuracy of always predicting the most common class.
--- starter
import numpy as np

def auc(x, y):
    # Placeholder: this compares positives with the mean, which is not the AUC
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    return float(np.mean(x[y == 1] > x.mean()))

def leaky_features(X, y, names, threshold=0.9):
    return []

def duplicate_rate(train, test):
    return 0.0

def time_overlap(train_times, test_times):
    return 0.0

def majority_baseline(y):
    return float(np.mean(y))
--- solution
import numpy as np

def auc(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y).astype(bool)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inv]   # average 1-based rank, ties shared
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

def leaky_features(X, y, names, threshold=0.9):
    X = np.asarray(X, dtype=float)
    found = []
    for j, name in enumerate(names):
        a = auc(X[:, j], y)
        strength = max(a, 1 - a)
        if strength >= threshold:
            found.append((name, round(strength, 3)))
    return sorted(found, key=lambda item: -item[1])

def duplicate_rate(train, test):
    seen = {tuple(row) for row in np.asarray(train).tolist()}
    rows = np.asarray(test).tolist()
    return sum(tuple(row) in seen for row in rows) / len(rows)

def time_overlap(train_times, test_times):
    latest = np.max(train_times)
    return float(np.mean(np.asarray(test_times) <= latest))

def majority_baseline(y):
    p = float(np.mean(y))
    return max(p, 1 - p)
--- tests
import numpy as np
def brute_auc(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y)
    pos, neg = x[y == 1], x[y == 0]
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
assert abs(auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-12, "The classic four-point example has AUC 0.75"
assert abs(auc([0.5, 0.5], [0, 1]) - 0.5) < 1e-12, "A tie between a positive and a negative counts as one half"
rng = np.random.default_rng(3)
yy = rng.integers(0, 2, 300)
xx = np.round(rng.normal(size=300) + yy, 1)
assert abs(auc(xx, yy) - brute_auc(xx, yy)) < 1e-12, "auc must match the pairwise definition, ties included"
def make_takehome(seed, clean):
    rng = np.random.default_rng(seed)
    n = 2000
    tenure = rng.exponential(24, n)
    spend = rng.lognormal(3, 0.6, n)
    tickets = rng.poisson(1.5, n)
    logit = -2.2 - 0.03 * tenure + 0.45 * tickets + 0.004 * spend
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    days = rng.uniform(0, 365, n)
    if clean:
        X = np.column_stack([tenure, spend, tickets])
        order = np.argsort(days)
        X, y, days = X[order], y[order], days[order]
        return X[:1600], y[:1600], days[:1600], X[1600:], y[1600:], days[1600:], ['tenure', 'spend', 'tickets']
    refund = y * (rng.random(n) < 0.97) + (1 - y) * (rng.random(n) < 0.01)
    order = np.argsort(y, kind='stable')
    cid = np.empty(n)
    cid[order] = np.arange(n)
    X = np.column_stack([cid, tenure, spend, tickets, refund])
    idx = rng.permutation(n)
    tr, te = idx[:1600], idx[1600:]
    Xte, yte, dte = X[te].copy(), y[te].copy(), days[te].copy()
    Xte[:40], yte[:40], dte[:40] = X[tr[:40]], y[tr[:40]], days[tr[:40]]
    return X[tr], y[tr], days[tr], Xte, yte, dte, ['customer_id', 'tenure', 'spend', 'tickets', 'refund_issued']
Xtr, ytr, dtr, Xte, yte, dte, names = make_takehome(0, clean=False)
leaks = leaky_features(Xtr, ytr, names)
assert [name for name, _ in leaks] == ['customer_id', 'refund_issued'], "Two planted leaks: an ID assigned after sorting by outcome, and a refund recorded after cancelling. Strongest first"
assert all(isinstance(s, float) and 0.9 <= s <= 1 for _, s in leaks), "Report each strength as max(AUC, 1 - AUC), rounded to 3 decimals"
assert leaky_features(-Xtr, ytr, names)[0][0] == 'customer_id', "A feature that predicts the label in reverse is just as leaky"
assert abs(duplicate_rate(Xtr, Xte) - 0.1) < 1e-12, "40 of the 400 test rows were copied from the training data"
assert time_overlap(dtr, dte) > 0.95, "A random split puts almost every test row before the latest training row"
assert abs(majority_baseline(ytr) - max(ytr.mean(), 1 - ytr.mean())) < 1e-12 and majority_baseline([0, 0, 0, 1]) == 0.75 and abs(majority_baseline([1, 1, 0]) - 2 / 3) < 1e-12, "The majority baseline is the share of the most common class"
cXtr, cytr, cdtr, cXte, cyte, cdte, cnames = make_takehome(1, clean=True)
assert leaky_features(cXtr, cytr, cnames) == [] and duplicate_rate(cXtr, cXte) == 0 and time_overlap(cdtr, cdte) == 0, "A clean dataset split by time should pass every check"
ten = [0] * 7 + [1] * 3
small = np.column_stack([[1, 2, 3, 4, 5, 6, 8, 7, 9, 10], [10, 9, 8, 7, 6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6, 7, 1, 2, 3]])
assert leaky_features(small, ten, ['late', 'reversed', 'fine']) == [('reversed', 1.0), ('late', 0.952)], "One pair of 21 is out of order in 'late', so its AUC is 20/21 = 0.952 to 3 decimals; 'reversed' separates the classes perfectly and comes first"
assert leaky_features(small, ten, ['late', 'reversed', 'fine'], threshold=1.0) == [('reversed', 1.0)], "A strength equal to the threshold counts"
assert time_overlap([1, 5, 3], [4, 5, 6, 7, 8]) == 0.4, "The latest training row is day 5, and 2 of the 5 test rows fall on or before it"
--- hint
For `auc`, `np.unique(x, return_inverse=True, return_counts=True)` gives each distinct value's count. The average 1-based rank of a group of tied values is its cumulative count minus `(count - 1) / 2`. Then the AUC is `(sum of the positives' ranks - n_pos(n_pos + 1)/2) / (n_pos × n_neg)`. For `duplicate_rate`, turn each training row into a tuple and put them in a set.
:::

:::quiz
Q: Your churn model scores an AUC of 0.99 on the take-home data. What's the best first step?
+ Look for leakage, starting with features that are nearly perfect on their own
- Submit it, because a high score is what graders want
- Tune it further to reach 1.0
E: Real churn problems are rarely that easy. A near-perfect score usually means the label has leaked into the features.

Q: The data covers two years, and the brief says the model will predict next month's cancellations. How should you split it?
+ By time: train on earlier months and test on later ones
- At random, so that both sets look alike
- Alphabetically by customer name
E: A random split lets the model learn from the future, which it can't do once it's deployed.

Q: The brief says "about four hours". Which submission is likely to do best?
+ A tidy four-hour solution with a baseline, honest validation and clear next steps
- A twenty-five-hour solution trying every model you know
- A notebook that only runs on your own machine
E: Graders judge judgement and scope. Overrunning the budget is often noticed and seldom rewarded.

Q: 95% of customers don't cancel. What should you report next to your model's accuracy? (Select all that apply.)
+ The accuracy of always predicting "no cancellation", which is 95%
+ Metrics that focus on the rare class, such as precision, recall or the area under the precision–recall curve
- The training accuracy alone
E: The majority baseline shows whether the model learned anything, and rare-class metrics show how useful it is.
:::
