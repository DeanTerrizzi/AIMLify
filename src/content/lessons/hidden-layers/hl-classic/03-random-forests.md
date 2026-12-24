---
id: random-forests
title: Bagging and Random Forests
summary: Averaging many unstable models to cut variance, bootstrap samples, random feature subsets, out-of-bag error and feature importance.
minutes: 18
xp: 70
tags: ensembles, random forests, bagging
---

One deep decision tree overfits. A few hundred of them, each trained a little differently and then averaged, make one of the most reliable models in machine learning. **Random forests** are strong out of the box, need little tuning and rarely embarrass you, which is why they're a standard baseline for tabular data.

## Why averaging works

Suppose you average $B$ models whose predictions each have variance $\sigma^2$ and pairwise correlation $\rho$. The average has variance

$$\rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2.$$

Adding more models drives the second term towards zero, but the first term stays. **Averaging only helps as much as the models disagree.** The whole design of random forests is about making trees less correlated.

## Bagging

**Bootstrap aggregating** trains each model on a **bootstrap sample**: $n$ examples drawn with replacement from the $n$ training examples. Each sample leaves out about $1 - (1 - 1/n)^n \approx 1/e \approx 37\%$ of the examples, so every tree sees a slightly different dataset and grows a different shape. Predictions are averaged (regression) or voted (classification).

Bagging helps most with **high-variance, low-bias** models like deep trees. Bagging a stable model such as linear regression barely changes anything.

## Random forests

Bagged trees are still correlated: if one feature is very strong, every tree splits on it first and they all look alike. Random forests add one twist: **at each split, consider only a random subset of the features** (often about $\sqrt{d}$ for classification). Trees are forced to use different features, correlation drops, and the average improves.

## Out-of-bag error

Each tree never saw about 37% of the training data. Predicting each example using only the trees that didn't train on it gives the **out-of-bag (OOB)** estimate of test error, essentially free cross-validation.

## Feature importance, with a warning

Forests report two kinds of importance:

- **Impurity-based**: the total Gini decrease from splits on each feature. It's fast but biased towards features with many distinct values (like IDs).
- **Permutation importance**: shuffle one feature in held-out data and measure how much the score drops. It's slower, but more trustworthy.

Neither one tells you about causation, and correlated features share or steal importance from each other.

:::callout tip Practical defaults
Random forests work well with 300–1,000 trees, no depth limit and the default feature-subset size. More trees never hurt accuracy, only speed. If you're tuning many hyperparameters, you probably want gradient boosting instead.
:::

:::exercise
id: classic-bagging
title: Bagging by hand
--- prompt
Write `bagged_predict(X_train, y_train, X_test, n_models=50, seed=0)`: train `n_models` fully grown `sklearn.tree.DecisionTreeClassifier`s (each with `random_state=0`), each on a bootstrap sample of the training data drawn with `np.random.default_rng(seed)`, and return the majority-vote prediction (labels are 0/1; predict 1 when at least half the trees vote 1).
--- starter
import numpy as np
from sklearn.tree import DecisionTreeClassifier

def bagged_predict(X_train, y_train, X_test, n_models=50, seed=0):
    tree = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
    return tree.predict(X_test)
--- solution
import numpy as np
from sklearn.tree import DecisionTreeClassifier

def bagged_predict(X_train, y_train, X_test, n_models=50, seed=0):
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    rng = np.random.default_rng(seed)
    n = len(X_train)
    votes = np.zeros(len(X_test))
    for _ in range(n_models):
        idx = rng.integers(0, n, n)
        tree = DecisionTreeClassifier(random_state=0).fit(X_train[idx], y_train[idx])
        votes += tree.predict(X_test)
    return (votes / n_models >= 0.5).astype(int)
--- tests
import numpy as np
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
X, y = make_moons(n_samples=600, noise=0.35, random_state=1)
Xtr, ytr, Xte, yte = X[:300], y[:300], X[300:], y[300:]
single = np.mean(DecisionTreeClassifier(random_state=0).fit(Xtr, ytr).predict(Xte) == yte)
bagged = np.mean(bagged_predict(Xtr, ytr, Xte, n_models=60, seed=3) == yte)
assert bagged > single + 0.02, f"Bagging should beat one deep tree on noisy data ({bagged:.3f} vs {single:.3f})"
p = bagged_predict(Xtr, ytr, Xte[:5], n_models=5, seed=0)
assert set(np.unique(p)) <= {0, 1}, "Return 0/1 labels"
one, two = bagged_predict(Xtr, ytr, Xte, n_models=1, seed=0), bagged_predict(Xtr, ytr, Xte, n_models=2, seed=0)
assert np.all(two[one == 1] == 1), "With two trees, one vote is half the votes, so the prediction is 1"
assert np.any(two == 0), "Predict 0 when no tree votes 1"
--- hint
Each round: `idx = rng.integers(0, n, n)` for the bootstrap sample, fit a tree on `X_train[idx]`, add its predictions to a running vote count.
:::

:::quiz
Q: Roughly what fraction of the training examples does a bootstrap sample leave out?
+ About 37%
- About 10%
- About 50%
- None
E: The chance an example is never drawn in n draws is (1 − 1/n)ⁿ ≈ 1/e ≈ 0.37.

Q: What extra randomness do random forests add on top of bagging?
+ Each split considers only a random subset of features
- Each tree uses a random loss function
- Labels are randomly flipped
E: Feature subsampling decorrelates the trees, which is what makes averaging effective.

Q: Averaging many models helps least when the models are…
- Very flexible
+ Highly correlated with each other
- Trained on bootstrap samples
E: The variance floor of an average is ρσ²; correlated models make the same mistakes.

Q: Why can impurity-based feature importance be misleading?
+ It favours features with many distinct values
- It is always zero for numeric features, however useful they are
- It requires a test set
E: Features with many distinct values, such as IDs, offer many split points and can look important by chance. Permutation importance on held-out data is safer.
:::
