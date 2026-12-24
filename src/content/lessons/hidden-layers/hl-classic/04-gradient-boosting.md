---
id: gradient-boosting
title: Gradient Boosting
summary: Building a strong model from shallow trees that each fix the last one's mistakes, the learning rate, and why XGBoost and LightGBM rule tabular data.
minutes: 20
xp: 80
tags: ensembles, boosting, xgboost, lightgbm
---

If you enter a competition on tabular data (rows and columns, like most business data), gradient-boosted trees are the model to beat. XGBoost, LightGBM and CatBoost have powered a large share of winning solutions, and they run in production at countless companies. The idea behind them is short.

## Fixing mistakes, one tree at a time

Random forests train trees independently and average them. Boosting trains them **in sequence**: each new tree is fitted to whatever the current ensemble still gets wrong.

For squared-error regression:

1. Start with a constant prediction $F_0(x) = \bar y$.
2. For $m = 1, \dots, M$:
   - compute the residuals $r_i = y_i - F_{m-1}(x_i)$;
   - fit a small tree $h_m$ to predict $r_i$ from $x_i$;
   - update $F_m(x) = F_{m-1}(x) + \eta\, h_m(x)$.

Each tree is deliberately **weak**, usually shallow (depth 3–8). The **learning rate** (shrinkage) $\eta$, typically 0.01–0.3, stops any single tree from dominating.

:::widget gradient-boosting
{"trees": 5, "lr": 0.3}
:::

## Why "gradient"?

For squared error, the residual $y - F(x)$ is exactly the negative gradient of the loss with respect to the prediction. Replace it with the negative gradient of *any* differentiable loss and the same algorithm works for classification (log loss), ranking and more. Boosting is gradient descent, but in function space: each tree is a step that moves the predictions downhill.

## Controlling overfitting

Unlike a random forest, boosting **can overfit** as trees are added, because each one chases the remaining errors, including noise. The knobs:

- **Number of trees with early stopping**: monitor a validation set and stop when it stops improving.
- **Learning rate**: smaller rates need more trees but usually generalise better.
- **Tree size**: depth or number of leaves.
- **Subsampling**: train each tree on a random fraction of the rows and columns, borrowing the forest's trick.
- **Regularisation** on leaf values (XGBoost's λ and γ).

A reliable recipe: fix a small learning rate (say 0.05), use early stopping to pick the number of trees, then tune depth and subsampling.

## Why the modern libraries are fast

XGBoost and LightGBM add second-order gradient information, histogram-based split finding (bucket each feature into a few hundred bins), native handling of missing values, sparse-data support, and LightGBM's leaf-wise growth. CatBoost handles categorical features carefully to avoid target leakage. XGBoost and LightGBM both run in this app's Python.

Boosting does have a new rival. **Tabular foundation models** such as TabPFN are transformers pretrained on millions of synthetic tables. They read your whole training set as input and predict in one go, with little or no tuning. On small and medium-sized datasets they now often match or beat tuned boosting. Boosted trees remain the practical choice when you have a lot of rows or need fast, cheap predictions.

:::callout interview Interview insight
"Random forest or gradient boosting?" Forests are harder to get badly wrong and parallelise trivially; boosting usually wins on accuracy once tuned, but it's more sensitive to its settings and to label noise. For tabular data, a well-tuned boosted model is the baseline to beat, though pretrained models such as TabPFN now often win on smaller datasets.
:::

:::exercise
id: classic-boosting
title: Gradient boosting with stumps, from scratch
--- prompt
Write `fit_stump(x, r)` that finds the single threshold on 1-D inputs `x` minimising the squared error of predicting the mean of `r` on each side, returning `(threshold, left_value, right_value)`. Then write `boost(x, y, n_trees, lr)` returning a function `predict(x_new)`: start from the mean of `y`, and repeatedly fit a stump to the residuals and add `lr` times its predictions.
--- starter
import numpy as np

def fit_stump(x, r):
    return 0.0, 0.0, 0.0

def boost(x, y, n_trees=100, lr=0.1):
    m = float(np.mean(y))
    return lambda x_new: np.full(len(x_new), m)
--- solution
import numpy as np

def fit_stump(x, r):
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    order = np.argsort(x)
    xs, rs = x[order], r[order]
    best = (xs[0], rs.mean(), rs.mean())
    best_sse = np.inf
    for i in range(1, len(xs)):
        if xs[i] == xs[i - 1]:
            continue
        left, right = rs[:i], rs[i:]
        sse = np.sum((left - left.mean()) ** 2) + np.sum((right - right.mean()) ** 2)
        if sse < best_sse:
            best_sse = sse
            best = ((xs[i - 1] + xs[i]) / 2, left.mean(), right.mean())
    return float(best[0]), float(best[1]), float(best[2])

def boost(x, y, n_trees=100, lr=0.1):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    base = y.mean()
    pred = np.full(len(y), base)
    stumps = []
    for _ in range(n_trees):
        t, a, b = fit_stump(x, y - pred)
        stumps.append((t, a, b))
        pred += lr * np.where(x <= t, a, b)
    def predict(x_new):
        x_new = np.asarray(x_new, dtype=float)
        out = np.full(len(x_new), base)
        for t, a, b in stumps:
            out += lr * np.where(x_new <= t, a, b)
        return out
    return predict
--- tests
import numpy as np
t, a, b = fit_stump([1, 2, 3, 4], [0, 0, 10, 10])
assert (t, a, b) == (2.5, 0.0, 10.0), "The best stump splits between 2 and 3"
rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 200)
y = np.sin(6 * x) + rng.normal(0, 0.1, 200)
mse = lambda f: np.mean((f(x) - y) ** 2)
assert mse(boost(x, y, 200, 0.2)) < mse(boost(x, y, 20, 0.2)) < mse(boost(x, y, 0, 0.2)), "Training error should fall as trees are added"
assert mse(boost(x, y, 300, 0.2)) < 0.02, "With enough stumps the fit should be close to the noise level (0.01)"
assert fit_stump([1, 1, 2, 2], [0, 5, 5, 10]) == (1.5, 2.5, 7.5), "Equal inputs can't be separated, so the only possible split is between 1 and 2"
--- hint
Sort by x, try every split between distinct values, and keep the one with the lowest summed squared error around each side's mean. In `boost`, each stump is fitted to `y - pred`.
:::

:::quiz
Q: In gradient boosting with squared error, what does each new tree fit?
+ The residuals of the current ensemble (the negative gradient)
- The original labels, independently of the other trees
- A random subset of the labels
E: Each tree corrects what the ensemble so far gets wrong.

Q: How does boosting differ from a random forest?
+ Each tree corrects the ones before it
- Boosting uses deeper trees than forests
- Forests can overfit as trees are added; boosting can't
E: A forest's trees are built independently of each other. It's the other way around for overfitting: more trees can hurt boosting, never a forest.

Q: You halve the learning rate. What usually happens to the number of trees you need?
+ It roughly doubles
- It halves, since each step is more accurate
- It stays the same
E: Smaller steps need more of them; the shrinkage acts as a regulariser. Generalisation is often slightly better too.

Q: What is the standard way to pick the number of boosting rounds?
+ Early stopping on a validation set
- Always use 100
- Train until the training error is zero
E: Validation error stops falling (and starts rising) when the model begins fitting noise.
:::
