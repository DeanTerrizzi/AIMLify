---
id: regularization
title: "Regularisation: L1, L2 and Early Stopping"
summary: Penalising complexity with ridge and lasso, why L1 gives sparse models, early stopping, and regularisation as a prior.
minutes: 18
xp: 70
tags: regularisation, ridge, lasso, early stopping
---

Regularisation is any change that makes a model generalise better at the cost of fitting the training data a little worse. It's the main lever against variance, and every modern model uses several forms of it at once.

## Ridge (L2)

Add the squared length of the weights to the loss:

$$L(w) = \frac{1}{n}\lVert Xw - y\rVert^2 + \lambda\lVert w\rVert_2^2.$$

Large weights now cost something, so the model prefers smooth explanations spread across many features. The solution still has a closed form,

$$\hat w = (X^\top X + n\lambda I)^{-1}X^\top y,$$

and the added $n\lambda I$ makes the matrix invertible even when features are collinear: ridge always has a unique answer. In neural networks the same idea is called **weight decay**. Two details matter in practice: standardise the features first (the penalty treats all weights alike), and don't penalise the intercept.

## Lasso (L1)

Penalise the absolute values instead:

$$L(w) = \frac{1}{2n}\lVert Xw - y\rVert^2 + \lambda\lVert w\rVert_1.$$

The L1 penalty drives many weights to **exactly zero**, so lasso performs feature selection automatically. Geometrically, the L1 ball has corners on the axes, and the optimum tends to land on a corner where some coordinates are zero. With correlated features, lasso tends to pick one and drop the rest, while ridge shares the weight. **Elastic net** mixes both penalties.

:::widget regularization
:::

## Choosing λ

$\lambda = 0$ is unregularised; a huge $\lambda$ shrinks everything to zero (high bias). Choose it by validation or cross-validation, searching on a log scale ($10^{-4}, 10^{-3}, \dots, 10^{2}$).

## Regularisation as a prior

From a Bayesian view, ridge regression is maximum a posteriori (MAP) estimation with a Gaussian prior on the weights, and lasso is MAP with a Laplace prior. "Regularise" means "believe, before seeing data, that weights are probably small". That connection explains why regularisation helps most when data is scarce: the prior matters less as evidence piles up.

## Other regularisers

- **Early stopping**: stop training when validation loss stops improving. For gradient descent on linear models it behaves much like L2.
- **Dropout**: randomly zero activations during training (Neural Networks module).
- **Data augmentation**: train on transformed copies (flips, crops, paraphrases) so the model learns invariances.
- **Smaller models and simpler features**: the bluntest tool, and often the right one.

:::callout interview Interview insight
"Why does L1 produce sparse solutions and L2 doesn't?" Draw the picture: the error contours touch the diamond-shaped L1 constraint at a corner (on an axis) far more often than the round L2 ball. Then add the gradient view: L1's gradient has constant size $\lambda$ no matter how small the weight, so it pushes all the way to zero, while L2's gradient $2\lambda w$ fades as the weight shrinks.
:::

:::exercise
id: reg-ridge
title: Ridge regression with an unpenalised intercept
--- prompt
Write `ridge_fit(X, y, lam)` that returns `(b, w)`: an intercept and weights minimising $\frac{1}{n}\lVert y - Xw - b\rVert^2 + \lambda\lVert w\rVert^2$. Centre `X` and `y` first (so the intercept isn't penalised), solve $(X_c^\top X_c + n\lambda I)w = X_c^\top y_c$, and recover $b = \bar y - \bar x^\top w$.
--- starter
import numpy as np

def ridge_fit(X, y, lam):
    X = np.asarray(X, dtype=float)
    return 0.0, np.zeros(X.shape[1])
--- solution
import numpy as np

def ridge_fit(X, y, lam):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    w = np.linalg.solve(Xc.T @ Xc + n * lam * np.eye(d), Xc.T @ yc)
    return float(ym - xm @ w), w
--- tests
import numpy as np
rng = np.random.default_rng(2)
X = rng.normal(size=(200, 4))
y = 3.0 + X @ np.array([1.0, -2.0, 0.0, 0.5]) + rng.normal(0, 0.3, 200)
b0, w0 = ridge_fit(X, y, 0.0)
A = np.column_stack([np.ones(200), X])
ols = np.linalg.lstsq(A, y, rcond=None)[0]
assert np.allclose(np.r_[b0, w0], ols, atol=1e-8), "With λ = 0, ridge equals ordinary least squares"
b1, w1 = ridge_fit(X, y, 1.0)
assert np.linalg.norm(w1) < np.linalg.norm(w0), "A larger λ should shrink the weights"
assert abs(b1 - y.mean() + X.mean(axis=0) @ w1) < 1e-9, "The intercept is ȳ − x̄·w and is not shrunk"
b2, w2 = ridge_fit(X, y, 1e6)
assert np.allclose(w2, 0, atol=1e-4) and abs(b2 - y.mean()) < 1e-3, "A huge λ shrinks the weights to 0, leaving the mean"
--- hint
`Xc = X - X.mean(axis=0)`, `yc = y - y.mean()`, then `np.linalg.solve(Xc.T @ Xc + n * lam * np.eye(d), Xc.T @ yc)`.
:::

:::quiz
Q: Which penalty tends to set some weights exactly to zero?
+ L1 (lasso)
- L2 (ridge)
- Neither
E: L1's constant-size gradient and corner-shaped constraint produce exact zeros.

Q: Why should you standardise features before ridge or lasso?
+ The penalty treats every weight the same, so feature scales would decide which weights get shrunk
- Standardising makes the model linear
- Regularisation only works on features between 0 and 1
E: A feature measured in kilometres needs a weight 1,000 times bigger than the same feature in metres, so it would be punished far more.

Q: Ridge regression corresponds to MAP estimation with which prior on the weights?
- Uniform
+ Gaussian
- Laplace
E: A Gaussian prior's log-density is a negative squared norm, which is the L2 penalty. A Laplace prior gives L1.

Q: Which of these act as regularisers? (Select all that apply.)
+ Early stopping
+ Data augmentation
+ Dropout
- Training for more epochs
E: Training longer generally increases fitting, which is the opposite of regularisation.
:::
