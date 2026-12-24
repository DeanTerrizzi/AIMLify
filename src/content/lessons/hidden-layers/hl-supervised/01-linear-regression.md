---
id: linear-regression
title: Linear Regression
summary: Many features, the normal equations, interpreting coefficients, R², and the assumptions that decide when you can trust them.
minutes: 20
xp: 70
tags: regression, least squares, linear models
---

Linear regression is the first model to try on almost any numeric prediction problem. It's fast, interpretable and hard to beat when data is limited, and it's the building block of neural networks, whose layers are linear regressions joined by nonlinearities.

## The model

With $d$ features, a prediction is a weighted sum plus an intercept:

$$\hat y = w_1 x_1 + w_2 x_2 + \cdots + w_d x_d + b = w^\top x + b.$$

Stack the examples into a matrix $X$ (one row per example, plus a column of ones for the intercept) and all predictions are $\hat y = Xw$.

## The normal equations

Minimising the squared error $\lVert Xw - y\rVert^2$ and setting the gradient $2X^\top(Xw - y)$ to zero gives the **normal equations**:

$$X^\top X\, w = X^\top y \quad\Longrightarrow\quad \hat w = (X^\top X)^{-1}X^\top y.$$

In practice, solve the system (or use a QR or SVD-based least-squares routine) rather than forming the inverse. When $d$ is in the millions, as in large sparse problems, gradient descent takes over.

:::widget linear-regression
:::

## Reading the coefficients

Each $w_j$ is the expected change in $\hat y$ when $x_j$ increases by one unit **with the other features held fixed**. Two cautions:

- **Scale.** A coefficient's size depends on the feature's units. Standardise the features if you want to compare importance.
- **Correlated features.** If two features move together (house size in m² and number of rooms), the model can trade weight between them almost freely, and individual coefficients become unstable, with large standard errors and even flipped signs. This is **multicollinearity**. Predictions can still be fine; interpretation suffers.

Coefficients describe association, not cause. "Customers with premium plans spend more" doesn't mean upgrading someone makes them spend more.

## How good is the fit? R²

The coefficient of determination compares your model with simply predicting the mean:

$$R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2}.$$

$R^2 = 1$ is a perfect fit; $R^2 = 0$ is no better than the mean. On test data it can even be negative. Always report it on held-out data: adding features never lowers the training $R^2$, even when they're pure noise.

## Assumptions, and when they matter

Classic regression theory assumes a linear relationship, independent errors, constant error variance and roughly normal errors. You don't need all of them just to *predict*, but they matter for confidence intervals and significance tests on coefficients. When the relationship is curved, add features: transformations like $\log x$ or $x^2$, or interactions like $x_1 x_2$. The model is still "linear" because it's linear in the weights.

:::callout interview Interview insight
"What happens to linear regression if you duplicate a feature?" $X^\top X$ becomes singular, so there's no unique solution: the weight can be split between the copies in infinitely many ways. Libraries return one solution, typically via the pseudo-inverse, and regularisation (next lessons) makes it unique.
:::

:::exercise
id: linreg-normal-equations
title: Multiple regression with the normal equations
--- prompt
Write `fit_ols(X, y)` that adds an intercept column to `X` and returns the weight vector `[b, w_1, …, w_d]` by solving the normal equations with `np.linalg.solve`. Then write `r2_score(y, y_hat)`.
--- starter
import numpy as np

def fit_ols(X, y):
    X = np.asarray(X, dtype=float)
    return np.zeros(X.shape[1] + 1)

def r2_score(y, y_hat):
    return 0.0
--- solution
import numpy as np

def fit_ols(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.solve(A.T @ A, A.T @ y)

def r2_score(y, y_hat):
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    return float(1 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2))
--- tests
import numpy as np
rng = np.random.default_rng(7)
X = rng.normal(size=(400, 3))
y = 1.5 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 0.1, 400)
w = fit_ols(X, y)
assert w.shape == (4,), "Return the intercept followed by one weight per feature"
assert np.allclose(w, [1.5, 2.0, -1.0, 0.5], atol=0.03), "Recover the true intercept and weights"
pred = np.column_stack([np.ones(400), X]) @ w
assert r2_score(y, pred) > 0.99, "The fit explains almost all the variance"
assert abs(r2_score(y, np.full(400, y.mean()))) < 1e-12, "Predicting the mean gives R² = 0"
--- hint
Build `A = np.column_stack([np.ones(n), X])`, then `np.linalg.solve(A.T @ A, A.T @ y)`.
:::

:::quiz
Q: A model's squared-error sum is 20 and the total sum of squares around the mean is 80. What is R²?
= 0.75
E: R² = 1 − 20/80 = 0.75.

Q: You add 50 columns of random noise to a regression. What happens to the training R²?
+ It goes up, or stays the same
- It goes down, because the noise hides the real signal
- It is unchanged
E: More features can only reduce training error. Judge features on held-out data.

Q: Two features are almost perfectly correlated. What is the typical symptom?
+ Unstable coefficients
- The model's predictions become useless
- Training becomes impossible
E: Their standard errors are large, and their signs may even flip. Predictions are often fine, but the model can't decide how to split credit between the two features.

Q: Why is "linear regression" still linear when you add an x² feature?
+ It is linear in the weights, even though it is curved in x
- It isn't; it becomes polynomial regression with a different algorithm
- Because x² is approximately linear for small x
E: The fitting problem is still least squares on a design matrix, so the same normal equations apply.
:::
