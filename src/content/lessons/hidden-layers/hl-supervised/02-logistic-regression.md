---
id: logistic-regression
title: Logistic Regression and Classification
summary: Turning scores into probabilities with the sigmoid, the cross-entropy loss and its clean gradient, decision boundaries, and softmax for many classes.
minutes: 20
xp: 70
tags: classification, logistic regression, softmax
---

Despite its name, logistic regression is a **classifier**, and one of the most widely deployed models in industry. Credit scoring, click prediction and medical risk scores often run on it, because it's fast, well calibrated and easy to explain.

## From scores to probabilities

Start with a linear score, the **logit**, $z = w^\top x + b$, which can be any real number. Squash it into $(0, 1)$ with the **sigmoid**:

$$\hat p = \sigma(z) = \frac{1}{1 + e^{-z}}.$$

The logit has a meaning of its own: it's the log-odds, $z = \log\frac{\hat p}{1 - \hat p}$. Each unit increase in $x_j$ adds $w_j$ to the log-odds, multiplying the odds by $e^{w_j}$.

## The loss and its gradient

Training minimises binary cross-entropy (the negative log-likelihood you derived in the Probability module):

$$L(w) = -\frac{1}{n}\sum_i \Big[y_i \log \hat p_i + (1 - y_i)\log(1 - \hat p_i)\Big].$$

Its gradient is beautifully simple:

$$\nabla_w L = \frac{1}{n} X^\top(\hat p - y).$$

Prediction minus truth, weighted by the inputs: the same form as linear regression. The loss is convex, so gradient descent reliably finds the minimum. There's no closed form, so we always iterate.

:::callout warning Why not squared error?
Squared error on sigmoid outputs makes a non-convex loss with tiny gradients whenever the model is confidently wrong: exactly when it most needs to learn. Cross-entropy punishes confident mistakes hard. Predicting 0.01 for a true positive costs $-\ln 0.01 \approx 4.6$.
:::

## Decision boundaries

Predict class 1 when $\hat p \ge 0.5$, which happens exactly when $w^\top x + b \ge 0$. That's a straight line (a hyperplane in higher dimensions), so plain logistic regression can only draw linear boundaries. Give it engineered features like $x_1^2$, $x_2^2$ and $x_1x_2$ and the boundary can curve. Try it on the circles:

:::widget logistic-regression
{"dataset": "circles"}
:::

The 0.5 threshold is a default, not a law. When missing a fraud costs a hundred times more than a false alarm, lower it. The Evaluating Models Honestly module shows how to choose.

## Separable data and regularisation

If the classes can be split perfectly, the loss keeps decreasing as the weights grow towards infinity, pushing probabilities to exactly 0 and 1. Adding an **L2 penalty** $\lambda\lVert w\rVert^2$ stops this and gives better-calibrated probabilities. scikit-learn's `LogisticRegression` applies L2 by default (its `C` parameter is the inverse of the penalty strength).

## Many classes: softmax

For $K$ classes, compute one logit per class, $z_k = w_k^\top x + b_k$, and normalise with the **softmax**:

$$\hat p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}.$$

The loss is the negative log-probability of the true class. Softmax regression is exactly the final layer of almost every neural-network classifier, and of every language model, where the classes are the tokens of the vocabulary.

:::exercise
id: logreg-gd
title: Logistic regression from scratch
--- prompt
Write `fit_logistic(X, y, lr=0.5, steps=2000)` that trains weights `w` (including an intercept as the first entry; add a column of ones yourself) by full-batch gradient descent on the mean binary cross-entropy, starting from zeros. Then write `predict_proba(w, X)` that returns probabilities. Use a numerically safe sigmoid.
--- starter
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def fit_logistic(X, y, lr=0.5, steps=2000):
    X = np.asarray(X, dtype=float)
    return np.zeros(X.shape[1] + 1)

def predict_proba(w, X):
    X = np.asarray(X, dtype=float)
    return np.full(len(X), 0.5)
--- solution
import numpy as np

def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))

def fit_logistic(X, y, lr=0.5, steps=2000):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    A = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(A.shape[1])
    for _ in range(steps):
        p = sigmoid(A @ w)
        w -= lr * A.T @ (p - y) / len(y)
    return w

def predict_proba(w, X):
    X = np.asarray(X, dtype=float)
    return sigmoid(np.column_stack([np.ones(len(X)), X]) @ w)
--- tests
import numpy as np
rng = np.random.default_rng(0)
n = 600
X = rng.normal(size=(n, 2))
true_w = np.array([-0.5, 2.0, -1.5])
p_true = 1 / (1 + np.exp(-(true_w[0] + X @ true_w[1:])))
y = (rng.random(n) < p_true).astype(float)
w = fit_logistic(X, y)
assert w.shape == (3,), "Return the intercept and one weight per feature"
assert np.allclose(w, true_w, atol=0.4), f"Weights should be near the truth {true_w}, got {np.round(w, 2)}"
p = predict_proba(w, X)
assert p.min() >= 0 and p.max() <= 1, "Probabilities must lie in [0, 1]"
assert np.mean((p > 0.5) == (y == 1)) > 0.75, "Training accuracy should be well above chance"
grad = np.column_stack([np.ones(n), X]).T @ (p - y) / n
assert np.linalg.norm(grad) < 1e-3, "At convergence the gradient should be close to zero"
--- hint
Each step: `p = sigmoid(A @ w)`, then `w -= lr * A.T @ (p - y) / n`.
:::

:::quiz
Q: A logistic model gives a logit of 0. What probability does it predict?
= 0.5
E: σ(0) = 1/(1 + 1) = 0.5.

Q: A feature's coefficient is ln 2. By what factor do the odds of class 1 change when that feature increases by one unit?
= 2
E: The log-odds rise by ln 2, so the odds are multiplied by e^(ln 2) = 2.

Q: What shape is logistic regression's decision boundary on the raw features?
+ A straight line (a hyperplane)
- A circle
- Any shape, depending on the data
E: The boundary is where w·x + b = 0, which is linear. Curves need engineered features or a nonlinear model.

Q: Which statements about softmax are true? (Select all that apply.)
+ Its outputs are positive and sum to 1
+ It is the output layer of most neural-network classifiers and language models
- It can only handle two classes
+ Adding the same constant to every logit doesn't change its output
E: Shift invariance is why implementations subtract the largest logit for numerical stability.
:::
