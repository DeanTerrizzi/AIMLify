---
id: gradient-descent
title: Gradient Descent
summary: The algorithm that trains almost every model. Step downhill, pick a learning rate, and know when it converges, crawls or blows up.
minutes: 18
xp: 70
tags: optimisation, gradient descent, learning rate
---

You're in a small boat on a murky lake, looking for its deepest point. You can't see the bottom, but a weighted line tells you how deep the water is here, and a little way to each side. A sensible plan: row a short distance in the direction that gets deeper fastest, measure again, repeat. That is **gradient descent**, and with a few upgrades it trains everything from logistic regression to the largest language models.

## The update rule

Start from some parameters $w_0$ and repeat:

$$w_{t+1} = w_t - \eta\, \nabla L(w_t).$$

The **learning rate** $\eta$ (eta) sets the step size. Each step moves against the gradient, the direction in which the loss falls fastest.

## Choosing the learning rate

The learning rate is the most important hyperparameter you'll tune:

- **Too small:** every step is safe but tiny, and training crawls.
- **About right:** the loss falls quickly and settles.
- **Too large:** steps overshoot the valley, bounce from wall to wall and can **diverge** to infinity (or NaN in practice).

For the bowl $L(w) = w^2$ the gradient is $2w$, so one step gives $w_{t+1} = (1 - 2\eta)\,w_t$. That shrinks toward 0 when $|1 - 2\eta| < 1$, meaning $0 < \eta < 1$, and blows up when $\eta > 1$. Real losses aren't bowls, but the same story holds locally: the steepest direction limits how big a step you can safely take.

:::widget gradient-descent
{"surface": "valley", "lr": 0.4, "steps": 60}
:::

## Why narrow valleys are slow

On the narrow valley above, the loss is steep across the valley and nearly flat along it. A learning rate small enough to stay stable in the steep direction makes almost no progress in the flat one, so the path zig-zags. The ratio of the steepest to the shallowest curvature (the **condition number**) controls how slow plain gradient descent is. Two cures come up again and again:

- **Rescale the inputs**, by standardising features, so the loss surface is rounder.
- **Use a smarter optimiser.** Momentum and Adam, in the Neural Networks module, adapt to the shape of the valley.

## Batch, stochastic and mini-batch

The true gradient averages over every training example, which is expensive when there are millions. In practice we estimate it on a small random **mini-batch** (typically 32 to a few thousand examples):

| Variant | Gradient from | Character |
|---|---|---|
| Batch | All examples | Exact but slow per step |
| Stochastic (SGD) | One example | Very noisy, cheap |
| Mini-batch | A small random batch | The standard compromise, and efficient on GPUs |

One pass through the whole training set is an **epoch**. The noise in mini-batch gradients isn't only a nuisance: it can help a model escape poor regions of the loss surface.

## Knowing when to stop

Watch the loss curve. Typical stopping rules: a fixed budget of epochs, the loss changing by less than a tolerance, or (best for generalisation) **early stopping**: stop when the loss on a validation set stops improving. The Training Run Doctor game in Interview Prep teaches you to read these curves at a glance.

:::exercise
id: gd-linear-regression
title: Train linear regression with gradient descent
--- prompt
Write `gd_fit(X, y, lr, steps)` that fits weights `w` (no separate bias; assume `X` already contains a column of ones if needed) by full-batch gradient descent on the mean squared error $L(w) = \frac{1}{n}\lVert Xw - y\rVert^2$, starting from zeros. Its gradient is $\frac{2}{n}X^\top(Xw - y)$. Return the final `w`.
--- starter
import numpy as np

def gd_fit(X, y, lr=0.1, steps=1000):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    return w
--- solution
import numpy as np

def gd_fit(X, y, lr=0.1, steps=1000):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        grad = 2.0 / n * X.T @ (X @ w - y)
        w -= lr * grad
    return w
--- tests
import numpy as np
rng = np.random.default_rng(3)
x = rng.uniform(-1, 1, 300)
X = np.column_stack([np.ones(300), x])
y = 0.5 + 2.0 * x + rng.normal(0, 0.1, 300)
w = gd_fit(X, y, lr=0.2, steps=2000)
w_exact = np.linalg.lstsq(X, y, rcond=None)[0]
assert w.shape == (2,), "Return one weight per column of X"
assert np.allclose(w, w_exact, atol=1e-4), "Gradient descent should converge to the least-squares solution"
w_short = gd_fit(X, y, lr=0.2, steps=3)
assert np.linalg.norm(w_short - w_exact) > 0.05, "After only 3 steps the weights should not have converged yet"
assert np.allclose(gd_fit([[1.0], [1.0]], [1.0, 3.0], lr=0.1, steps=1), [0.4]), "From w = 0 the gradient is (2/2) × (-1 - 3) = -4, so one step with lr = 0.1 gives 0.4"
--- hint
Inside the loop: `grad = 2 / n * X.T @ (X @ w - y)`, then `w -= lr * grad`.
:::

:::quiz
Q: For L(w) = w², gradient descent gives w_{t+1} = (1 − 2η) w_t. What is the largest learning rate for which it still converges? (Enter the boundary value.)
= 1
E: Convergence needs |1 − 2η| < 1, i.e. 0 < η < 1. At η = 1 it oscillates forever; above it, it diverges.

Q: Your loss jumps around and then becomes NaN after a few hundred steps. What is the most likely cause?
+ The learning rate is too high
- The learning rate is too low
- The model is too small
E: Overshooting steps that grow until they overflow are the signature of a learning rate that is too large.

Q: Why do we train on mini-batches instead of the full dataset at every step?
+ Each step is far cheaper, and the noisy gradient is still a good estimate
- Mini-batches give the exact gradient
- Full-batch gradients cannot be computed on GPUs
E: Mini-batch gradients are unbiased estimates of the full gradient at a fraction of the cost.

Q: What is one epoch?
- One gradient step
+ One full pass through the training data
- One evaluation on the test set
E: With 10,000 examples and batches of 100, one epoch is 100 steps.
:::
