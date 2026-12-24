---
id: implicit-regularization
title: Implicit Regularisation and the Loss Landscape
summary: How the optimiser itself chooses among solutions. Gradient descent's minimum-norm bias, max-margin convergence, SGD noise, flat versus sharp minima, and the neural tangent kernel.
minutes: 22
xp: 100
tags: implicit regularisation, optimisation, learning theory, ntk
---

An overparameterised model has many settings that fit the training data perfectly, and they generalise very differently. Nobody explicitly told the network which to choose, so the **training algorithm** chose. Understanding that choice, the optimiser's **implicit bias**, is one of the central research threads in deep-learning theory.

## Gradient descent picks the minimum norm

For underdetermined linear least squares, start gradient descent at $w_0 = 0$. Each update $-\eta X^\top(Xw - y)$ is a combination of the rows of $X$, so $w$ never leaves the row space of $X$. Among all exact solutions, the only one in that space is the **minimum-norm** one. No penalty term appears anywhere, yet the result is as if you'd asked for the smallest weights. You'll verify this numerically in the exercise.

## Logistic regression drifts to the max margin

On linearly separable data, the logistic loss can be driven to zero only as the weights grow to infinity. Soudry et al. (2018) showed the *direction* of gradient descent's weights converges to the **maximum-margin** separator, the hard-margin SVM solution, though very slowly. The optimiser, not the loss, decides which separator you get.

## SGD noise and flat minima

Mini-batch gradients are noisy, and the noise scale grows with the ratio of learning rate to batch size. A common view, with both supporting evidence and caveats:

- **Sharp minima**, where the loss rises steeply, are destabilised by the noise; **flat minima**, wide basins, are stable.
- Flat minima tend to generalise better, plausibly because small perturbations of the weights (or the data) barely change the predictions.

Flatness is subtle, though: it depends on how you parameterise the network (rescaling weights can make a minimum look sharper without changing the function), so it isn't a complete explanation. Sharpness-aware minimisation (SAM) deliberately seeks flat regions and often improves generalisation.

## The neural tangent kernel

As networks get infinitely wide (with a particular scaling of the initialisation), their weights barely move during training, and the network behaves like a **linear model in its parameters** around initialisation. Training then becomes kernel regression with the **neural tangent kernel** (NTK), which makes the training dynamics analysable. The caveat is that real networks of practical width do move far enough to **learn features**, which the NTK regime cannot do, and feature learning is much of why deep learning works.

## Edge of stability

Classical theory says the learning rate must be below $2/\lambda_{\max}$ (with $\lambda_{\max}$ the largest Hessian eigenvalue) for stable descent. Cohen et al. (2021) observed that full-batch training typically drives the sharpness *up* until it hovers right at that limit, the **edge of stability**, and keeps making progress there, non-monotonically. It's a good example of the theory racing to catch up with what practitioners see.

:::exercise
id: theory-implicit-bias
title: Gradient descent finds the minimum-norm solution
--- prompt
Write `gd_least_squares(X, y, lr, steps)` that runs gradient descent on $\frac12\lVert Xw - y\rVert^2$ from $w = 0$ and returns $w$. The tests use an underdetermined system (more features than examples) and check that your result fits the data exactly **and** matches the minimum-norm solution `np.linalg.pinv(X) @ y`, even though nothing in the loss asks for a small norm.
--- starter
import numpy as np

def gd_least_squares(X, y, lr=0.01, steps=10000):
    return np.linalg.lstsq(X, y, rcond=None)[0] + 1.0
--- solution
import numpy as np

def gd_least_squares(X, y, lr=0.01, steps=10000):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w -= lr * X.T @ (X @ w - y)
    return w
--- tests
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(10, 50)) / np.sqrt(50)
y = rng.normal(size=10)
w = gd_least_squares(X, y, lr=0.5, steps=20000)
assert np.allclose(X @ w, y, atol=1e-6), "Gradient descent should fit the underdetermined system exactly"
assert np.allclose(w, np.linalg.pinv(X) @ y, atol=1e-6), "…and land on the minimum-norm solution"
other = w + (np.eye(50) - np.linalg.pinv(X) @ X) @ rng.normal(size=50)
assert np.allclose(X @ other, y, atol=1e-6) and np.linalg.norm(other) > np.linalg.norm(w), "Other exact solutions exist, but they all have a larger norm"
--- hint
Each step: `w -= lr * X.T @ (X @ w - y)`, starting from zeros.
:::

:::quiz
Q: Why does gradient descent from zero stay in the row space of X for linear least squares?
+ Every gradient X^T(Xw − y) is a combination of the rows of X
- Because the learning rate is small
- Because the loss is convex
E: Starting at 0 and adding only row-space vectors keeps w in that space, which singles out the minimum-norm solution.

Q: On separable data, gradient descent on the logistic loss converges in direction to…
+ The maximum-margin separator
- A random separator, which depends on the order of the examples
- The perceptron solution
E: The weights grow without bound, but their direction approaches the solution of the hard-margin SVM.

Q: What is a known weakness of using "flatness" to explain generalisation?
+ Flatness can change under reparameterisations that don't change the function
- Flat minima can't be found by SGD
- Flatness is undefined for neural networks
E: Rescaling layers can make an identical function look sharp or flat.

Q: What does the neural tangent kernel regime fail to capture about real networks?
+ Feature learning
- Training by gradient descent
- Any form of generalisation
E: In the NTK limit, the network's internal representations barely change. Practical networks move far from initialisation and learn features, which the linearised view misses.
:::
