---
id: gaussian-processes
title: Gaussian Processes and Bayesian Optimisation
summary: Priors over functions. Kernels and length-scales, the GP posterior in closed form, learning hyperparameters from the marginal likelihood, scaling limits, and Bayesian optimisation for tuning expensive models.
minutes: 22
xp: 100
tags: gaussian processes, kernels, bayesian optimisation, hyperparameter tuning
---

Bayesian linear regression puts a distribution over a weight vector. A **Gaussian process** goes further and puts a distribution directly over **functions**, with no fixed number of parameters. The result is a flexible regressor that knows where it's uncertain, and the engine behind Bayesian optimisation, which tunes everything from hyperparameters to chemical experiments.

## A distribution over functions

A GP says: for any finite set of inputs $x_1, \dots, x_n$, the function values $f(x_1), \dots, f(x_n)$ are jointly Gaussian, with mean $m(x)$ (usually 0) and covariance given by a **kernel** $k(x, x')$. The kernel encodes your assumptions about the function. The most common, the **RBF** (squared exponential) kernel,

$$k(x, x') = s^2 \exp\!\Big(-\frac{(x - x')^2}{2\ell^2}\Big),$$

says nearby inputs have similar outputs. The **length-scale** $\ell$ sets how far "nearby" reaches (short means wiggly functions, long means smooth ones) and $s^2$ sets the typical amplitude. Other kernels encode periodicity, linear trends or rougher functions (the Matérn family), and kernels can be added and multiplied to combine assumptions.

## The posterior in closed form

Observe noisy targets $y$ at training inputs $X$, with noise variance $\sigma^2$. Let $K = k(X, X) + \sigma^2 I$ and $k_*$ be the vector of kernel values between a test input $x_*$ and the training inputs. The posterior at $x_*$ is Gaussian with

$$\begin{aligned} \mu(x_*) &= k_*^\top K^{-1} y \\ \text{var}(x_*) &= k(x_*, x_*) - k_*^\top K^{-1} k_* \end{aligned}$$

The behaviour is intuitive: near the data, the mean follows the observations and the variance is small; far away, the mean reverts to the prior (zero) and the variance returns to the prior's $s^2$.

## Learning the kernel

The kernel's hyperparameters ($\ell$, $s^2$, $\sigma^2$) are learned by maximising the **log marginal likelihood**:

$$\log p(y \mid X) = -\tfrac12 y^\top K^{-1} y - \tfrac12 \log\lvert K\rvert - \tfrac n2 \log 2\pi.$$

The first term rewards fitting the data; the second penalises complexity. This built-in Occam's razor keeps the GP from choosing a length-scale so short that it interpolates noise.

## Costs and limits

Exact GP inference solves an $n \times n$ system: $O(n^3)$ time and $O(n^2)$ memory, so exact GPs top out around tens of thousands of points. **Sparse GPs** summarise the data with $m \ll n$ inducing points for $O(nm^2)$ cost. GPs also struggle with very high-dimensional inputs like raw images, where a hand-chosen distance in pixel space means little; deep kernel learning feeds learned features into the kernel.

A theoretical link worth knowing: a neural network with one infinitely wide hidden layer and random weights is a Gaussian process (Neal, 1996), and the result extends to deep networks. The neural tangent kernel from the Learning Theory module is a cousin of this idea.

## Bayesian optimisation

Suppose each evaluation is expensive: training a model with a given learning rate and depth takes hours. **Bayesian optimisation** spends a little computation to choose each experiment carefully:

1. Fit a GP to the results so far (hyperparameters → validation score).
2. Use an **acquisition function** to pick the next point, trading off a high predicted mean (**exploitation**) against high uncertainty (**exploration**). Common choices: **expected improvement** over the best result so far, and the **upper confidence bound** $\mu(x) + \kappa\,\sigma(x)$.
3. Evaluate, add the result, repeat.

It typically finds good settings in far fewer trials than grid or random search when there are a handful of continuous hyperparameters. Tools such as Optuna (whose default sampler is the closely related tree-structured Parzen estimator), Ax and BoTorch put this into practice. With many cheap parallel trials, random search or Hyperband-style early stopping can be just as good.

:::exercise
id: gp-regression
title: Gaussian process regression
--- prompt
Write `rbf(a, b, length=1.0, var=1.0)` for 1-D input arrays `a` and `b`, returning the matrix $K_{ij} = s^2 \exp(-(a_i - b_j)^2 / (2\ell^2))$; and `gp_posterior(x_train, y_train, x_test, length=1.0, var=1.0, noise=1e-6)` returning the posterior `(mean, std)` arrays at the test inputs, using the formulas in the lesson. Clip tiny negative variances to 0 before taking the square root.
--- starter
import numpy as np

def rbf(a, b, length=1.0, var=1.0):
    return np.zeros((len(a), len(b)))

def gp_posterior(x_train, y_train, x_test, length=1.0, var=1.0, noise=1e-6):
    x_test = np.asarray(x_test, dtype=float)
    return np.zeros(len(x_test)), np.ones(len(x_test))
--- solution
import numpy as np

def rbf(a, b, length=1.0, var=1.0):
    a = np.asarray(a, dtype=float)[:, None]
    b = np.asarray(b, dtype=float)[None, :]
    return var * np.exp(-((a - b) ** 2) / (2 * length ** 2))

def gp_posterior(x_train, y_train, x_test, length=1.0, var=1.0, noise=1e-6):
    x_train = np.asarray(x_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    x_test = np.asarray(x_test, dtype=float)
    K = rbf(x_train, x_train, length, var) + noise * np.eye(len(x_train))
    Ks = rbf(x_test, x_train, length, var)
    mean = Ks @ np.linalg.solve(K, y_train)
    v = var - np.sum(Ks * np.linalg.solve(K, Ks.T).T, axis=1)
    return mean, np.sqrt(np.maximum(v, 0.0))
--- tests
import numpy as np
xs = np.array([-3.0, -1.0, 0.0, 2.0, 4.0])
ys = np.sin(xs)
assert np.allclose(rbf([0.0], [0.0, 1.0], length=1.0, var=2.0), [[2.0, 2.0 * np.exp(-0.5)]]), "Check the RBF formula"
m, s = gp_posterior(xs, ys, xs)
assert np.allclose(m, ys, atol=1e-3), "With almost no noise, the posterior mean passes through the training points"
assert np.all(s < 1e-2), "…and the uncertainty at the training points is almost zero"
m_far, s_far = gp_posterior(xs, ys, [50.0], var=2.0)
assert abs(m_far[0]) < 1e-6 and abs(s_far[0] - np.sqrt(2.0)) < 1e-6, "Far from the data, the GP reverts to its prior: mean 0, std = sqrt(var)"
_, s_short = gp_posterior([0.0, 2.0], [1.0, 1.0], [1.0], length=0.3)
_, s_long = gp_posterior([0.0, 2.0], [1.0, 1.0], [1.0], length=2.0)
assert s_short[0] > 0.9 and s_long[0] < 0.3, "A short length-scale leaves the gap between points uncertain; a long one fills it in"
assert np.isclose(rbf([0.0], [1.0], length=2.0)[0, 0], np.exp(-1 / 8)), "Divide the squared distance by twice the squared length-scale"
m_noisy, s_noisy = gp_posterior([0.0], [1.0], [0.0], noise=0.5)
assert np.isclose(m_noisy[0], 1 / 1.5) and np.isclose(s_noisy[0], np.sqrt(1 - 1 / 1.5)), "Noise is added to the diagonal of K, so the mean only goes part of the way to a noisy point"
assert gp_posterior(xs, ys, np.linspace(-3, 4, 9))[1].shape == (9,), "Return one standard deviation per test point"
--- hint
Build `K = rbf(x_train, x_train) + noise * I` and `Ks = rbf(x_test, x_train)`. The mean is `Ks @ solve(K, y)`. The variance at each test point is `var` minus the diagonal of `Ks @ inv(K) @ Ks.T`; computing just that diagonal with `np.sum(Ks * solve(K, Ks.T).T, axis=1)` avoids building the full matrix.
:::

:::quiz
Q: What does shrinking the RBF kernel's length-scale do to functions drawn from the GP?
+ Makes them wigglier, varying over shorter distances
- Makes them smoother
- Changes only their amplitude
E: The length-scale sets how far apart two inputs must be before their outputs become nearly independent.

Q: Far from all training data, a zero-mean GP's prediction…
+ Reverts to mean 0 with the prior's full variance
- Extrapolates the last trend indefinitely
- Has zero variance
E: With no nearby data, the posterior equals the prior.

Q: Why is exact GP regression hard to scale to millions of points?
+ It needs an n × n kernel matrix and an O(n³) solve
- Kernels can't be computed for large n
- GPs need labelled test data
E: Sparse approximations with inducing points reduce the cost to O(nm²).

Q: In Bayesian optimisation, what is the acquisition function's job?
+ Choose which point to evaluate next
- Train the final model on all the points that have been evaluated so far
- Compute the exact optimum directly
E: It balances high predicted value against high uncertainty. Expected improvement and upper confidence bounds trade exploitation against exploration.
:::
