---
id: multivariate-gaussian
title: The Multivariate Gaussian
summary: The bell curve in many dimensions. Mean vectors, covariance matrices and their ellipses, sampling with a Cholesky factor, and the conditioning formula behind Gaussian processes and Kalman filters.
minutes: 22
xp: 85
tags: probability, gaussian, covariance, conditioning
added: 0.5.0
---

One distribution does more work in machine learning than any other: the **multivariate Gaussian**. It describes weight initialisations, the latent spaces of VAEs, the noise in diffusion models and the predictions of Gaussian processes, and it underlies classic classifiers like LDA. Its properties are elegant: almost everything you can do to it gives back another Gaussian.

## From one dimension to many

A one-dimensional Gaussian has a mean $\mu$ and a variance $\sigma^2$. In $d$ dimensions we need a **mean vector** $\boldsymbol{\mu} \in \mathbb{R}^d$ and a **covariance matrix** $\Sigma \in \mathbb{R}^{d \times d}$, where

$$\Sigma_{ij} = \operatorname{Cov}(x_i, x_j) = \mathbb{E}\big[(x_i - \mu_i)(x_j - \mu_j)\big].$$

The diagonal holds each variable's variance; the off-diagonal entries say how pairs move together. A valid covariance matrix is symmetric and **positive semidefinite** (no direction has negative variance). The density is

$$p(\mathbf{x}) = \frac{1}{\sqrt{(2\pi)^d \det\Sigma}} \exp\!\Big(-\tfrac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})\Big).$$

Don't memorise it. Notice the quantity in the exponent, the squared **Mahalanobis distance** $(\mathbf{x} - \boldsymbol{\mu})^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})$. It measures distance in units of the data's own spread, so points of equal density lie on **ellipses** (ellipsoids in higher dimensions). The eigenvectors of $\Sigma$ point along the ellipse's axes, and the square roots of its eigenvalues give their lengths: the same picture as PCA.

Explore the shape below. Correlation tilts the ellipse; the slice shows what you learn about $y$ once you know $x$.

:::widget gaussian-2d
{}
:::

## Correlation and independence

For two variables, the correlation $\rho = \Sigma_{12} / (\sigma_1\sigma_2)$ lies between −1 and 1. In general, zero correlation does *not* imply independence. For jointly Gaussian variables it does, and it is one of the few places where the two notions coincide.

## Linear transformations stay Gaussian

If $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$, then for any matrix $A$ and vector $\mathbf{b}$,

$$A\mathbf{x} + \mathbf{b} \sim \mathcal{N}(A\boldsymbol{\mu} + \mathbf{b},\; A\Sigma A^\top).$$

This gives the standard way to **sample**. Factor the covariance as $\Sigma = LL^\top$ with the **Cholesky decomposition** ($L$ lower-triangular), draw $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I)$, and return $\boldsymbol{\mu} + L\mathbf{z}$. Its covariance is $L I L^\top = \Sigma$, as required. Run it backwards, $\mathbf{z} = L^{-1}(\mathbf{x} - \boldsymbol{\mu})$, and you **whiten** the data: uncorrelated, unit-variance features.

This is also the "reparameterisation trick" in variational autoencoders: write a random sample as a deterministic function of the parameters plus independent noise, and gradients can flow through it.

## Marginals and conditionals

Split $\mathbf{x}$ into two blocks, $\mathbf{x}_1$ and $\mathbf{x}_2$, with the matching blocks of $\boldsymbol{\mu}$ and $\Sigma$. Then:

- The **marginal** of $\mathbf{x}_1$ is $\mathcal{N}(\boldsymbol{\mu}_1, \Sigma_{11})$: just read off the blocks.
- The **conditional** of $\mathbf{x}_1$ given that you observed $\mathbf{x}_2$ is also Gaussian, with

$$\begin{aligned} \boldsymbol{\mu}_{1\mid 2} &= \boldsymbol{\mu}_1 + \Sigma_{12}\Sigma_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2) \\ \Sigma_{1\mid 2} &= \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21} \end{aligned}$$

Read it in words. The new mean starts from the prior guess and moves in proportion to how surprising $\mathbf{x}_2$ was. The new covariance shrinks by an amount that doesn't depend on the observed value at all: observing correlated variables always reduces uncertainty.

For two standardised variables with correlation $\rho$, this says $\mathbb{E}[x_1 \mid x_2] = \rho\,x_2$ and $\operatorname{Var}(x_1 \mid x_2) = 1 - \rho^2$. If parents' heights are 2 standard deviations above average and $\rho = 0.5$, their children are expected to be only 1 standard deviation above: **regression to the mean**, straight from the formula.

:::callout key Where you'll meet this again
**Gaussian processes** treat a function's values as one giant Gaussian and predict with exactly the conditioning formula. **Kalman filters** use it to track moving objects. **LDA and QDA** model each class as a Gaussian. **Diffusion models** add and remove Gaussian noise step by step.
:::

:::exercise
id: prob-mvn
title: Sampling and conditioning a Gaussian
--- prompt
Write two functions with NumPy:

- `sample_mvn(mu, cov, n, rng)` draws `n` samples (an array of shape `(n, d)`) from $\mathcal{N}(\boldsymbol\mu, \Sigma)$ using the Cholesky factor `np.linalg.cholesky(cov)` and standard normal draws `rng.standard_normal((n, d))`.
- `condition(mu, cov, k, x2)` returns `(mean, cov)` of the first `k` variables given that the remaining ones equal `x2`, using the formulas in the lesson. Use `np.linalg.solve` for the $\Sigma_{22}^{-1}$ parts.
--- starter
import numpy as np

def sample_mvn(mu, cov, n, rng):
    d = len(mu)
    return rng.standard_normal((n, d))


def condition(mu, cov, k, x2):
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    return mu[:k], cov[:k, :k]
--- solution
import numpy as np

def sample_mvn(mu, cov, n, rng):
    mu = np.asarray(mu, dtype=float)
    L = np.linalg.cholesky(np.asarray(cov, dtype=float))
    z = rng.standard_normal((n, len(mu)))
    return mu + z @ L.T


def condition(mu, cov, k, x2):
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    mu1, mu2 = mu[:k], mu[k:]
    S11, S12 = cov[:k, :k], cov[:k, k:]
    S21, S22 = cov[k:, :k], cov[k:, k:]
    mean = mu1 + S12 @ np.linalg.solve(S22, np.asarray(x2, dtype=float) - mu2)
    c = S11 - S12 @ np.linalg.solve(S22, S21)
    return mean, c
--- tests
import numpy as np
rng = np.random.default_rng(0)
mu = np.array([1.0, -2.0])
cov = np.array([[2.0, 1.2], [1.2, 1.0]])
X = sample_mvn(mu, cov, 40000, rng)
assert X.shape == (40000, 2), "Return an (n, d) array"
assert np.allclose(X.mean(axis=0), mu, atol=0.05), "Sample mean should be close to mu"
assert np.allclose(np.cov(X.T), cov, atol=0.06), "Sample covariance should be close to cov (did you use the Cholesky factor?)"
m, c = condition([0.0, 0.0], [[1.0, 0.8], [0.8, 1.0]], 1, [1.0])
assert np.allclose(m, [0.8]) and np.allclose(c, [[0.36]]), "Standardised pair with rho = 0.8: mean 0.8, variance 1 - 0.64"
mu3 = np.array([0.0, 1.0, 2.0])
cov3 = np.array([[1.0, 0.5, 0.2], [0.5, 2.0, 0.3], [0.2, 0.3, 1.5]])
m, c = condition(mu3, cov3, 1, [1.0, 2.0])
assert np.allclose(m, [0.0]) and c[0, 0] < 1.0, "Observing values equal to their means leaves the mean unchanged but still shrinks the variance"
m, c = condition(mu3, cov3, 2, [3.0])
assert np.allclose(m, [0.2 / 1.5, 1 + 0.3 / 1.5]) and np.allclose(c, [[1 - 0.04 / 1.5, 0.5 - 0.06 / 1.5], [0.5 - 0.06 / 1.5, 2 - 0.09 / 1.5]]), "Observing one variable updates the other two together"
--- hint
Sampling: `mu + z @ L.T` turns each row of standard normals into a correlated sample. Conditioning: slice the blocks with `cov[:k, :k]`, `cov[:k, k:]` and so on, then follow the two formulas.
:::

:::quiz
Q: If x ~ N(0, I) in two dimensions and A = [[2, 0], [0, 1]], what is the variance of the first coordinate of Ax?
= 4
E: Cov(Ax) = A I Aᵀ = diag(4, 1): scaling a coordinate by 2 multiplies its variance by 4.

Q: For two standardised jointly Gaussian variables with correlation 0.8, what is E[x₁ | x₂ = 1]?
= 0.8
E: The conditional mean is ρ x₂ = 0.8. The conditional variance is 1 − 0.64 = 0.36.

Q: What shape are the contours of equal density of a 2-D Gaussian?
+ Ellipses
- Circles always
- Squares
- Straight lines
E: They're ellipses, which become circles only when the covariance is a multiple of the identity.

Q: For jointly Gaussian variables, zero correlation implies…
+ independence
- nothing about independence
- that one variable is constant
- equal variances
E: In general zero correlation doesn't imply independence; for jointly Gaussian variables it does.

Q: Which matrix factorisation is the standard way to sample from N(μ, Σ)?
+ The Cholesky decomposition Σ = LLᵀ
- The LU decomposition of μ
- The QR decomposition of a random matrix
- None: you sample each coordinate separately
E: Draw z ~ N(0, I) and return μ + Lz; its covariance is LLᵀ = Σ.
:::
