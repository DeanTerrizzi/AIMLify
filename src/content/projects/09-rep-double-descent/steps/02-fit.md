---
id: fit
title: Least squares at every size
file: ddescent/fit.py
xp: 60
minutes: 40
---
--- prompt
With the features fixed, fitting the model is a linear least-squares problem: find weights $w$ so that $Zw \approx y$, where $Z$ is the $n \times p$ matrix of training features.

- When $p < n$ there are more equations than unknowns, and least squares has a single best answer.
- When $p \ge n$ the features can fit the training data **exactly**, and once $p > n$ they can do it in infinitely many ways. The convention is to take the exact fit with the **smallest norm** $\|w\|$. It's also what gradient descent finds when it starts from $w = 0$, which is one reason this choice matters for neural networks.

Write:

1. **`min_norm_fit(Z, y)`**: the least-squares solution when $p < n$, and the minimum-norm exact fit when $p \ge n$. `np.linalg.lstsq(Z, y, rcond=None)` does both, and so does the pseudo-inverse.
2. **`ridge_fit(Z, y, lam)`**: the weights that minimise $\frac{1}{n}\|Zw - y\|^2 + \lambda \|w\|^2$. Use the **primal** form $w = (Z^\top Z + n\lambda I)^{-1} Z^\top y$ when $p \le n$, and the equivalent **dual** form $w = Z^\top (Z Z^\top + n\lambda I)^{-1} y$ when $p > n$, so that you always solve the smaller system. Use `np.linalg.solve` rather than computing an inverse.
3. **`mse(y, y_hat)`**: the mean squared error, as a Python float.

Why does the dual form give the same answer? Multiply out $(Z^\top Z + n\lambda I) Z^\top = Z^\top (Z Z^\top + n\lambda I)$ and rearrange: the identity holds for any matrix, which is why kernel methods can work with an $n \times n$ matrix however many features there are.
--- starter
"""Least squares at every size: ordinary least squares below the threshold, minimum-norm exact fits above it,
and ridge regression in whichever form solves the smaller system."""
import numpy as np


def min_norm_fit(Z, y):
    """Least squares if p < n; the exact fit with the smallest norm if p >= n."""
    # TODO
    raise NotImplementedError('min_norm_fit')


def ridge_fit(Z, y, lam):
    """Minimise (1/n)||Zw - y||^2 + lam ||w||^2, solving a p x p system if p <= n and an n x n one otherwise."""
    # TODO
    raise NotImplementedError('ridge_fit')


def mse(y, y_hat):
    """The mean squared error between two vectors."""
    # TODO
    raise NotImplementedError('mse')
--- hint
`np.linalg.lstsq(Z, y, rcond=None)[0]` returns the least-squares solution, and when there are many exact fits it returns the one with the smallest norm.
--- hint
For ridge, read `n, p = Z.shape`. If `p <= n`, solve `(Z.T @ Z + n * lam * np.eye(p)) w = Z.T @ y`; otherwise solve `(Z @ Z.T + n * lam * np.eye(n)) a = y` and return `Z.T @ a`.
--- tests
import numpy as np

from ddescent.fit import min_norm_fit, mse, ridge_fit

rng = np.random.default_rng(0)


def test_overdetermined_fit_is_least_squares():
    Z, y = rng.normal(size=(50, 8)), rng.normal(size=50)
    w = min_norm_fit(Z, y)
    assert w.shape == (8,)
    assert np.allclose(Z.T @ (Z @ w - y), 0, atol=1e-9), 'at the least-squares solution the residual is orthogonal to every feature'


def test_underdetermined_fit_interpolates_with_the_smallest_norm():
    Z, y = rng.normal(size=(10, 40)), rng.normal(size=10)
    w = min_norm_fit(Z, y)
    assert np.allclose(Z @ w, y, atol=1e-9), 'with more features than points the fit is exact'
    blind_spot = np.linalg.svd(Z)[2][-1]
    assert np.allclose(Z @ blind_spot, 0, atol=1e-9)
    assert np.linalg.norm(w + 0.1 * blind_spot) > np.linalg.norm(w), 'any other exact fit has a bigger norm'
    assert np.allclose(w, Z.T @ np.linalg.solve(Z @ Z.T, y), atol=1e-8), 'the minimum-norm fit lies in the row space of Z'


def test_ridge_matches_its_definition_in_both_regimes():
    for n, p in ((40, 10), (10, 40)):
        Z, y, lam = rng.normal(size=(n, p)), rng.normal(size=n), 0.3
        direct = np.linalg.solve(Z.T @ Z + n * lam * np.eye(p), Z.T @ y)
        assert np.allclose(ridge_fit(Z, y, lam), direct, atol=1e-10), f'ridge with n = {n} and p = {p}'


def test_ridge_limits():
    Z, y = rng.normal(size=(10, 40)), rng.normal(size=10)
    assert np.allclose(ridge_fit(Z, y, 1e-12), min_norm_fit(Z, y), atol=1e-5), 'as lambda shrinks, ridge approaches the minimum-norm fit'
    norms = [np.linalg.norm(ridge_fit(Z, y, lam)) for lam in (1e-3, 1e-2, 1e-1, 1.0)]
    assert all(a > b for a, b in zip(norms, norms[1:])), 'more regularisation means smaller weights'


def test_mse():
    assert abs(mse(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])) - 4 / 3) < 1e-12
    assert isinstance(mse(np.zeros(3), np.ones(3)), float)
