"""Least squares at every size: ordinary least squares below the threshold, minimum-norm exact fits above it,
and ridge regression in whichever form solves the smaller system."""
import numpy as np


def min_norm_fit(Z, y):
    """Least squares if p < n; the exact fit with the smallest norm if p >= n."""
    return np.linalg.lstsq(Z, y, rcond=None)[0]


def ridge_fit(Z, y, lam):
    """Minimise (1/n)||Zw - y||^2 + lam ||w||^2, solving a p x p system if p <= n and an n x n one otherwise."""
    n, p = Z.shape
    if p <= n:
        return np.linalg.solve(Z.T @ Z + n * lam * np.eye(p), Z.T @ y)
    return Z.T @ np.linalg.solve(Z @ Z.T + n * lam * np.eye(n), y)


def mse(y, y_hat):
    return float(np.mean((np.asarray(y) - np.asarray(y_hat)) ** 2))
