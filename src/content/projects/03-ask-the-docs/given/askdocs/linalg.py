"""Randomized SVD (Halko, Martinsson and Tropp, 2011): the top-k singular vectors of a large matrix, fast.

Used by dense.py to compress TF-IDF vectors into a small "semantic" space (latent semantic analysis).
"""
import numpy as np


def randomized_svd(X, k, n_oversamples=10, n_iter=4, seed=0):
    """Approximate the top-k singular values and vectors of X (n × m). Returns (U, S, Vt) with shapes
    (n, k), (k,) and (k, m), like np.linalg.svd(X, full_matrices=False) truncated to k."""
    rng = np.random.default_rng(seed)
    n, m = X.shape
    p = min(k + n_oversamples, min(n, m))
    Q, _ = np.linalg.qr(X @ rng.standard_normal((m, p)))  # a basis for (roughly) the range of X
    for _ in range(n_iter):  # power iterations sharpen it towards the top singular directions
        Q, _ = np.linalg.qr(X.T @ Q)
        Q, _ = np.linalg.qr(X @ Q)
    B = Q.T @ X  # small: p × m
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    return (Q @ Ub)[:, :k], S[:k], Vt[:k]
