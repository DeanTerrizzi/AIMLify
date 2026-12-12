"""Training one model: ridge regression on its features, with the penalty tuned on a validation set."""
import numpy as np

RIDGES = 10.0 ** np.arange(-8, 0.01, 0.5)


def ridge_path(X, y, ridges):
    """The ridge coefficients for every penalty r in `ridges`: each minimises mean((X b - y) ** 2) + r * |b| ** 2.

    One eigendecomposition of X.T @ X / n serves every penalty. Eigenvalues that come out a hair below zero
    from rounding count as zero."""
    n = len(y)
    vals, vecs = np.linalg.eigh(X.T @ X / n)
    vals = np.maximum(vals, 0.0)
    proj = vecs.T @ (X.T @ y / n)
    return [vecs @ (proj / (vals + r)) for r in ridges]


def train(X, y, X_val, y_val, ridges=RIDGES):
    """(coefficients, penalty): the ridge solution with the lowest mean squared error on the validation set (the
    first, if several tie)."""
    best = None
    for r, b in zip(ridges, ridge_path(X, y, ridges)):
        err = float(np.mean((X_val @ b - y_val) ** 2))
        if best is None or err < best[0]:
            best = (err, b, float(r))
    return best[1], best[2]
