---
id: model
title: Train a model of any size
file: scaling/model.py
kind: code
xp: 60
minutes: 30
---
--- prompt
Every run in this project trains a model of size $N$ on $D$ examples. In this world, a model of size $N$ uses the first $N$ columns of `X`, the $N$ most important features, and fits their weights by **ridge regression**. It minimises $\frac{1}{n}\lVert Xb - y\rVert^2 + r\lVert b\rVert^2$, whose solution is $b = (X^\top X / n + rI)^{-1} X^\top y / n$.

The best penalty $r$ depends on $N$ and $D$: a big model on little data needs a lot of shrinkage, and a small model on lots of data needs almost none. Real scaling studies tune the learning rate and other settings for every run, because an untuned run makes the law look worse than it is. You'll tune $r$ on a validation set.

Write, in `scaling/model.py`:

1. **`ridge_path(X, y, ridges)`**: the coefficients for every penalty in `ridges`, as a list. Instead of solving a new system for each penalty, take one eigendecomposition $X^\top X / n = V \Lambda V^\top$ with `np.linalg.eigh`. Then $b_r = V \,\mathrm{diag}\!\left(\frac{1}{\lambda_i + r}\right) V^\top X^\top y / n$, which costs almost nothing per penalty. Rounding can leave an eigenvalue a hair below zero, so clip the eigenvalues at 0.
2. **`train(X, y, X_val, y_val, ridges=RIDGES)`** returns `(coefficients, penalty)` for the penalty with the lowest mean squared error on the validation set (the first, if several tie), with the penalty as a plain `float`.
--- starter
"""Training one model: ridge regression on its features, with the penalty tuned on a validation set."""
import numpy as np

RIDGES = 10.0 ** np.arange(-8, 0.01, 0.5)


def ridge_path(X, y, ridges):
    """The ridge coefficients for every penalty r in `ridges`: each minimises mean((X b - y) ** 2) + r * |b| ** 2.

    One eigendecomposition of X.T @ X / n serves every penalty. Eigenvalues that come out a hair below zero
    from rounding count as zero."""
    # TODO
    raise NotImplementedError('ridge_path')


def train(X, y, X_val, y_val, ridges=RIDGES):
    """(coefficients, penalty): the ridge solution with the lowest mean squared error on the validation set (the
    first, if several tie)."""
    # TODO
    raise NotImplementedError('train')
--- hint
`vals, vecs = np.linalg.eigh(X.T @ X / n)` gives the eigenvalues, and the eigenvectors as columns. `proj = vecs.T @ (X.T @ y / n)` puts the right-hand side in the eigenvector basis, and each penalty's solution is `vecs @ (proj / (vals + r))`.
--- hint
In `train`, loop over `zip(ridges, ridge_path(X, y, ridges))` and keep the coefficients with the smallest `np.mean((X_val @ b - y_val) ** 2)`. Replace the best only on a strictly smaller error, so the first of equal errors wins.
--- tests
import numpy as np

from scaling.model import RIDGES, ridge_path, train

rng = np.random.default_rng(0)
X = rng.normal(size=(50, 8))
y = X @ rng.normal(size=8) + 0.3 * rng.normal(size=50)


def test_matches_a_direct_solve():
    ridges = [1e-6, 0.1, 10.0]
    for r, b in zip(ridges, ridge_path(X, y, ridges)):
        direct = np.linalg.solve(X.T @ X / 50 + r * np.eye(8), X.T @ y / 50)
        assert np.allclose(b, direct), f'penalty {r}'


def test_extremes():
    tiny, huge = ridge_path(X, y, [1e-12, 1e6])
    assert np.allclose(tiny, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-6), 'a tiny penalty gives ordinary least squares'
    assert np.abs(huge).max() < 1e-4, 'a huge penalty shrinks every coefficient towards zero'


def test_more_features_than_examples():
    wide = rng.normal(size=(10, 30))
    b = ridge_path(wide, rng.normal(size=10), [1e-3])[0]
    assert b.shape == (30,) and np.all(np.isfinite(b))


def test_train_picks_the_lowest_validation_error():
    Xv = rng.normal(size=(200, 8))
    yv = Xv @ rng.normal(size=8)
    ridges = [1e-4, 1e-2, 1.0, 100.0]
    errs = [np.mean((Xv @ b - yv) ** 2) for b in ridge_path(X, y, ridges)]
    b, r = train(X, y, Xv, yv, ridges=ridges)
    assert r == ridges[int(np.argmin(errs))] and isinstance(r, float)
    assert np.allclose(b, ridge_path(X, y, [r])[0])
    assert len(RIDGES) > 5 and RIDGES.min() <= 1e-6
