---
id: features
title: Random features
file: ddescent/features.py
xp: 50
minutes: 30
---
--- prompt
A **random features** model is a two-layer network whose first layer is random and frozen. Each input $x$ becomes $p$ features $\max(0,\ x \cdot w_j + b_j)$, and only a linear layer on top is fitted. It's the simplest model with one knob, $p$, that moves smoothly from "too small to fit the data" to "far more parameters than examples", and that journey is what double descent is about.

Write the class **`RandomFeatures(d, max_features, seed=0)`**:

- In `__init__`, make `rng = np.random.default_rng(seed)` and draw, in this order, `self.W` with shape `(d, max_features)` from a normal distribution with standard deviation $1/\sqrt{d}$, then `self.b` with shape `(max_features,)` from a normal distribution with standard deviation 0.5.
- **`transform(X, p)`** returns the first `p` features of every row of `X`, `max(0, X @ W[:, :p] + b[:p])`, with shape `(n, p)`. Raise `ValueError` if `p` is below 1 or above `max_features`.

Taking the *first* `p` columns of one random matrix makes the models **nested**: the model with 50 features is the model with 40 plus ten more units. That keeps the sweep smooth, because each step adds features instead of drawing a whole new random model.

Then write **`smallest_singular_value(Z)`**: the smallest of the `min(n, p)` singular values of `Z` (use `np.linalg.svd(Z, compute_uv=False)`). You'll use it to explain the peak: as $p$ approaches $n$, the feature matrix becomes nearly singular.
--- starter
"""Random ReLU features: a frozen random first layer, so only a linear model on top is fitted."""
import numpy as np


class RandomFeatures:
    def __init__(self, d, max_features, seed=0):
        # TODO: draw self.W (d x max_features, std 1/sqrt(d)), then self.b (max_features, std 0.5), from default_rng(seed)
        raise NotImplementedError('RandomFeatures.__init__')

    def transform(self, X, p):
        """The first p ReLU features of every row of X, shape (n, p)."""
        raise NotImplementedError('transform')


def smallest_singular_value(Z):
    """The smallest of the min(n, p) singular values of Z."""
    raise NotImplementedError('smallest_singular_value')
--- hint
`rng.normal(scale=1 / np.sqrt(d), size=(d, max_features))` draws `W`. Draw `W` before `b`: the order of the draws decides which random numbers each one gets.
--- hint
`np.maximum(X @ self.W[:, :p] + self.b[:p], 0.0)` computes every feature at once. Check `p` first, with `if not 1 <= p <= self.W.shape[1]: raise ValueError(...)`.
--- tests
import numpy as np
import pytest

from ddescent.features import RandomFeatures, smallest_singular_value


def test_shapes_and_relu():
    rf = RandomFeatures(10, 300, seed=0)
    X = np.random.default_rng(1).normal(size=(40, 10))
    Z = rf.transform(X, 120)
    assert Z.shape == (40, 120)
    assert (Z >= 0).all() and (Z == 0).any(), 'ReLU features are never negative, and some are exactly zero'


def test_frozen_and_seeded():
    X = np.random.default_rng(2).normal(size=(5, 10))
    a, b = RandomFeatures(10, 50, seed=3), RandomFeatures(10, 50, seed=3)
    assert np.array_equal(a.transform(X, 50), b.transform(X, 50)), 'the same seed must give the same features'
    assert np.array_equal(a.transform(X, 50), a.transform(X, 50)), 'the features are frozen: transforming twice gives the same answer'
    assert not np.array_equal(a.transform(X, 50), RandomFeatures(10, 50, seed=4).transform(X, 50)), 'a different seed gives different features'


def test_models_are_nested():
    rf = RandomFeatures(10, 200, seed=0)
    X = np.random.default_rng(5).normal(size=(30, 10))
    assert np.allclose(rf.transform(X, 50), rf.transform(X, 200)[:, :50]), 'the first 50 features must be the same in every model'


def test_scales_and_draw_order():
    rf = RandomFeatures(16, 20000, seed=0)
    assert abs(rf.W.std() * 4 - 1) < 0.02, 'W should have standard deviation 1/sqrt(d)'
    assert abs(rf.b.std() - 0.5) < 0.02, 'b should have standard deviation 0.5'
    W = np.random.default_rng(7).normal(scale=0.25, size=(16, 20000))
    assert np.allclose(RandomFeatures(16, 20000, seed=7).W, W), 'draw W first, from np.random.default_rng(seed)'


def test_bad_sizes_are_rejected():
    rf = RandomFeatures(10, 20)
    X = np.zeros((3, 10))
    with pytest.raises(ValueError):
        rf.transform(X, 0)
    with pytest.raises(ValueError):
        rf.transform(X, 21)


def test_smallest_singular_value():
    Q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(6, 6)))
    assert abs(smallest_singular_value(Q) - 1) < 1e-10, 'every singular value of an orthogonal matrix is 1'
    assert abs(smallest_singular_value(np.diag([3.0, 2.0, 0.5])) - 0.5) < 1e-12
    wide = np.random.default_rng(1).normal(size=(4, 9))
    assert abs(smallest_singular_value(wide) - np.linalg.svd(wide, compute_uv=False).min()) < 1e-12, 'a wide matrix has min(n, p) = 4 singular values'
