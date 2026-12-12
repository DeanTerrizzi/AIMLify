"""The task: a fixed, smooth function of D = 10 inputs, observed with noise.

The "teacher" weights come from their own fixed seed, so every run, every seed and every model size is
learning the same function. Only the sample of points and the noise change with `seed`.
"""
import numpy as np

D = 10
_TEACHER_SEED = 12345


def _teacher():
    rng = np.random.default_rng(_TEACHER_SEED)
    V = rng.normal(size=(D, 6)) / np.sqrt(D)
    a = rng.normal(size=6)
    return V, a


def target(X):
    """The noiseless function: a sum of six smooth tanh ridges."""
    V, a = _teacher()
    return np.tanh(X @ V) @ a


def make_data(n, noise=0.3, seed=0):
    """n points with standard normal inputs, and targets = target(X) + Gaussian noise of standard deviation `noise`."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, D))
    y = target(X) + noise * rng.normal(size=n)
    return X, y
