"""The data: scikit-learn's 8 x 8 digits with noise added to every pixel, and only 300 training images.

On the clean digits, a small network is already well calibrated, so label smoothing has nothing to fix. Noise and
a small training set make the task hard enough that the network can memorise its training images and still make
mistakes on new ones. That's when networks become overconfident.
"""
import numpy as np
from sklearn.datasets import load_digits

NOISE = 0.35


def load_noisy_digits(seed=0, n_train=300, n_val=300, noise=NOISE):
    """A dict with X_train, y_train, X_val, y_val, X_test and y_test (1,197 test images). Every pixel gets
    Gaussian noise with standard deviation `noise`, and is then clipped back to [0, 1]."""
    digits = load_digits()
    X = digits.data / 16.0
    y = digits.target.astype(int)
    order = np.random.default_rng(0).permutation(len(y))
    X, y = X[order], y[order]
    X = np.clip(X + np.random.default_rng(100 + seed).normal(0.0, noise, X.shape), 0.0, 1.0)
    a, b = n_train, n_train + n_val
    return {'X_train': X[:a], 'y_train': y[:a], 'X_val': X[a:b], 'y_val': y[a:b], 'X_test': X[b:], 'y_test': y[b:]}
