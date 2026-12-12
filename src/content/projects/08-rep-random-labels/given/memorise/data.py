"""The data: scikit-learn's 8 x 8 handwritten digits (1,797 images, 10 classes), scaled to [0, 1].

A fixed shuffle splits it into 500 training images and 1,297 test images. A small training set keeps every
run fast enough for a phone, and it's still far more than enough to show what the paper found.
"""
import numpy as np
from sklearn.datasets import load_digits


def load_digits_split(n_train=500, seed=0):
    """(X_train, y_train, X_test, y_test), with 64 pixel values per image in [0, 1]."""
    digits = load_digits()
    X = digits.data / 16.0
    y = digits.target.astype(int)
    order = np.random.default_rng(seed).permutation(len(y))
    X, y = X[order], y[order]
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]
