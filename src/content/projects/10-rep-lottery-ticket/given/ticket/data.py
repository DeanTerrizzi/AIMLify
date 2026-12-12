"""The data: scikit-learn's 8 x 8 handwritten digits (1,797 images, 10 classes), scaled to [0, 1].

A fixed shuffle splits it into 600 training, 300 validation and 897 test images. The validation set decides
where training would stop early; the test set is only used for the final numbers.
"""
import numpy as np
from sklearn.datasets import load_digits


def load_digits_split(seed=0, n_train=600, n_val=300):
    """A dict with X_train, y_train, X_val, y_val, X_test and y_test, with 64 pixel values per image in [0, 1]."""
    digits = load_digits()
    X = digits.data / 16.0
    y = digits.target.astype(int)
    order = np.random.default_rng(seed).permutation(len(y))
    X, y = X[order], y[order]
    a, b = n_train, n_train + n_val
    return {'X_train': X[:a], 'y_train': y[:a], 'X_val': X[a:b], 'y_val': y[a:b], 'X_test': X[b:], 'y_test': y[b:]}
