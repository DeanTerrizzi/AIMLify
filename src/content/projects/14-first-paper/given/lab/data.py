"""The data: scikit-learn's 1,797 handwritten digits (8 x 8 pixels), with noise, split afresh for every seed.

Clean digits are too easy: a small network gets nearly all of them right, whatever you do to it, and there's
nothing left to study. Pixel noise and a small training set leave room for training choices to matter.
"""
import numpy as np
from sklearn.datasets import load_digits

N_TEST = 797
N_POOL = 1000
_DIGITS = None
_CACHE = {}


def load(seed, n_train=500, noise=0.35, label_noise=0.0):
    """(X_train, y_train, X_test, y_test) for one seed.

    The seed decides everything random about the data: which 797 images are held out for testing, which n_train
    of the other 1,000 are used for training, the Gaussian noise added to every pixel (standard deviation `noise`,
    then clipped to [0, 1]), and, when label_noise > 0, which training labels are swapped for a random wrong
    class. Test labels are never changed. The same seed always gives the same data, so every configuration sees
    the same images for a given seed. That's what makes comparisons between configurations paired.
    """
    global _DIGITS
    key = (int(seed), int(n_train), float(noise), float(label_noise))
    if key in _CACHE:
        return _CACHE[key]
    if not 1 <= n_train <= N_POOL:
        raise ValueError(f'n_train must be between 1 and {N_POOL}, not {n_train}')
    if _DIGITS is None:
        digits = load_digits()
        _DIGITS = (digits.data / 16.0, digits.target.astype(int))
    X, y = _DIGITS
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
    order = rng.permutation(len(y))
    test, pool = order[:N_TEST], order[N_TEST:N_TEST + N_POOL]
    train = pool[:n_train]
    pixels = np.clip(X + rng.normal(0.0, noise, X.shape), 0.0, 1.0)
    y_train = y[train].copy()
    if label_noise > 0:
        flip = rng.random(n_train) < label_noise
        y_train[flip] = (y_train[flip] + rng.integers(1, 10, flip.sum())) % 10
    if len(_CACHE) >= 32:
        _CACHE.clear()
    _CACHE[key] = (pixels[train], y_train, pixels[test], y[test])
    return _CACHE[key]
