"""Ways to destroy the link between inputs and labels: corrupt the labels, or replace the inputs."""
import numpy as np


def corrupt_labels(y, fraction, n_classes=10, seed=0):
    """A copy of y where each label, independently with probability `fraction`, is replaced by a class drawn
    uniformly at random (which may happen to be the original class)."""
    rng = np.random.default_rng(seed)
    out = np.array(y, copy=True)
    replace = rng.random(len(out)) < fraction
    out[replace] = rng.integers(0, n_classes, int(replace.sum()))
    return out


def shuffle_pixels(X, seed=0):
    """The same random permutation of the pixels, applied to every image."""
    perm = np.random.default_rng(seed).permutation(X.shape[1])
    return X[:, perm]


def random_pixels(X, seed=0):
    """A different random permutation of the pixels for each image."""
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random(X.shape), axis=1)
    return np.take_along_axis(X, order, axis=1)


def gaussian_inputs(X, seed=0):
    """Pure noise with the same shape as X, drawn from a normal distribution with X's overall mean and standard deviation."""
    rng = np.random.default_rng(seed)
    return rng.normal(X.mean(), X.std(), size=X.shape)
