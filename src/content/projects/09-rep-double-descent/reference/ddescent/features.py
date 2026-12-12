"""Random ReLU features: a frozen random first layer, so only a linear model on top is fitted."""
import numpy as np


class RandomFeatures:
    def __init__(self, d, max_features, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(scale=1 / np.sqrt(d), size=(d, max_features))
        self.b = rng.normal(scale=0.5, size=max_features)

    def transform(self, X, p):
        """The first p ReLU features of every row of X, shape (n, p)."""
        if not 1 <= p <= self.W.shape[1]:
            raise ValueError(f'p must be between 1 and {self.W.shape[1]}, not {p}')
        return np.maximum(X @ self.W[:, :p] + self.b[:p], 0.0)


def smallest_singular_value(Z):
    """The smallest of the min(n, p) singular values of Z."""
    return float(np.linalg.svd(Z, compute_uv=False).min())
