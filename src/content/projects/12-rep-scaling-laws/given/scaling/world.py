"""A world with power-law structure, where every model's test loss can be computed exactly.

The world has infinitely many features, each less important than the one before: the k-th has variance k ** -decay.
The target is their sum, each with a random sign, plus a little noise. A model of size N can use only the N most
important features, so it can never learn the rest. With more data it estimates its own N weights better.

Theoretical work explains real scaling laws the same way: the structure in natural data has a power-law spectrum
(Bahri and others, 2021; Maloney, Roberts and Sully, 2022). Here every model is linear, so training is fast and the
test loss needs no test set.
"""
import numpy as np


class World:
    def __init__(self, decay=1.5, noise=0.1, features=512, seed=0):
        """`features` columns are simulated, enough for the largest model. The infinitely many features beyond them
        can't be used by any model, so their total contribution is added to the target as extra noise, whose
        variance `tail` is the exact sum of their variances."""
        rng = np.random.default_rng(seed)
        self.decay, self.noise, self.features = decay, noise, features
        self.variances = np.arange(1, features + 1, dtype=float) ** -decay
        self.w = rng.choice([-1.0, 1.0], size=features)
        k = np.arange(features + 1, 100_001, dtype=float)
        self.tail = float(np.sum(k ** -decay) + 100_000.5 ** (1 - decay) / (decay - 1))

    def sample(self, n, seed):
        """n examples: X has one column per simulated feature, the most important first, and y is the target."""
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, self.features)) * np.sqrt(self.variances)
        y = X @ self.w + np.sqrt(self.tail) * rng.normal(size=n) + self.noise * rng.normal(size=n)
        return X, y

    def test_loss(self, beta):
        """The exact expected squared error on new data of a model that predicts X[:, :N] @ beta, with N = len(beta)."""
        n = len(beta)
        err = np.asarray(beta) - self.w[:n]
        unused = float(np.sum(self.variances[n:]))  # every unused feature's weight is +1 or -1
        return float(self.noise ** 2 + np.sum(self.variances[:n] * err ** 2) + unused + self.tail)
