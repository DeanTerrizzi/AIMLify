"""Two layers every transformer needs, built on my minigrad library: token embeddings and layer norm."""
import numpy as np

from minigrad import Tensor
from minigrad.nn import Module


class Embedding(Module):
    """A lookup table: row i is the learned vector for token (or position) i."""

    def __init__(self, num_embeddings, dim, seed=None):
        rng = np.random.default_rng(seed)
        self.weight = Tensor(rng.normal(0.0, 0.02, (num_embeddings, dim)), requires_grad=True)

    def forward(self, ids):
        ids = np.asarray(ids.data if isinstance(ids, Tensor) else ids).astype(np.int64)
        return self.weight[ids]


class LayerNorm(Module):
    """Normalise each vector over its last axis to mean 0 and variance 1, then scale and shift."""

    def __init__(self, dim, eps=1e-5):
        self.eps = eps
        self.gamma = Tensor(np.ones(dim), requires_grad=True)
        self.beta = Tensor(np.zeros(dim), requires_grad=True)

    def forward(self, x):
        x = Tensor.ensure(x)
        mu = x.mean(axis=-1, keepdims=True)
        centred = x - mu
        var = (centred * centred).mean(axis=-1, keepdims=True)
        return centred / (var + self.eps).sqrt() * self.gamma + self.beta
