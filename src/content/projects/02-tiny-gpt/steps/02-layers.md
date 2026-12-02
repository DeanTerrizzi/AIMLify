---
id: layers
title: Embeddings and layer norm
file: tinygpt/layers.py
xp: 60
minutes: 40
---
--- prompt
A GPT turns each token id into a vector, then keeps those vectors well-behaved as they pass through many layers. Two small layers do that. Both are `minigrad.nn.Module`s, built on **your own library** from the last project: its `Tensor`, its indexing and its gradients.

**`Embedding(num_embeddings, dim, seed)`** is a learned lookup table: a parameter `weight` of shape `(num_embeddings, dim)`, initialised from a normal distribution with standard deviation **0.02** (GPT-2's choice). `forward(ids)` returns `weight[ids]`. `ids` may be a NumPy array of any shape or a `Tensor`, and the output gets one extra axis of size `dim`. You wrote the hard part already: indexing's backward uses `np.add.at`, so a token that appears twice in a batch gets both gradients.

**`LayerNorm(dim, eps=1e-5)`** normalises every vector over its **last axis**:

$$\mathrm{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta$$

Here $\mu$ and $\sigma^2$ are the mean and (biased) variance over the last axis, $\gamma$ (`gamma`, ones) and $\beta$ (`beta`, zeros) are learned parameters of shape `(dim,)`, and $\epsilon$ guards against dividing by zero. Without it, activations in deep stacks drift in scale and training becomes unstable. Build it from tensor operations (`mean`, `-`, `*`, `sqrt`, `/`), and gradients come for free.

Use these attribute names exactly (`weight`, `gamma`, `beta`): saved models and the tests refer to them.

--- starter
"""Two layers every transformer needs, built on my minigrad library: token embeddings and layer norm."""
import numpy as np

from minigrad import Tensor
from minigrad.nn import Module


class Embedding(Module):
    """A lookup table: row i is the learned vector for token (or position) i."""

    def __init__(self, num_embeddings, dim, seed=None):
        # TODO: self.weight, normal with standard deviation 0.02 (use np.random.default_rng(seed))
        raise NotImplementedError('Embedding')

    def forward(self, ids):
        # TODO: accept a NumPy array or a Tensor of integer ids
        raise NotImplementedError('Embedding.forward')


class LayerNorm(Module):
    """Normalise each vector over its last axis to mean 0 and variance 1, then scale and shift."""

    def __init__(self, dim, eps=1e-5):
        # TODO: self.eps, self.gamma (ones), self.beta (zeros); both parameters
        raise NotImplementedError('LayerNorm')

    def forward(self, x):
        # TODO
        raise NotImplementedError('LayerNorm.forward')

--- hint
`Embedding`: `self.weight = Tensor(rng.normal(0.0, 0.02, (num_embeddings, dim)), requires_grad=True)`. In `forward`, turn the ids into a plain integer array (`ids.data` if it's a `Tensor`, then `.astype(np.int64)`) and return `self.weight[ids]`.

--- hint
`LayerNorm.forward`: `mu = x.mean(axis=-1, keepdims=True)`, `centred = x - mu`, `var = (centred * centred).mean(axis=-1, keepdims=True)`, then `centred / (var + self.eps).sqrt() * self.gamma + self.beta`. `keepdims=True` keeps the shapes broadcastable.

--- tests
import numpy as np

from minigrad import Tensor
from minigrad.gradcheck import gradcheck
from tinygpt.layers import Embedding, LayerNorm

rng = np.random.default_rng(11)


def test_embedding_lookup_and_initialisation():
    emb = Embedding(1000, 8, seed=0)
    assert emb.weight.shape == (1000, 8) and emb.weight.requires_grad
    assert abs(emb.weight.data.std() - 0.02) < 0.002, 'initialise with a normal distribution, standard deviation 0.02'
    out = emb(np.array([[1, 2], [3, 1]]))
    assert out.shape == (2, 2, 8) and np.allclose(out.data[0, 0], emb.weight.data[1])
    assert [n for n, _ in emb.named_parameters()] == ['weight']


def test_embedding_accepts_tensor_ids():
    emb = Embedding(5, 3, seed=1)
    assert emb(Tensor([1, 3])).shape == (2, 3)


def test_embedding_gradient_adds_up_for_repeated_tokens():
    emb = Embedding(5, 3, seed=1)
    emb(np.array([2, 2, 4])).sum().backward()
    assert np.allclose(emb.weight.grad[2], 2) and np.allclose(emb.weight.grad[4], 1) and np.allclose(emb.weight.grad[0], 0)


def test_layernorm_normalises_each_vector():
    ln = LayerNorm(6)
    x = rng.normal(3.0, 5.0, size=(4, 6))
    y = ln(Tensor(x)).data
    expected = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    assert np.allclose(y, expected)
    assert np.allclose(y.mean(axis=-1), 0, atol=1e-7) and np.allclose(y.var(axis=-1), 1, atol=1e-3)
    assert ln(Tensor(rng.normal(size=(2, 7, 6)))).shape == (2, 7, 6)


def test_layernorm_scale_shift_and_names():
    ln = LayerNorm(3)
    assert [n for n, _ in ln.named_parameters()] == ['gamma', 'beta']
    ln.gamma.data[...] = [1.0, 2.0, 3.0]
    ln.beta.data[...] = [0.0, 1.0, 0.0]
    z = (np.array([1.0, 2.0, 3.0]) - 2.0) / np.sqrt(2.0 / 3.0 + 1e-5)
    assert np.allclose(ln(Tensor([[1.0, 2.0, 3.0]])).data, z * [1, 2, 3] + [0, 1, 0])


def test_layernorm_gradients():
    ln = LayerNorm(5)
    x, w = rng.normal(size=(3, 5)), rng.normal(size=(3, 5))
    gradcheck(lambda a: (ln(a) * Tensor(w)).sum(), [x])
    (ln(Tensor(x)) * Tensor(w)).sum().backward()
    assert ln.gamma.grad.shape == (5,) and ln.beta.grad.shape == (5,)
