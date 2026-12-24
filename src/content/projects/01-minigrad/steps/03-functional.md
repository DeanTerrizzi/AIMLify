---
id: functional
title: Activations and losses
file: minigrad/functional.py
xp: 60
minutes: 45
---
--- prompt
Here's the payoff for building a general autograd engine: **new functions need no backward code.** Write them from tensor operations you already have, and their gradients come for free. PyTorch works the same way when you build a function from its own operations. For common ones such as softmax it also ships hand-written backward code, which is faster and uses less memory.

Write these in `minigrad/functional.py`:

- `sigmoid(x)`: $\sigma(x) = 1/(1+e^{-x})$. That formula overflows for very negative $x$, so use the identity $\sigma(x) = \tfrac12\big(\tanh(x/2) + 1\big)$, which never does.
- `softmax(x, axis=-1)`: subtract the maximum along `axis` before exponentiating. It doesn't change the answer, but it stops `exp(1000)` from becoming `inf`. Use `.detach()` on that maximum: it's a constant shift, and treating it as one keeps the graph small.
- `log_softmax(x, axis=-1)`: `shifted - log(sum(exp(shifted)))`. Never take the log of a softmax directly: tiny probabilities round to zero and the log becomes `-inf`.
- `cross_entropy(logits, targets)`: the **mean** of $-\log p(\text{target})$ over every row. `logits` has the classes on its last axis (shape `(N, C)`, or `(B, T, C)` for a language model) and `targets` holds integer class ids with the leading shape. Flatten to `(rows, C)`, pick each row's target column with integer-array indexing, and average.
- `mse_loss(prediction, target)`: the mean squared error.
- `gelu(x)`: the activation in GPT-2's MLP blocks, in its tanh approximation $\tfrac12 x\big(1 + \tanh(\sqrt{2/\pi}\,(x + 0.044715x^3))\big)$.

A sanity check worth knowing for interviews: with $C$ classes and all-zero logits, every class gets probability $1/C$, so the cross-entropy is $\ln C$. A freshly initialised classifier should start near that number. If it starts far above it, something is wrong.

--- starter
"""Activations and losses, built only from Tensor operations, so their gradients come for free."""
import numpy as np

from .tensor import Tensor


def sigmoid(x):
    """1 / (1 + e^-x), computed without overflow."""
    x = Tensor.ensure(x)
    # TODO
    raise NotImplementedError('sigmoid')


def softmax(x, axis=-1):
    """Probabilities along `axis` (non-negative, summing to 1)."""
    x = Tensor.ensure(x)
    # TODO
    raise NotImplementedError('softmax')


def log_softmax(x, axis=-1):
    """log(softmax(x)), computed stably."""
    x = Tensor.ensure(x)
    # TODO
    raise NotImplementedError('log_softmax')


def cross_entropy(logits, targets):
    """Mean negative log-probability of the integer `targets` under softmax(`logits`) over the last axis."""
    targets = np.asarray(targets.data if isinstance(targets, Tensor) else targets).astype(np.int64).reshape(-1)
    # TODO
    raise NotImplementedError('cross_entropy')


def mse_loss(prediction, target):
    """Mean squared error."""
    # TODO
    raise NotImplementedError('mse_loss')


def gelu(x):
    """The tanh approximation of GELU, as used in GPT-2."""
    x = Tensor.ensure(x)
    # TODO
    raise NotImplementedError('gelu')

--- hint
Stable softmax: `shifted = x - x.max(axis=axis, keepdims=True).detach()`, then `e = shifted.exp()` and `return e / e.sum(axis=axis, keepdims=True)`. `log_softmax` uses the same `shifted`.

--- hint
For `cross_entropy`: `logp = log_softmax(logits, axis=-1)`, `flat = logp.reshape(-1, logp.shape[-1])`, then `picked = flat[np.arange(flat.shape[0]), targets]` picks one log-probability per row. Return `-picked.mean()`.

--- hint
`sigmoid` in one line: `((x * 0.5).tanh() + 1.0) * 0.5`. For `gelu`, build `inner = (x + (x * x * x) * 0.044715) * np.sqrt(2 / np.pi)` and return `x * 0.5 * (inner.tanh() + 1.0)`.

--- tests
import numpy as np
import pytest

from minigrad import Tensor
from minigrad.functional import cross_entropy, gelu, log_softmax, mse_loss, sigmoid, softmax
from minigrad.gradcheck import gradcheck

rng = np.random.default_rng(7)


def np_softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def test_sigmoid_values_and_extremes():
    x = np.array([-1000.0, -2.0, 0.0, 3.0, 1000.0])
    with np.errstate(over='raise'):
        y = sigmoid(Tensor(x)).data
    assert np.allclose(y, [0.0, 1 / (1 + np.exp(2)), 0.5, 1 / (1 + np.exp(-3)), 1.0])
    gradcheck(lambda a: sigmoid(a).sum(), [rng.normal(size=5)])


def test_softmax_is_stable_and_sums_to_one():
    x = rng.normal(size=(4, 6))
    assert np.allclose(softmax(Tensor(x)).data, np_softmax(x))
    assert np.allclose(softmax(Tensor(x), axis=0).data.sum(axis=0), 1.0)
    big = softmax(Tensor([1000.0, 1000.0])).data
    assert np.all(np.isfinite(big)) and np.allclose(big, [0.5, 0.5]), 'subtract the max before exp'
    gradcheck(lambda a: (softmax(a) * Tensor(np.arange(6.0))).sum(), [x])


def test_log_softmax_matches_and_stays_finite():
    x = rng.normal(size=(3, 5))
    assert np.allclose(log_softmax(Tensor(x)).data, np.log(np_softmax(x)))
    extreme = log_softmax(Tensor([0.0, -1000.0])).data
    assert np.all(np.isfinite(extreme)) and np.isclose(extreme[1], -1000.0)
    gradcheck(lambda a: (log_softmax(a) * Tensor(np.arange(5.0))).sum(), [x])


def test_cross_entropy_of_uniform_logits_is_log_of_classes():
    loss = cross_entropy(Tensor(np.zeros((8, 10))), np.arange(8) % 10)
    assert np.isclose(loss.item(), np.log(10)), 'with all-zero logits every class has probability 1/C'


def test_cross_entropy_matches_numpy_and_has_gradients():
    logits, targets = rng.normal(size=(6, 4)), np.array([0, 3, 1, 1, 2, 0])
    expected = -np.log(np_softmax(logits)[np.arange(6), targets]).mean()
    assert np.isclose(cross_entropy(Tensor(logits), targets).item(), expected)
    gradcheck(lambda a: cross_entropy(a, targets), [logits])


def test_cross_entropy_on_sequences():
    logits, targets = rng.normal(size=(2, 3, 5)), rng.integers(0, 5, size=(2, 3))
    flat = logits.reshape(6, 5)
    expected = -np.log(np_softmax(flat)[np.arange(6), targets.reshape(-1)]).mean()
    assert np.isclose(cross_entropy(Tensor(logits), targets).item(), expected)
    gradcheck(lambda a: cross_entropy(a, targets), [logits])


def test_mse_loss():
    p, t = rng.normal(size=(5,)), rng.normal(size=(5,))
    assert np.isclose(mse_loss(Tensor(p), Tensor(t)).item(), ((p - t) ** 2).mean())
    gradcheck(lambda a: mse_loss(a, Tensor(t)), [p])


def test_gelu():
    assert np.allclose(gelu(Tensor([0.0, 1.0, -1.0, 3.0])).data, [0.0, 0.841192, -0.158808, 2.996363], atol=1e-5)
    gradcheck(lambda a: gelu(a).sum(), [rng.normal(size=6)])
