"""Activations and losses, built only from Tensor operations, so their gradients come for free."""
import numpy as np

from .tensor import Tensor


def sigmoid(x):
    # 1 / (1 + e^-x) overflows for very negative x; this form never does.
    x = Tensor.ensure(x)
    return ((x * 0.5).tanh() + 1.0) * 0.5


def softmax(x, axis=-1):
    x = Tensor.ensure(x)
    shifted = x - x.max(axis=axis, keepdims=True).detach()  # same result, no overflow
    e = shifted.exp()
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(x, axis=-1):
    x = Tensor.ensure(x)
    shifted = x - x.max(axis=axis, keepdims=True).detach()
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


def cross_entropy(logits, targets):
    """Mean negative log-probability of the integer `targets` under softmax(`logits`) over the last axis."""
    targets = np.asarray(targets.data if isinstance(targets, Tensor) else targets).astype(np.int64).reshape(-1)
    logp = log_softmax(logits, axis=-1)
    flat = logp.reshape(-1, logp.shape[-1])
    if flat.shape[0] != targets.shape[0]:
        raise ValueError(f'{flat.shape[0]} rows of logits but {targets.shape[0]} targets')
    picked = flat[np.arange(flat.shape[0]), targets]
    return -picked.mean()


def mse_loss(prediction, target):
    diff = Tensor.ensure(prediction) - Tensor.ensure(target)
    return (diff * diff).mean()


def gelu(x):
    """The tanh approximation of GELU, as used in GPT-2."""
    x = Tensor.ensure(x)
    inner = (x + (x * x * x) * 0.044715) * np.sqrt(2.0 / np.pi)
    return x * 0.5 * (inner.tanh() + 1.0)
