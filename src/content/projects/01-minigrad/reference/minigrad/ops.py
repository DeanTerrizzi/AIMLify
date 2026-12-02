"""More operations. Each computes its result with NumPy and says how the gradient flows back."""
import numpy as np

from .tensor import Tensor, unbroadcast


def matmul(a, b):
    a, b = Tensor.ensure(a), Tensor.ensure(b)
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError('matmul needs tensors with at least two dimensions')
    out = Tensor.result(a.data @ b.data, (a, b), '@')

    def _backward():
        g = out.grad
        a.accumulate(unbroadcast(g @ np.swapaxes(b.data, -1, -2), a.shape))
        b.accumulate(unbroadcast(np.swapaxes(a.data, -1, -2) @ g, b.shape))

    out._backward = _backward
    return out


def power(x, exponent):
    x = Tensor.ensure(x)
    if isinstance(exponent, Tensor):
        raise TypeError('power only supports a plain number as the exponent')
    out = Tensor.result(x.data**exponent, (x,), f'**{exponent}')

    def _backward():
        x.accumulate(out.grad * exponent * x.data ** (exponent - 1))

    out._backward = _backward
    return out


def divide(a, b):
    a, b = Tensor.ensure(a), Tensor.ensure(b)
    out = Tensor.result(a.data / b.data, (a, b), '/')

    def _backward():
        g = out.grad
        a.accumulate(unbroadcast(g / b.data, a.shape))
        b.accumulate(unbroadcast(-g * a.data / b.data**2, b.shape))

    out._backward = _backward
    return out


def exp(x):
    x = Tensor.ensure(x)
    out = Tensor.result(np.exp(x.data), (x,), 'exp')

    def _backward():
        x.accumulate(out.grad * out.data)

    out._backward = _backward
    return out


def log(x):
    x = Tensor.ensure(x)
    out = Tensor.result(np.log(x.data), (x,), 'log')

    def _backward():
        x.accumulate(out.grad / x.data)

    out._backward = _backward
    return out


def relu(x):
    x = Tensor.ensure(x)
    out = Tensor.result(np.maximum(x.data, 0.0), (x,), 'relu')

    def _backward():
        x.accumulate(out.grad * (x.data > 0))

    out._backward = _backward
    return out


def tanh(x):
    x = Tensor.ensure(x)
    out = Tensor.result(np.tanh(x.data), (x,), 'tanh')

    def _backward():
        x.accumulate(out.grad * (1.0 - out.data**2))

    out._backward = _backward
    return out


def mean(x, axis=None, keepdims=False):
    x = Tensor.ensure(x)
    total = x.sum(axis=axis, keepdims=keepdims)
    return total * (total.data.size / x.data.size)


def max(x, axis=None, keepdims=False):
    x = Tensor.ensure(x)
    kept = x.data.max(axis=axis, keepdims=True)
    data = kept if keepdims else (kept.reshape(()) if axis is None else np.squeeze(kept, axis=axis))
    out = Tensor.result(data, (x,), 'max')

    def _backward():
        g = out.grad if keepdims else (np.reshape(out.grad, kept.shape))
        mask = (x.data == kept).astype(np.float64)
        mask /= mask.sum(axis=axis, keepdims=True)  # ties share the gradient
        x.accumulate(mask * g)

    out._backward = _backward
    return out


def reshape(x, shape):
    x = Tensor.ensure(x)
    out = Tensor.result(x.data.reshape(shape), (x,), 'reshape')

    def _backward():
        x.accumulate(out.grad.reshape(x.shape))

    out._backward = _backward
    return out


def transpose(x, axes=None):
    x = Tensor.ensure(x)
    axes = tuple(range(x.ndim))[::-1] if axes is None else tuple(a % x.ndim for a in axes)
    out = Tensor.result(np.transpose(x.data, axes), (x,), 'transpose')

    def _backward():
        x.accumulate(np.transpose(out.grad, np.argsort(axes)))

    out._backward = _backward
    return out


def _plain_index(index):
    if isinstance(index, Tensor):
        return index.data.astype(np.int64)
    if isinstance(index, tuple):
        return tuple(_plain_index(i) for i in index)
    if isinstance(index, list):
        return np.asarray(index)
    return index


def getitem(x, index):
    x = Tensor.ensure(x)
    index = _plain_index(index)
    out = Tensor.result(x.data[index], (x,), 'getitem')

    def _backward():
        full = np.zeros_like(x.data)
        np.add.at(full, index, out.grad)  # repeated indices add up
        x.accumulate(full)

    out._backward = _backward
    return out
