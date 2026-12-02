"""More operations. Each computes its result with NumPy and says how the gradient flows back."""
import numpy as np

from .tensor import Tensor, unbroadcast


def matmul(a, b):
    a, b = Tensor.ensure(a), Tensor.ensure(b)
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError('matmul needs tensors with at least two dimensions')
    out = Tensor.result(a.data @ b.data, (a, b), '@')

    def _backward(grad):
        a.accumulate(unbroadcast(grad @ np.swapaxes(b.data, -1, -2), a.shape))
        b.accumulate(unbroadcast(np.swapaxes(a.data, -1, -2) @ grad, b.shape))

    out._backward = _backward
    return out


def power(x, exponent):
    x = Tensor.ensure(x)
    if isinstance(exponent, Tensor):
        raise TypeError('power only supports a plain number as the exponent')
    out = Tensor.result(x.data**exponent, (x,), f'**{exponent}')

    def _backward(grad):
        x.accumulate(grad * exponent * x.data ** (exponent - 1))

    out._backward = _backward
    return out


def divide(a, b):
    a, b = Tensor.ensure(a), Tensor.ensure(b)
    out = Tensor.result(a.data / b.data, (a, b), '/')

    def _backward(grad):
        a.accumulate(unbroadcast(grad / b.data, a.shape))
        b.accumulate(unbroadcast(-grad * a.data / b.data**2, b.shape))

    out._backward = _backward
    return out


def exp(x):
    x = Tensor.ensure(x)
    e = np.exp(x.data)
    out = Tensor.result(e, (x,), 'exp')

    def _backward(grad):
        x.accumulate(grad * e)

    out._backward = _backward
    return out


def log(x):
    x = Tensor.ensure(x)
    out = Tensor.result(np.log(x.data), (x,), 'log')

    def _backward(grad):
        x.accumulate(grad / x.data)

    out._backward = _backward
    return out


def relu(x):
    x = Tensor.ensure(x)
    out = Tensor.result(np.maximum(x.data, 0.0), (x,), 'relu')

    def _backward(grad):
        x.accumulate(grad * (x.data > 0))

    out._backward = _backward
    return out


def tanh(x):
    x = Tensor.ensure(x)
    t = np.tanh(x.data)
    out = Tensor.result(t, (x,), 'tanh')

    def _backward(grad):
        x.accumulate(grad * (1.0 - t**2))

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

    def _backward(grad):
        g = np.reshape(grad, kept.shape)
        mask = (x.data == kept).astype(np.float64)
        mask /= mask.sum(axis=axis, keepdims=True)  # ties share the gradient
        x.accumulate(mask * g)

    out._backward = _backward
    return out


def reshape(x, shape):
    x = Tensor.ensure(x)
    out = Tensor.result(x.data.reshape(shape), (x,), 'reshape')

    def _backward(grad):
        x.accumulate(grad.reshape(x.shape))

    out._backward = _backward
    return out


def transpose(x, axes=None):
    x = Tensor.ensure(x)
    axes = tuple(range(x.ndim))[::-1] if axes is None else tuple(a % x.ndim for a in axes)
    out = Tensor.result(np.transpose(x.data, axes), (x,), 'transpose')

    def _backward(grad):
        x.accumulate(np.transpose(grad, np.argsort(axes)))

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

    def _backward(grad):
        full = np.zeros_like(x.data)
        np.add.at(full, index, grad)  # repeated indices add up
        x.accumulate(full)

    out._backward = _backward
    return out
