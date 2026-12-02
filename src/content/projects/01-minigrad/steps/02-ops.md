---
id: ops
title: The operations that matter
file: minigrad/ops.py
xp: 80
minutes: 75
---
--- prompt
With `+`, `*` and `backward()` working, every other operation follows the same recipe: **compute the result with NumPy, then write a `_backward(grad)` closure that turns the incoming gradient into each input's gradient.** `exp` is done for you as a worked example: its derivative is itself, so it keeps the result array `e` and calls `x.accumulate(grad * e)`.

Write the rest in `minigrad/ops.py`. The `Tensor` shortcuts from step 1 already call them, so `a @ b`, `x ** 2`, `x.mean()` and `x[idx]` will work as soon as you finish.

| Function | Forward | Gradient for the input(s) |
|---|---|---|
| `matmul(a, b)` | `a @ b`, including batched `(…, n, k) @ (…, k, m)` | `g @ bᵀ` and `aᵀ @ g` (swap the **last two** axes), then `unbroadcast` |
| `power(x, p)` | `x ** p` (p a number) | `g * p * x^(p-1)` |
| `divide(a, b)` | `a / b` | `g / b` and `-g * a / b²` (unbroadcast both) |
| `log(x)` | natural log | `g / x` |
| `relu(x)` | `max(x, 0)` | `g` where `x > 0`, else 0 |
| `tanh(x)` | `tanh(x)` | `g * (1 - tanh(x)²)` |
| `mean(x, axis, keepdims)` | | build it from `sum` and `*`: no closure needed |
| `max(x, axis, keepdims)` | | `g` to the position(s) of the maximum; **ties share it equally** |
| `reshape(x, shape)` | `x.data.reshape(shape)` | `g.reshape(x.shape)` |
| `transpose(x, axes)` | `np.transpose` (axes `None` reverses them) | transpose back with `np.argsort(axes)` |
| `getitem(x, index)` | `x.data[index]` | zeros, then **`np.add.at`** the gradient into the indexed positions |

Why `np.add.at` for indexing? An embedding lookup like `table[[3, 3, 7]]` uses row 3 twice, so row 3 must receive *both* gradients. Plain `full[index] += g` silently keeps only one of them.

Two details:

- **Batched matmul** is how attention works later: `(batch, heads, T, d) @ (batch, heads, d, T)`. A linear layer applied to a `(batch, T, features)` input is a matmul with a 2-D weight, and `unbroadcast` sums the weight's gradient over the batch for you.
- `getitem` may receive a `Tensor` (or a tuple containing tensors) as the index. Convert those to integer NumPy arrays first.

The tests check every gradient against finite differences with `minigrad.gradcheck`, which nudges each input by a tiny amount and measures how the output moves. Use it yourself when something looks off.

--- starter
"""More operations. Each computes its result with NumPy and says how the gradient flows back."""
import numpy as np

from .tensor import Tensor, unbroadcast


def exp(x):
    """e ** x. Worked example: the derivative of exp is exp itself."""
    x = Tensor.ensure(x)
    e = np.exp(x.data)
    out = Tensor.result(e, (x,), 'exp')

    def _backward(grad):
        x.accumulate(grad * e)  # keep the array e, not the tensor out: no reference cycle

    out._backward = _backward
    return out


def matmul(a, b):
    """a @ b for tensors with at least two dimensions; leading (batch) dimensions broadcast."""
    a, b = Tensor.ensure(a), Tensor.ensure(b)
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError('matmul needs tensors with at least two dimensions')
    # TODO
    raise NotImplementedError('matmul')


def power(x, exponent):
    """x ** exponent, where exponent is a plain number (e.g. 2, 0.5 or -1)."""
    # TODO
    raise NotImplementedError('power')


def divide(a, b):
    """a / b, with broadcasting."""
    # TODO
    raise NotImplementedError('divide')


def log(x):
    """Natural logarithm."""
    # TODO
    raise NotImplementedError('log')


def relu(x):
    """max(x, 0), elementwise."""
    # TODO
    raise NotImplementedError('relu')


def tanh(x):
    """Hyperbolic tangent."""
    # TODO
    raise NotImplementedError('tanh')


def mean(x, axis=None, keepdims=False):
    """The average over all elements, an axis, or a tuple of axes."""
    # TODO: a sum, times one over the number of elements averaged. No closure needed.
    raise NotImplementedError('mean')


def max(x, axis=None, keepdims=False):
    """The largest value over all elements or along an axis. Tied maxima share the gradient."""
    # TODO
    raise NotImplementedError('max')


def reshape(x, shape):
    """The same values in a new shape (a -1 entry is inferred)."""
    # TODO
    raise NotImplementedError('reshape')


def transpose(x, axes=None):
    """Permute the axes; axes=None reverses them (like NumPy)."""
    # TODO
    raise NotImplementedError('transpose')


def getitem(x, index):
    """x[index]: slices, integers, integer arrays, or Tensors holding integers."""
    # TODO: convert Tensor indices (also inside tuples) to integer arrays, then use np.add.at in backward.
    raise NotImplementedError('getitem')

--- hint
Most of these are the `exp` example with a different forward line and a different gradient line. For `matmul`: `a.accumulate(unbroadcast(grad @ np.swapaxes(b.data, -1, -2), a.shape))` and `b.accumulate(unbroadcast(np.swapaxes(a.data, -1, -2) @ grad, b.shape))`. For `tanh`, keep `t = np.tanh(x.data)` and use `1 - t**2`, like `exp` keeps `e`.

--- hint
`mean` needs no closure: `total = x.sum(axis=axis, keepdims=keepdims)` then `return total * (total.data.size / x.data.size)`. The sum and the multiplication already know their gradients.

--- hint
For `max`, compute `kept = x.data.max(axis=axis, keepdims=True)` once. In the forward pass, return `kept` with the axis squeezed away unless `keepdims` (and a 0-d array for `axis=None`). In the backward pass, reshape `grad` to `kept.shape`, build `mask = (x.data == kept)`, divide it by `mask.sum(axis=axis, keepdims=True)` so ties split evenly, and accumulate `mask * grad`.

--- hint
`transpose` backward uses the inverse permutation, `np.argsort(axes)`. When `axes` is `None`, set `axes = tuple(range(x.ndim))[::-1]` first so you always have an explicit tuple. For `getitem`, the gradient is `full = np.zeros_like(x.data)` followed by `np.add.at(full, index, grad)`.

--- tests
import numpy as np
import pytest

from minigrad import Tensor
from minigrad.gradcheck import gradcheck

rng = np.random.default_rng(42)


def test_matmul_values_and_gradients():
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
    assert np.allclose((Tensor(a) @ Tensor(b)).data, a @ b)
    gradcheck(lambda x, y: (x @ y).sum(), [a, b])


def test_batched_matmul_like_attention():
    q, k = rng.normal(size=(2, 3, 5, 4)), rng.normal(size=(2, 3, 4, 5))
    out = Tensor(q) @ Tensor(k)
    assert out.shape == (2, 3, 5, 5)
    gradcheck(lambda x, y: ((x @ y) * (x @ y)).sum(), [q[:1, :2], k[:1, :2]])


def test_matmul_3d_input_with_2d_weight():
    x, w = rng.normal(size=(2, 3, 4)), rng.normal(size=(4, 5))
    W = Tensor(w, requires_grad=True)
    (Tensor(x) @ W).sum().backward()
    assert W.grad.shape == (4, 5), 'the weight gradient must be summed over the batch'
    gradcheck(lambda a, b: ((a @ b) ** 2).sum(), [x, w])


def test_power_divide_sqrt():
    x, y = rng.uniform(0.5, 2.0, size=(3,)), rng.uniform(0.5, 2.0, size=(2, 3))
    gradcheck(lambda a: (a**3).sum(), [x])
    gradcheck(lambda a: a.sqrt().sum(), [x])
    gradcheck(lambda a, b: (a / b).sum(), [x, y])
    gradcheck(lambda a: (1.0 / a).sum(), [x])
    assert np.allclose((Tensor([4.0, 9.0]) ** 0.5).data, [2.0, 3.0])


def test_exp_log_tanh_relu():
    x = rng.uniform(0.2, 2.0, size=(4,))
    z = np.array([-2.0, -0.5, 0.7, 3.0])
    gradcheck(lambda a: a.log().sum(), [x])
    gradcheck(lambda a: (a.exp() * a.tanh()).sum(), [z])
    r = Tensor(z, requires_grad=True)
    out = r.relu()
    assert np.allclose(out.data, np.maximum(z, 0))
    out.sum().backward()
    assert np.allclose(r.grad, [0, 0, 1, 1]), 'relu passes the gradient only where the input is positive'
    assert np.allclose(Tensor(z).tanh().data, np.tanh(z))
    assert np.allclose(Tensor(x).log().data, np.log(x))


def test_mean():
    x = rng.normal(size=(3, 4))
    assert np.isclose(Tensor(x).mean().item(), x.mean())
    assert np.allclose(Tensor(x).mean(axis=0).data, x.mean(axis=0))
    assert Tensor(x).mean(axis=1, keepdims=True).shape == (3, 1)
    gradcheck(lambda a: (a.mean(axis=-1) * Tensor([1.0, 2.0, 3.0])).sum(), [x])
    gradcheck(lambda a: a.mean(), [x])


def test_max_values_gradients_and_ties():
    x = np.array([[1.0, 5.0, 2.0], [7.0, 0.0, 3.0]])
    assert np.allclose(Tensor(x).max(axis=1).data, [5, 7])
    assert Tensor(x).max(axis=1, keepdims=True).shape == (2, 1)
    assert np.isclose(Tensor(x).max().item(), 7.0)
    gradcheck(lambda a: (a.max(axis=0) * Tensor([1.0, 2.0, 3.0])).sum(), [x])
    t = Tensor([2.0, 2.0, 1.0], requires_grad=True)
    t.max().backward()
    assert np.allclose(t.grad, [0.5, 0.5, 0.0]), 'tied maxima should share the gradient'


def test_reshape_and_transpose():
    x = rng.normal(size=(2, 3, 4))
    assert Tensor(x).reshape(6, 4).shape == (6, 4)
    assert Tensor(x).reshape(-1).shape == (24,)
    assert Tensor(x).transpose(0, 2, 1).shape == (2, 4, 3)
    assert Tensor(x).T.shape == (4, 3, 2)
    gradcheck(lambda a: (a.reshape(4, 6) * Tensor(np.arange(24.0).reshape(4, 6))).sum(), [x])
    gradcheck(lambda a: (a.transpose(1, 0, 2) * Tensor(np.arange(24.0).reshape(3, 2, 4))).sum(), [x])


def test_indexing_adds_up_repeated_rows():
    table = Tensor(np.arange(12.0).reshape(4, 3), requires_grad=True)
    rows = table[np.array([3, 3, 1])]
    assert rows.shape == (3, 3)
    rows.sum().backward()
    assert np.allclose(table.grad[:, 0], [0, 1, 0, 2]), 'row 3 was used twice, so its gradient must count twice'


def test_indexing_with_tensors_slices_and_pairs():
    x = rng.normal(size=(3, 4))
    assert Tensor(x)[Tensor([2, 0])].shape == (2, 4)
    assert np.allclose(Tensor(x)[:, 1].data, x[:, 1])
    picked = Tensor(x)[np.arange(3), np.array([1, 0, 3])]
    assert np.allclose(picked.data, x[np.arange(3), [1, 0, 3]])
    gradcheck(lambda a: (a[np.arange(3), np.array([1, 0, 3])] * Tensor([1.0, 2.0, 3.0])).sum(), [x])
    gradcheck(lambda a: (a[1:, ::2] ** 2).sum(), [x])


def test_matmul_rejects_vectors():
    with pytest.raises(ValueError):
        Tensor([1.0, 2.0]) @ Tensor([3.0, 4.0])
