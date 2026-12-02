---
id: tensor
title: Tensors that remember
file: minigrad/tensor.py
xp: 80
minutes: 75
---
--- prompt
Every deep-learning library is built on one idea: **a tensor that remembers how it was made.** When you compute `c = a * b`, the result keeps a link to `a` and `b` and a small function that knows the local derivative. Calling `loss.backward()` walks those links in reverse, applying the chain rule at each step. That's reverse-mode automatic differentiation, the engine inside PyTorch, and you're about to build it.

`minigrad/tensor.py` already has the plumbing:

- `self.data` holds a float64 NumPy array; `self.grad` starts as `None`.
- `Tensor.result(data, parents, op)` creates a new tensor from its parents. It only records the parents when a gradient is needed (gradients switched on, and some parent has `requires_grad=True`).
- `t.accumulate(g)` adds `g` into `t.grad`. Gradients **add up**: if `x` feeds into the loss along two paths, both contributions count. It quietly ignores tensors that don't need gradients.
- Each operation sets `out._backward` to a small function that **receives the gradient flowing into `out`** and accumulates each parent's share. It takes that gradient as an argument instead of reading `out.grad`, so it never refers back to its own tensor. That means no reference cycles, and Python frees a graph the moment you're done with it.

**Your job** is the core:

1. `unbroadcast(grad, shape)`: NumPy broadcasting lets you add a `(3,)` bias to a `(2, 3)` matrix. The result's gradient has shape `(2, 3)`, but the bias's gradient must have shape `(3,)`. Every row used the same bias, so **sum** over the rows. In general: sum away extra leading axes, then sum (with `keepdims=True`) over any axis that was stretched from size 1.
2. `__add__`, `__mul__`, `__neg__` and `__sub__`. For `out = a * b`, the local derivatives are `d out/d a = b` and `d out/d b = a`, so `a` receives `grad * b.data` (unbroadcast to `a`'s shape).
3. `sum(axis=None, keepdims=False)`: every input element contributes once, so the upstream gradient is copied back to every element. If the summed axes were dropped, put them back with `np.expand_dims` before broadcasting.
4. `backward(grad=None)`: build a **topological order** (each tensor after everything it was made from), seed `self.grad` (ones for a single number; otherwise the caller must pass a gradient), then call every node's `_backward(node.grad)` in **reverse** order.
5. Finally, **free the graph**, as PyTorch does. After the reverse pass, set each node's `_backward` to a do-nothing function and its `_parents` to `()`. Then a loss you keep around (say, in a list of losses) no longer holds every intermediate array of its forward pass in memory. That's also why PyTorch complains if you call `backward()` twice on the same graph.

```python
x = Tensor([3.0], requires_grad=True)
y = x * x + x        # dy/dx = 2x + 1
y.backward()
x.grad               # array([7.])
```

The shortcuts at the bottom of the file (`/`, `**`, `@`, `exp()`, `mean()` and friends) call functions you'll write in the next step. Leave them as they are.

--- starter
"""The Tensor: an n-dimensional array that remembers how it was made, so gradients can flow back."""
import numpy as np

_grad_enabled = True


def is_grad_enabled():
    return _grad_enabled


class no_grad:
    """Inside `with no_grad():` new tensors don't record how they were made: no graph, no gradients.
    Use it for evaluation and for optimiser updates."""

    def __enter__(self):
        global _grad_enabled
        self._previous = _grad_enabled
        _grad_enabled = False
        return self

    def __exit__(self, *exc):
        global _grad_enabled
        _grad_enabled = self._previous
        return False


def unbroadcast(grad, shape):
    """Sum `grad` until it has `shape` again, undoing NumPy broadcasting.

    If x of shape (3,) was added to y of shape (2, 3), the result and its gradient have shape (2, 3),
    but x's gradient must have shape (3,): every row used x, so the rows' gradients add up.
    """
    # TODO 1. Sum away the leading axes that broadcasting added.
    # TODO 2. Sum over every axis where `shape` has size 1 but `grad` doesn't (keepdims=True).
    raise NotImplementedError('unbroadcast')


def _no_backward(grad):
    pass


def _ops():
    # The extra operations live in ops.py; importing lazily avoids a circular import.
    from . import ops

    return ops


class Tensor:
    """An array of float64 numbers. Operations on tensors build a graph that backward() walks in reverse."""

    def __init__(self, data, requires_grad=False, _parents=(), _op=''):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self.requires_grad = bool(requires_grad)
        self._parents = tuple(_parents)
        self._backward = _no_backward  # called as _backward(grad) with the gradient flowing into this tensor
        self._op = _op

    # ------------------------------------------------------------------ helpers (given)
    @staticmethod
    def ensure(value):
        """Wrap numbers and arrays as (constant) tensors; leave tensors alone."""
        return value if isinstance(value, Tensor) else Tensor(value)

    @staticmethod
    def result(data, parents, op):
        """A tensor computed from `parents`. It records its parents only when a gradient is needed:
        gradients are switched on and at least one parent requires a gradient."""
        track = _grad_enabled and any(p.requires_grad for p in parents)
        return Tensor(data, requires_grad=track, _parents=parents if track else (), _op=op)

    def accumulate(self, grad):
        """Add `grad` into self.grad. Gradients add up when a tensor is used more than once."""
        if not self.requires_grad:
            return
        grad = np.asarray(grad, dtype=np.float64)
        if grad.shape != self.data.shape:
            raise ValueError(f'gradient of shape {grad.shape} does not match tensor of shape {self.data.shape}')
        self.grad = grad.copy() if self.grad is None else self.grad + grad

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def item(self):
        return float(self.data.item())

    def numpy(self):
        return self.data.copy()

    def detach(self):
        """The same values, cut off from the graph."""
        return Tensor(self.data)

    def zero_grad(self):
        self.grad = None

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        grad = ', requires_grad=True' if self.requires_grad else ''
        return f'Tensor({np.array2string(self.data, precision=4, threshold=8)}{grad})'

    # ------------------------------------------------------------------ step 1: the core (yours)
    def __add__(self, other):
        """self + other, with broadcasting. Both inputs have local derivative 1."""
        other = Tensor.ensure(other)
        out = Tensor.result(self.data + other.data, (self, other), '+')

        def _backward(grad):
            # TODO: accumulate grad into self and into other, each unbroadcast to its own shape.
            raise NotImplementedError('__add__ backward')

        out._backward = _backward
        return out

    def __mul__(self, other):
        """self * other (elementwise, with broadcasting)."""
        # TODO: like __add__, but each input's gradient is grad times the *other* input's data.
        raise NotImplementedError('__mul__')

    def __neg__(self):
        """-self"""
        # TODO
        raise NotImplementedError('__neg__')

    def __sub__(self, other):
        """self - other"""
        # TODO: you already have + and unary -.
        raise NotImplementedError('__sub__')

    def sum(self, axis=None, keepdims=False):
        """Sum over all elements (axis=None), one axis, or a tuple of axes."""
        # TODO: forward with self.data.sum(...); backward copies grad back to every element.
        raise NotImplementedError('sum')

    def backward(self, grad=None):
        """Fill in .grad for every tensor this one was computed from."""
        # TODO 1. If this tensor doesn't require a gradient, raise RuntimeError.
        # TODO 2. If grad is None: allowed only for a single number (seed with ones); otherwise raise ValueError.
        # TODO 3. Build a topological order of the graph (parents before children). Use a loop
        #         with an explicit stack rather than recursion, so deep graphs can't overflow the stack.
        # TODO 4. Accumulate the seed gradient into self, then call node._backward(node.grad) in reverse order.
        # TODO 5. Free the graph: give every node a do-nothing _backward and empty _parents.
        raise NotImplementedError('backward')

    # ------------------------------------------------------------------ shortcuts (given)
    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return Tensor.ensure(other) - self

    def __truediv__(self, other):
        return _ops().divide(self, other)

    def __rtruediv__(self, other):
        return _ops().divide(other, self)

    def __pow__(self, exponent):
        return _ops().power(self, exponent)

    def __matmul__(self, other):
        return _ops().matmul(self, other)

    def __rmatmul__(self, other):
        return _ops().matmul(other, self)

    def __getitem__(self, index):
        return _ops().getitem(self, index)

    def exp(self):
        return _ops().exp(self)

    def log(self):
        return _ops().log(self)

    def relu(self):
        return _ops().relu(self)

    def tanh(self):
        return _ops().tanh(self)

    def sqrt(self):
        return _ops().power(self, 0.5)

    def mean(self, axis=None, keepdims=False):
        return _ops().mean(self, axis=axis, keepdims=keepdims)

    def max(self, axis=None, keepdims=False):
        return _ops().max(self, axis=axis, keepdims=keepdims)

    def reshape(self, *shape):
        return _ops().reshape(self, shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape)

    def transpose(self, *axes):
        return _ops().transpose(self, (axes[0] if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else axes) or None)

    @property
    def T(self):
        return _ops().transpose(self, None)

--- hint
`unbroadcast` is two small loops. First `while grad.ndim > len(shape): grad = grad.sum(axis=0)`. Then, for each `axis, size` in `enumerate(shape)`, if `size == 1` but `grad.shape[axis] != 1`, sum that axis with `keepdims=True`.

--- hint
Inside a `_backward(grad)` closure, `grad` is the gradient flowing in from above. For multiplication: `self.accumulate(unbroadcast(grad * other.data, self.shape))`, and the mirror image for `other`. `__neg__` sends back `-grad`, and `__sub__` is one line: `return self + (-Tensor.ensure(other))`.

--- hint
For `backward`, a classic iterative topological sort pushes `(node, expanded)` pairs onto a stack. When you pop a node for the first time, push `(node, True)` and then its unvisited parents. When you pop `(node, True)`, append it to `order`. Reversing `order` gives the output first and the leaves last. Call `node._backward(node.grad)` on each, skipping nodes whose `grad` is still `None`.

--- hint
To free the graph, loop over your topological order once more after the reverse pass: `node._backward = _no_backward` (or `lambda grad: None`) and `node._parents = ()`.

--- hint
For `sum` with `axis` set and `keepdims=False`, the gradient has fewer dimensions than the input. Re-insert each summed axis with `np.expand_dims(grad, a)` (axes sorted, negatives turned positive with `a % self.ndim`), then `np.broadcast_to(grad, self.shape)`.

--- tests
import numpy as np
import pytest

from minigrad import Tensor, no_grad
from minigrad.gradcheck import gradcheck
from minigrad.tensor import unbroadcast


def test_add_values_and_gradients():
    a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = Tensor([10.0, 20.0, 30.0], requires_grad=True)
    c = a + b
    assert np.allclose(c.data, [11, 22, 33])
    c.sum().backward()
    assert np.allclose(a.grad, [1, 1, 1]), 'd(a + b)/da should be 1 for every element'
    assert np.allclose(b.grad, [1, 1, 1])


def test_mul_sends_back_the_other_input():
    a = Tensor([2.0, -3.0], requires_grad=True)
    b = Tensor([5.0, 4.0], requires_grad=True)
    (a * b).sum().backward()
    assert np.allclose(a.grad, [5, 4]), 'd(a * b)/da should be b'
    assert np.allclose(b.grad, [2, -3]), 'd(a * b)/db should be a'


def test_numbers_mix_with_tensors():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = 3 * x + 1 - x * 2 + (5 - x) * 0.5
    assert np.allclose(y.data, [4.0, 4.5])
    y.sum().backward()
    assert np.allclose(x.grad, [0.5, 0.5])


def test_unbroadcast():
    g = np.ones((4, 2, 3))
    assert unbroadcast(g, (3,)).shape == (3,) and np.allclose(unbroadcast(g, (3,)), 8)
    assert unbroadcast(g, (2, 1)).shape == (2, 1) and np.allclose(unbroadcast(g, (2, 1)), 12)
    assert unbroadcast(g, (1, 1, 3)).shape == (1, 1, 3) and np.allclose(unbroadcast(g, (1, 1, 3)), 8)
    assert unbroadcast(g, (4, 2, 3)).shape == (4, 2, 3)
    assert unbroadcast(np.ones((2, 3)), ()).shape == ()


def test_broadcasting_gradients_have_the_input_shape():
    a = Tensor(np.ones((2, 3)), requires_grad=True)
    b = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    (a * b + b).sum().backward()
    assert b.grad.shape == (3,), f'the gradient of b should have shape (3,), not {b.grad.shape}'
    assert np.allclose(b.grad, [4, 4, 4])
    assert np.allclose(a.grad, [[1, 2, 3], [1, 2, 3]])


def test_sum_over_axes():
    x = np.random.default_rng(0).normal(size=(3, 4))
    gradcheck(lambda t: (t.sum(axis=0) * Tensor([1.0, 2.0, 3.0, 4.0])).sum(), [x])
    gradcheck(lambda t: (t.sum(axis=1, keepdims=True) * t).sum(), [x])
    gradcheck(lambda t: (t.sum(axis=-1) * Tensor([1.0, -1.0, 2.0])).sum(), [x])
    assert Tensor(np.ones((2, 3, 4))).sum(axis=(0, 2)).shape == (3,)


def test_a_tensor_used_twice_gets_both_gradients():
    x = Tensor([3.0], requires_grad=True)
    y = x * x + x
    y.backward()
    assert np.allclose(x.grad, [7.0]), 'y = x*x + x, so dy/dx = 2x + 1 = 7'


def test_diamond_graph():
    x = Tensor([2.0], requires_grad=True)
    a = x * 3
    b = x * x
    (a * b).backward()  # 3x * x^2 = 3x^3, derivative 9x^2 = 36
    assert np.allclose(x.grad, [36.0])


def test_deep_graph():
    x = Tensor(1.5, requires_grad=True)
    y = x
    for _ in range(600):
        y = y * 1.0 + 0.0
    y.backward()
    assert np.allclose(x.grad, 1.0)


def test_gradients_accumulate_until_zeroed():
    x = Tensor([1.0, 2.0], requires_grad=True)
    (x * 2).sum().backward()
    (x * 3).sum().backward()
    assert np.allclose(x.grad, [5, 5]), 'a second backward() should add to the gradient'
    x.zero_grad()
    assert x.grad is None


def test_backward_needs_a_number_or_a_gradient():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = x * 2
    with pytest.raises(ValueError):
        y.backward()
    y.backward(np.array([1.0, 10.0]))
    assert np.allclose(x.grad, [2, 20])
    with pytest.raises(RuntimeError):
        Tensor([1.0]).backward()


def test_backward_frees_the_graph():
    import gc
    import weakref

    gc.disable()  # prove the graph frees itself without Python's cycle collector
    try:
        x = Tensor(np.ones(3), requires_grad=True)
        middle = x * 2
        alive = weakref.ref(middle)
        loss = (middle * middle).sum()
        loss.backward()
        assert loss._parents == (), 'after backward() the graph should be freed: set every node’s _parents to ()'
        del middle, loss
        assert alive() is None, 'intermediate tensors must be freed once the loss is dropped (a _backward closure must not refer to its own tensor)'
        assert np.allclose(x.grad, [8, 8, 8])
    finally:
        gc.enable()


def test_no_grad_and_constants():
    x = Tensor([1.0, 2.0], requires_grad=True)
    with no_grad():
        y = x * 2 + 1
    assert not y.requires_grad and y._parents == (), 'inside no_grad() nothing should be recorded'
    c = Tensor([5.0, 6.0])
    (x * c).sum().backward()
    assert c.grad is None, 'constants never get a gradient'
