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
    shape = tuple(shape)
    # Broadcasting adds leading axes: sum them away.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # It also stretches axes of size 1: sum those, keeping the axis.
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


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
        self._backward = _no_backward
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

    # ------------------------------------------------------------------ step 1: the core
    def __add__(self, other):
        other = Tensor.ensure(other)
        out = Tensor.result(self.data + other.data, (self, other), '+')

        def _backward(grad):
            self.accumulate(unbroadcast(grad, self.shape))
            other.accumulate(unbroadcast(grad, other.shape))

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = Tensor.ensure(other)
        out = Tensor.result(self.data * other.data, (self, other), '*')

        def _backward(grad):
            self.accumulate(unbroadcast(grad * other.data, self.shape))
            other.accumulate(unbroadcast(grad * self.data, other.shape))

        out._backward = _backward
        return out

    def __neg__(self):
        out = Tensor.result(-self.data, (self,), 'neg')

        def _backward(grad):
            self.accumulate(-grad)

        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (-Tensor.ensure(other))

    def sum(self, axis=None, keepdims=False):
        out = Tensor.result(self.data.sum(axis=axis, keepdims=keepdims), (self,), 'sum')

        def _backward(grad):
            if axis is not None and not keepdims:
                axes = axis if isinstance(axis, tuple) else (axis,)
                for a in sorted(a % self.ndim for a in axes):
                    grad = np.expand_dims(grad, a)
            self.accumulate(np.broadcast_to(grad, self.shape))

        out._backward = _backward
        return out

    def backward(self, grad=None):
        """Fill in .grad for every tensor this one was computed from."""
        if not self.requires_grad:
            raise RuntimeError('backward() was called on a tensor that does not require a gradient')
        if grad is None:
            if self.data.size != 1:
                raise ValueError('backward() needs an explicit gradient for a tensor with more than one element')
            grad = np.ones_like(self.data)
        # Topological order: every tensor comes after the tensors it was made from.
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for parent in node._parents:
                if id(parent) not in seen:
                    stack.append((parent, False))
        self.accumulate(np.broadcast_to(np.asarray(grad, dtype=np.float64), self.shape))
        for node in reversed(order):
            if node.grad is not None:
                node._backward(node.grad)
        # Free the graph, like PyTorch: a loss you keep around (say, in a list) no longer holds every
        # intermediate array of its forward pass in memory.
        for node in order:
            node._backward = _no_backward
            node._parents = ()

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
