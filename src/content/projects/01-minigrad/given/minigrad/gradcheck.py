"""Gradient checking: compare backward() against finite differences. The tests use it, and so can you.

    from minigrad.gradcheck import gradcheck
    gradcheck(lambda a, b: (a * b).sum(), [np.random.randn(3), np.random.randn(3)])
"""
import numpy as np

from .tensor import Tensor


def numerical_gradient(f, arrays, eps=1e-6):
    """Central differences of the scalar f(*arrays) with respect to each array."""
    grads = []
    for x in arrays:
        g = np.zeros_like(x)
        it = np.nditer(x, flags=['multi_index'])
        for _ in it:
            i = it.multi_index
            old = x[i]
            x[i] = old + eps
            plus = f(*arrays)
            x[i] = old - eps
            minus = f(*arrays)
            x[i] = old
            g[i] = (plus - minus) / (2 * eps)
        grads.append(g)
    return grads


def gradcheck(fn, arrays, atol=1e-5, rtol=1e-4):
    """Check that fn (Tensors → scalar Tensor) has correct gradients at `arrays` (float64 NumPy arrays).
    Returns the analytic gradients; raises AssertionError with details if they disagree."""
    arrays = [np.array(a, dtype=np.float64) for a in arrays]
    tensors = [Tensor(a.copy(), requires_grad=True) for a in arrays]
    out = fn(*tensors)
    out.backward()
    numeric = numerical_gradient(lambda *xs: fn(*[Tensor(x) for x in xs]).item(), arrays)
    for k, (t, n) in enumerate(zip(tensors, numeric)):
        assert t.grad is not None, f'input {k} got no gradient (is it connected to the output?)'
        if not np.allclose(t.grad, n, atol=atol, rtol=rtol):
            worst = np.unravel_index(np.argmax(np.abs(t.grad - n)), n.shape) if n.ndim else ()
            raise AssertionError(f'gradient of input {k} is wrong at {worst}: backward() gave {t.grad[worst]:.6g}, finite differences give {n[worst]:.6g}')
    return [t.grad for t in tensors]
