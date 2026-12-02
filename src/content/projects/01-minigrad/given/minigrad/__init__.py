"""minigrad: a small deep-learning library with automatic differentiation, built from scratch on NumPy.

    import minigrad as mg
    x = mg.Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x * x).sum()
    y.backward()
    x.grad  # array([2., 4., 6.])
"""
from .tensor import Tensor, is_grad_enabled, no_grad
from . import data, functional, nn, ops, optim

__all__ = ['Tensor', 'no_grad', 'is_grad_enabled', 'data', 'functional', 'nn', 'ops', 'optim']
__version__ = '0.1.0'
