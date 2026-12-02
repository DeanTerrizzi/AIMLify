---
id: optim
title: Optimisers
file: minigrad/optim.py
xp: 60
minutes: 45
---
--- prompt
Gradients say which way is downhill; an **optimiser** decides how far to step. Two optimisers cover most of deep learning, and interviewers expect you to write both from memory.

**SGD with momentum.** Plain gradient descent is `p ← p − lr·g`. Momentum keeps a running velocity, `v ← μ·v + g`, then steps `p ← p − lr·v`. That smooths noisy gradients and speeds up travel along long, gentle valleys. Here `weight_decay` is classic L2: add `wd · p` to the gradient first.

**Adam** keeps a running mean of the gradients, $m$, and of their squares, $v$:

$$m \leftarrow \beta_1 m + (1-\beta_1) g, \qquad v \leftarrow \beta_2 v + (1-\beta_2) g^2$$

Both start at zero, so early on they're biased towards zero. Correct them with $\hat m = m/(1-\beta_1^t)$ and $\hat v = v/(1-\beta_2^t)$, where $t$ counts steps from 1. Then step $p \leftarrow p - \text{lr}\cdot\hat m/(\sqrt{\hat v}+\epsilon)$. One consequence makes a good interview question: thanks to the correction, Adam's very first step moves each parameter by about `lr`, whatever the gradient's size.

Use **decoupled** weight decay (AdamW): shrink the weights directly, `p ← p − lr·wd·p`, instead of adding to the gradient. Adding L2 to the gradient interacts badly with Adam's per-parameter scaling, which is why AdamW became the standard.

Finally, **`clip_grad_norm(params, max_norm)`**: compute the L2 norm of *all* the gradients together. If it exceeds `max_norm`, scale every gradient by the same factor so the total equals `max_norm`. Return the norm from **before** clipping, which is worth logging: spikes warn you a run is about to diverge. Transformers are usually trained with it.

Rules for every optimiser: skip parameters whose `grad` is `None`, and update `.data` directly so no graph is built.

--- starter
"""Optimisers update parameters from their gradients. Updates change .data in place and build no graph."""
import numpy as np


class Optimizer:
    def __init__(self, params, lr):
        self.params = list(params)
        if not self.params:
            raise ValueError('the optimiser got no parameters')
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and L2 weight decay (added to the gradient)."""

    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocity = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        # TODO
        raise NotImplementedError('SGD.step')


class Adam(Optimizer):
    """Adam with bias correction. weight_decay is decoupled (AdamW): it shrinks weights directly."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        # TODO: count the step, then update every parameter that has a gradient
        raise NotImplementedError('Adam.step')


def clip_grad_norm(params, max_norm):
    """Scale all gradients down together if their combined L2 norm exceeds max_norm. Returns the norm before clipping."""
    # TODO
    raise NotImplementedError('clip_grad_norm')

--- hint
Loop with `for p, v in zip(self.params, self.velocity):` and `continue` when `p.grad is None`. For SGD, `g = p.grad + self.weight_decay * p.data`. With momentum, update the stored velocity in place (`v *= self.momentum; v += g`) and step with `v`.

--- hint
In `Adam.step`, increment `self.t` once per call, before the loop. Inside the loop, apply decoupled decay first (`p.data -= self.lr * self.weight_decay * p.data`), update `m` and `v` in place, then compute `m_hat`, `v_hat` and the step.

--- hint
For `clip_grad_norm`: `total = sqrt(sum of (g ** 2).sum() over every gradient)`. If `total > max_norm`, multiply each gradient by `max_norm / (total + 1e-6)`. Return `float(total)`.

--- tests
import numpy as np
import pytest

from minigrad import Tensor
from minigrad.functional import mse_loss
from minigrad.optim import Adam, SGD, clip_grad_norm


def param(values, grad):
    p = Tensor(np.array(values, dtype=float), requires_grad=True)
    p.grad = np.array(grad, dtype=float)
    return p


def test_sgd_step():
    p = param([1.0, 2.0], [0.5, -1.0])
    SGD([p], lr=0.1).step()
    assert np.allclose(p.data, [0.95, 2.1])


def test_sgd_momentum_and_weight_decay():
    p = param([1.0], [1.0])
    opt = SGD([p], lr=0.1, momentum=0.9)
    opt.step()
    p.grad = np.array([1.0])
    opt.step()
    assert np.allclose(p.data, [0.71]), 'second step: v = 0.9 * 1 + 1 = 1.9, so p = 0.9 - 0.19'
    q = param([2.0], [0.0])
    SGD([q], lr=0.1, weight_decay=0.5).step()
    assert np.allclose(q.data, [1.9])


def test_adam_first_step_moves_by_about_lr():
    p = param([1.0, -1.0, 3.0], [0.001, -50.0, 2.0])
    Adam([p], lr=0.01).step()
    assert np.allclose(p.data, [0.99, -0.99, 2.99], atol=1e-5), 'with bias correction the first step is about lr × sign(gradient)'


def test_adam_matches_the_equations():
    p = param([0.5], [0.0])
    opt = Adam([p], lr=0.1, betas=(0.9, 0.99))
    m = v = 0.0
    x = 0.5
    for t in range(1, 7):
        g = 2 * x
        p.grad = np.array([2 * p.data[0]])
        opt.step()
        m = 0.9 * m + 0.1 * g
        v = 0.99 * v + 0.01 * g * g
        x -= 0.1 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.99**t)) + 1e-8)
        assert np.isclose(p.data[0], x), f'step {t}: expected {x:.6f}, got {p.data[0]:.6f}'


def test_adamw_decay_is_decoupled():
    p = param([2.0], [0.0])
    Adam([p], lr=0.1, weight_decay=0.5).step()
    assert np.allclose(p.data, [1.9]), 'with a zero gradient, only the decay acts: p -= lr * wd * p'


def test_missing_gradients_are_skipped_and_zero_grad_clears():
    a = param([1.0], [1.0])
    b = Tensor([5.0], requires_grad=True)
    opt = SGD([a, b], lr=0.5)
    opt.step()
    assert np.allclose(b.data, [5.0]) and np.allclose(a.data, [0.5])
    Adam([a, b], lr=0.5).step()
    assert np.allclose(b.data, [5.0])
    opt.zero_grad()
    assert a.grad is None
    with pytest.raises(ValueError):
        SGD([], lr=0.1)


def test_clip_grad_norm():
    a = param([0.0, 0.0], [3.0, 0.0])
    b = param([0.0], [4.0])
    norm = clip_grad_norm([a, b], max_norm=1.0)
    assert np.isclose(norm, 5.0), 'return the norm before clipping'
    assert np.isclose(np.sqrt((a.grad**2).sum() + (b.grad**2).sum()), 1.0, atol=1e-4)
    assert np.isclose(a.grad[0] / b.grad[0], 0.75), 'clipping scales every gradient by the same factor'
    c = param([0.0], [0.3])
    assert np.isclose(clip_grad_norm([c], 1.0), 0.3) and np.allclose(c.grad, [0.3])


def test_adam_fits_a_linear_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 3))
    y = (X @ np.array([1.5, -2.0, 0.5]) + 0.3).reshape(-1, 1)
    w = Tensor(np.zeros((3, 1)), requires_grad=True)
    b = Tensor(np.zeros(1), requires_grad=True)
    opt = Adam([w, b], lr=0.1)
    for _ in range(300):
        loss = mse_loss(Tensor(X) @ w + b, Tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert np.allclose(w.data.ravel(), [1.5, -2.0, 0.5], atol=0.05) and np.allclose(b.data, [0.3], atol=0.05)
    assert w._parents == () and w.requires_grad, 'parameter updates must not build a graph'
