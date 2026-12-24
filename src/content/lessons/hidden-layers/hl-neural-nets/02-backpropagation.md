---
id: backpropagation
title: Backpropagation
summary: Computing every gradient in one backward pass. Computation graphs, local gradients, the matrix form for a whole layer, and checking it all numerically.
minutes: 22
xp: 80
tags: backpropagation, neural networks, gradients
---

Training a network needs the gradient of the loss with respect to every weight, possibly billions of them. Computing each one separately would be hopeless. **Backpropagation** gets all of them in one backward pass that costs only about twice as much as the forward pass. It's the chain rule plus bookkeeping, and it's the most important algorithm in deep learning.

## Computation graphs

Write the forward computation as a graph of simple operations. For one neuron with a squared-error loss:

$$z = w_1x_1 + w_2x_2 + b, \qquad a = \sigma(z), \qquad L = (a - y)^2.$$

Going **forward** computes each value from its inputs. Going **backward**, each node receives $\partial L/\partial(\text{its output})$ from above and passes $\partial L/\partial(\text{its inputs})$ down, using only its **local** derivative:

- $\partial L/\partial a = 2(a - y)$
- $\partial L/\partial z = \partial L/\partial a \cdot \sigma(z)(1 - \sigma(z))$
- $\partial L/\partial w_1 = \partial L/\partial z \cdot x_1$, and similarly for $w_2$; $\partial L/\partial b = \partial L/\partial z$

:::widget backprop
:::

Two patterns cover most of it. An **addition** node copies the incoming gradient to each input. A **multiplication** node sends each input the incoming gradient times the *other* input. When a value feeds several later nodes, its gradient is the **sum** of what flows back along each path.

## A whole layer at once

For a batch $X$ ($n \times d$), a dense layer computes $Z = XW + b$ and $A = \phi(Z)$. Given the upstream gradient $\partial L/\partial A$ (same shape as $A$):

$$\begin{aligned} \frac{\partial L}{\partial Z} &= \frac{\partial L}{\partial A} \odot \phi'(Z) \\[0.8em] \frac{\partial L}{\partial W} &= X^\top \frac{\partial L}{\partial Z} \\[0.8em] \frac{\partial L}{\partial b} &= \sum_{\text{rows}} \frac{\partial L}{\partial Z} \\[0.8em] \frac{\partial L}{\partial X} &= \frac{\partial L}{\partial Z}\, W^\top \end{aligned}$$

Check the shapes and the formulas almost write themselves: $\partial L/\partial W$ must have $W$'s shape $(d \times h)$, and $X^\top (d \times n)$ times $\partial L/\partial Z$ $(n \times h)$ is the only product that fits.

For a sigmoid output with binary cross-entropy (or softmax with cross-entropy), the output gradient simplifies to

$$\frac{\partial L}{\partial Z_{\text{out}}} = \frac{1}{n}(\hat P - Y),$$

predictions minus targets, the same tidy form as in logistic regression.

## Why it's efficient

Every intermediate gradient is computed once and reused by everything below it. The backward pass costs roughly twice the forward pass, so the full gradient costs about three forward passes, whatever the number of parameters. The price is **memory**: the forward pass must keep its intermediate activations for the backward pass, and that's why activation memory dominates large training runs.

:::callout interview Interview insight
"Derive the gradients of a two-layer network" is a staple of research and ML-engineering interviews. Write the forward pass with shapes, then go backwards one line at a time, checking each gradient has the same shape as the thing it's the gradient of. Finish by saying you'd verify it with a finite-difference check.
:::

:::exercise
id: nn-backprop-2layer
title: Backprop for a two-layer network
--- prompt
Implement `forward_backward(X, y, W1, b1, W2, b2)` for the network $H = \tanh(XW_1 + b_1)$, $\hat p = \sigma(HW_2 + b_2)$ with mean binary cross-entropy loss, where `X` is `(n, d)`, `y` is `(n,)` of 0/1 labels, `W1` is `(d, h)`, `b1` is `(h,)`, `W2` is `(h, 1)` and `b2` is `(1,)`. Return `(loss, dW1, db1, dW2, db2)`, each gradient shaped like its parameter.
--- starter
import numpy as np

def forward_backward(X, y, W1, b1, W2, b2):
    loss = 0.0
    return loss, np.zeros_like(W1), np.zeros_like(b1), np.zeros_like(W2), np.zeros_like(b2)
--- solution
import numpy as np

def forward_backward(X, y, W1, b1, W2, b2):
    n = len(X)
    H = np.tanh(X @ W1 + b1)
    z = H @ W2 + b2
    p = 1 / (1 + np.exp(-z))
    yy = y.reshape(-1, 1)
    loss = float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
    dz = (p - yy) / n
    dW2 = H.T @ dz
    db2 = dz.sum(axis=0)
    dH = dz @ W2.T
    dA = dH * (1 - H ** 2)
    dW1 = X.T @ dA
    db1 = dA.sum(axis=0)
    return loss, dW1, db1, dW2, db2
--- tests
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(8, 3))
y = (rng.random(8) < 0.5).astype(float)
params = [rng.normal(size=(3, 4)) * 0.5, rng.normal(size=4) * 0.1, rng.normal(size=(4, 1)) * 0.5, rng.normal(size=1) * 0.1]
loss, *grads = forward_backward(X, y, *params)
assert np.isfinite(loss) and loss > 0, "The loss should be a positive number"
for g, p in zip(grads, params):
    assert g.shape == p.shape, f"Gradient shape {g.shape} should match parameter shape {p.shape}"
h = 1e-6
for k, p in enumerate(params):
    num = np.zeros_like(p)
    for idx in np.ndindex(p.shape):
        old = p[idx]
        p[idx] = old + h
        up = forward_backward(X, y, *params)[0]
        p[idx] = old - h
        down = forward_backward(X, y, *params)[0]
        p[idx] = old
        num[idx] = (up - down) / (2 * h)
    assert np.allclose(grads[k], num, atol=1e-6), f"Gradient {['dW1', 'db1', 'dW2', 'db2'][k]} doesn't match the numerical gradient"
--- hint
Forward: `H = tanh(X @ W1 + b1)`, `p = sigmoid(H @ W2 + b2)`. Backward: `dz = (p - y[:, None]) / n`, `dW2 = H.T @ dz`, `dH = dz @ W2.T`, `dA = dH * (1 - H**2)`, `dW1 = X.T @ dA`. Biases sum over the batch.
:::

:::quiz
Q: In a computation graph, what does a multiplication node z = x·y send back to x?
+ The incoming gradient times y
- The incoming gradient unchanged
- The incoming gradient times x
E: ∂z/∂x = y, so by the chain rule x receives (∂L/∂z)·y.

Q: A value feeds into two later operations. How is its gradient computed?
+ By summing the gradients flowing back from both operations
- By taking the larger of the two gradients
- By averaging them
E: The multivariable chain rule adds the contributions from every path.

Q: For Z = XW with X of shape (32, 100) and W of shape (100, 10), what is the shape of ∂L/∂W? Enter the number of rows.
= 100
E: ∂L/∂W = Xᵀ(∂L/∂Z) has W's shape, (100, 10).

Q: Why does training large networks use so much memory?
+ Intermediate activations from the forward pass must be stored for the backward pass
- Gradients are stored as strings
- Backpropagation computes each gradient many times
E: Every layer's activations are needed to compute gradients on the way back. Activation checkpointing trades recomputation for memory.
:::
