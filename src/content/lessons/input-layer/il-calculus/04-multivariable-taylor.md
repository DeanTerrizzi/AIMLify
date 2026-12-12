---
id: multivariable-taylor
title: Jacobians, Hessians and Taylor Approximations
summary: Derivatives for functions of many variables. Jacobians for chaining layers, Hessians for curvature, and the Taylor approximation that explains gradient descent, learning-rate limits and Newton's method.
minutes: 22
xp: 85
tags: calculus, hessian, jacobian, taylor series, newton's method
added: 0.5.0
---

The gradient tells you which way is downhill. This lesson adds the rest of the local picture: how outputs respond when *several* inputs change (the **Jacobian**), how the slope itself changes (the **Hessian**), and how to combine them into a simple approximation of any smooth function (the **Taylor expansion**). Together they explain why learning rates have limits and why some problems train slowly.

## The Jacobian: derivatives of vector functions

A neural-network layer maps a vector to a vector, $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$. Its derivative is a matrix, the **Jacobian**:

$$J_{ij} = \frac{\partial f_i}{\partial x_j}, \qquad J \in \mathbb{R}^{m \times n}.$$

Row $i$ is the gradient of output $i$. For a linear layer $\mathbf{f}(\mathbf{x}) = W\mathbf{x}$, the Jacobian is simply $W$. The chain rule becomes matrix multiplication: if $\mathbf{y} = \mathbf{f}(\mathbf{g}(\mathbf{x}))$, then $J_{\mathbf{y}} = J_{\mathbf{f}}\,J_{\mathbf{g}}$.

Backpropagation is this chain rule applied from the loss backwards. Because the loss is a single number, the computation starts from a row vector (the gradient of the loss) and multiplies it by one Jacobian after another, a **vector–Jacobian product**, without ever building the full matrices. That's why computing a gradient costs only a small multiple of the forward pass.

## The Hessian: curvature

For a scalar function $f: \mathbb{R}^n \to \mathbb{R}$, the **Hessian** collects the second derivatives:

$$H_{ij} = \frac{\partial^2 f}{\partial x_i\,\partial x_j}.$$

It's symmetric for smooth functions, and it describes **curvature**: how quickly the gradient changes as you move. Its eigenvalues measure the curvature along its eigenvectors, the principal directions:

- All eigenvalues positive: the surface curves up in every direction, so a flat point is a **minimum**.
- All negative: a **maximum**.
- Mixed signs: a **saddle point**, up in some directions and down in others. In high-dimensional neural networks, most flat points are saddles, not bad local minima.

## Taylor approximations

Near a point, any smooth function looks like a simple polynomial. In one dimension,

$$f(x + h) \approx f(x) + f'(x)\,h + \tfrac{1}{2} f''(x)\,h^2.$$

In many dimensions, the same idea with the gradient and the Hessian:

$$f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top\mathbf{h} + \tfrac{1}{2}\,\mathbf{h}^\top H\,\mathbf{h}.$$

The first-order part is a tilted plane, and the second-order part adds a bowl. This one formula explains a surprising amount of optimisation.

## What Taylor tells you about training

**Why learning rates have a ceiling.** On a quadratic bowl whose largest Hessian eigenvalue is $\lambda_{\max}$, gradient descent is stable only if

$$\eta < \frac{2}{\lambda_{\max}}.$$

Along the steepest-curving direction, a bigger step overshoots further than it started, and the iterates blow up. That's the multi-dimensional version of the $\eta < 1$ rule you derived for $w^2$.

**Why ill-conditioned problems are slow.** The learning rate must respect the *largest* curvature, but progress along the flattest direction is governed by the *smallest*. Their ratio, the **condition number** $\kappa = \lambda_{\max}/\lambda_{\min}$, sets how many steps plain gradient descent needs, roughly proportional to $\kappa$. Feature standardisation, normalisation layers and adaptive optimisers all exist partly to tame it.

**Newton's method.** Instead of a fixed small step, jump straight to the bottom of the local quadratic. Setting the gradient of the Taylor model to zero gives

$$\mathbf{x}_{\text{new}} = \mathbf{x} - H^{-1}\nabla f(\mathbf{x}).$$

On an exact quadratic, one Newton step lands on the minimum. Near a minimum of a smooth function it converges extremely fast. So why don't we train neural networks with it? A model with $10^9$ parameters has a Hessian with $10^{18}$ entries, so it can't even be stored. Practical methods approximate curvature cheaply instead: Adam's per-parameter scaling, L-BFGS, and Shampoo-style preconditioners.

:::callout formula Finite differences
You can check any derivative numerically: $\frac{\partial f}{\partial x_i} \approx \frac{f(\mathbf{x} + h\mathbf{e}_i) - f(\mathbf{x} - h\mathbf{e}_i)}{2h}$, where $\mathbf{e}_i$ is the $i$-th unit vector. This **central difference** is accurate to order $h^2$. Gradient checking with it is how you test a hand-written backward pass.
:::

:::exercise
id: calc-hessian-newton
title: Numerical gradients, Hessians and a Newton step
--- prompt
Write three functions for a scalar function `f` of a NumPy vector:

- `num_grad(f, x, h=1e-5)`: the gradient by central differences.
- `num_hessian(f, x, h=1e-4)`: the Hessian, by taking central differences of `num_grad` (column $j$ is $\frac{\nabla f(\mathbf{x} + h\mathbf{e}_j) - \nabla f(\mathbf{x} - h\mathbf{e}_j)}{2h}$). Symmetrise the result with $(H + H^\top)/2$.
- `newton_step(f, x)`: returns $\mathbf{x} - H^{-1}\nabla f(\mathbf{x})$, using `np.linalg.solve` rather than an explicit inverse.
--- starter
import numpy as np

def num_grad(f, x, h=1e-5):
    return np.zeros(len(x))


def num_hessian(f, x, h=1e-4):
    return np.zeros((len(x), len(x)))


def newton_step(f, x):
    return np.asarray(x, dtype=float)
--- solution
import numpy as np

def num_grad(f, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def num_hessian(f, x, h=1e-4):
    x = np.asarray(x, dtype=float)
    n = len(x)
    H = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        H[:, j] = (num_grad(f, x + e) - num_grad(f, x - e)) / (2 * h)
    return (H + H.T) / 2


def newton_step(f, x):
    x = np.asarray(x, dtype=float)
    return x - np.linalg.solve(num_hessian(f, x), num_grad(f, x))
--- tests
import numpy as np
f = lambda v: v[0] ** 2 + 3 * v[0] * v[1] + 2 * v[1] ** 2 - v[0]
x0 = np.array([1.0, -2.0])
assert np.allclose(num_grad(f, x0), [2 * 1 + 3 * -2 - 1, 3 * 1 + 4 * -2], atol=1e-6), "Gradient: (2x + 3y - 1, 3x + 4y)"
H = num_hessian(f, x0)
assert np.allclose(H, [[2, 3], [3, 4]], atol=1e-4), "The Hessian of this quadratic is [[2, 3], [3, 4]] everywhere"
assert np.allclose(H, H.T), "The Hessian should be symmetric"
q = lambda v: (v[0] - 1) ** 2 + 10 * (v[1] + 2) ** 2 + v[0] * v[1]
x1 = newton_step(q, np.array([5.0, 5.0]))
assert np.allclose(x1, [80 / 39, -82 / 39], atol=1e-3), "On a quadratic, one Newton step lands on the minimum, (80/39, -82/39)"
--- hint
In `num_grad`, perturb one coordinate at a time with a vector `e` that is zero except for `h` in position `i`. `num_hessian` does the same thing to `num_grad` instead of `f`. For the step: `x - np.linalg.solve(H, g)`.
:::

:::quiz
Q: A layer maps R³ to R². What is the shape of its Jacobian (rows × columns)?
+ 2 × 3
- 3 × 2
- 3 × 3
- 2 × 2
E: One row per output (2) and one column per input (3).

Q: At a flat point, the Hessian has eigenvalues 4 and −1. What kind of point is it?
- A minimum
- A maximum
+ A saddle point
- It can't be determined
E: The surface curves up along one direction and down along the other.

Q: On a quadratic whose largest Hessian eigenvalue is 10, what is the largest stable learning rate for gradient descent?
= 0.2
E: Stability needs η < 2 / λ_max = 2 / 10 = 0.2.

Q: Why isn't Newton's method used directly to train large neural networks?
+ The Hessian is far too large to store or invert
- It never converges
- It only works for linear models
- It needs labels that gradient descent doesn't
E: With n parameters the Hessian has n² entries, so approximate curvature methods are used instead.

Q: How many Newton steps does it take to reach the minimum of a convex quadratic from any start?
= 1
E: The Taylor model of a quadratic is exact, so jumping to its minimum lands on the true minimum.
:::
