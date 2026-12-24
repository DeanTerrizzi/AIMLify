---
id: derivatives-chain-rule
title: Derivatives, Gradients and the Chain Rule
summary: Slopes, partial derivatives, gradients that point uphill, and the chain rule that makes training neural networks possible.
minutes: 18
xp: 60
tags: calculus, gradients, chain rule
---

Training a model means adjusting its parameters to reduce a loss. To do that we need to know, for every parameter, *which way is downhill and how steep it is*. That's exactly what a derivative tells you.

## Derivatives as sensitivities

The derivative $f'(x)$ is the slope of $f$ at $x$: if you nudge $x$ by a tiny $h$, the output changes by about $f'(x)\,h$.

$$f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

The rules you'll actually use:

| Function | Derivative |
|---|---|
| $x^n$ | $n x^{n-1}$ |
| $e^x$ | $e^x$ |
| $\ln x$ | $1/x$ |
| $\sigma(x) = \frac{1}{1 + e^{-x}}$ | $\sigma(x)\big(1 - \sigma(x)\big)$ |
| $\max(0, x)$ (ReLU) | $1$ if $x > 0$, else $0$ |

## Partial derivatives and the gradient

A loss depends on many parameters. The **partial derivative** $\partial L/\partial w_j$ is the slope when you move only $w_j$. Stack them all and you get the **gradient**:

$$\nabla L(w) = \left(\frac{\partial L}{\partial w_1}, \dots, \frac{\partial L}{\partial w_d}\right).$$

The gradient points in the direction of **steepest increase**, and its length says how steep that is. To reduce the loss, step the opposite way. That one idea is gradient descent, the subject of the next lesson.

For the squared error of a single prediction, $L = (wx + b - y)^2$:

$$\frac{\partial L}{\partial w} = 2(wx + b - y)\,x, \qquad \frac{\partial L}{\partial b} = 2(wx + b - y).$$

## The chain rule

Models are compositions of functions: a linear step, then an activation, then another linear step, then a loss. The **chain rule** says the derivative of a composition is the product of the derivatives along the way:

$$\frac{d}{dx} f\big(g(x)\big) = f'\big(g(x)\big)\, g'(x).$$

In Leibniz notation it reads like fractions cancelling: if $L$ depends on $a$, which depends on $z$, which depends on $w$,

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a}\cdot\frac{\partial a}{\partial z}\cdot\frac{\partial z}{\partial w}.$$

**Backpropagation** is just the chain rule applied systematically, from the loss backwards through every operation, reusing each intermediate result so the whole gradient costs only about as much as a couple of extra forward passes. Step through it node by node in the lab:

:::widget backprop
:::

## Check your gradients numerically

When you write gradient code by hand, compare it with a finite difference:

$$\frac{\partial L}{\partial w} \approx \frac{L(w + h) - L(w - h)}{2h}, \qquad h \approx 10^{-5}.$$

If the two disagree beyond the fourth or fifth digit, your analytic gradient has a bug. Every deep-learning framework's test suite does this check.

:::exercise
id: calc-numeric-grad
title: A numerical gradient checker
--- prompt
Write `numeric_grad(f, w, h=1e-5)` that returns the gradient of a scalar function `f` at the point `w` (a 1-D NumPy array), using central differences: perturb one coordinate at a time by `+h` and `-h`. Don't modify the caller's `w`.
--- starter
import numpy as np

def numeric_grad(f, w, h=1e-5):
    w = np.asarray(w, dtype=float)
    return np.zeros_like(w)
--- solution
import numpy as np

def numeric_grad(f, w, h=1e-5):
    w = np.array(w, dtype=float)
    g = np.zeros_like(w)
    for i in range(w.size):
        old = w[i]
        w[i] = old + h
        up = f(w)
        w[i] = old - h
        down = f(w)
        w[i] = old
        g[i] = (up - down) / (2 * h)
    return g
--- tests
import numpy as np
f = lambda w: w[0] ** 2 + 3 * w[0] * w[1] + np.sin(w[1])
w0 = np.array([1.0, 2.0])
g = numeric_grad(f, w0)
exact = np.array([2 * 1.0 + 3 * 2.0, 3 * 1.0 + np.cos(2.0)])
assert np.allclose(g, exact, atol=1e-6), "Compare with the analytic gradient (2w0 + 3w1, 3w0 + cos w1)"
assert np.allclose(w0, [1.0, 2.0]), "Don't modify the input array"
x, y = np.array([0.5, -1.0, 2.0]), 1.0
loss = lambda w: (w @ x - y) ** 2
w = np.array([0.1, 0.2, 0.3])
assert np.allclose(numeric_grad(loss, w), 2 * (w @ x - y) * x, atol=1e-6), "Squared-error gradient is 2(w·x − y)x"
--- hint
Copy `w` first with `np.array(w, dtype=float)`. For each index, evaluate `f` at `w + h·eᵢ` and `w − h·eᵢ`, then restore the value.
:::

:::quiz
Q: What is the derivative of f(x) = x³ at x = 2?
= 12
E: f'(x) = 3x², so f'(2) = 12.

Q: Which direction does the gradient of a loss point?
+ Towards the steepest increase of the loss
- Towards the steepest decrease of the loss
- Towards the origin
E: That's why gradient descent steps in the direction of the negative gradient.

Q: If σ(z) = 0.8, what is the derivative of the sigmoid at that z?
= 0.16
E: σ'(z) = σ(z)(1 − σ(z)) = 0.8 × 0.2 = 0.16.

Q: Backpropagation is best described as…
- a way to choose the learning rate for each layer
+ the chain rule applied backwards
- a numerical approximation using finite differences
E: Backprop computes exact gradients with the chain rule, and reuses intermediate results to do it efficiently. Finite differences are for checking.
:::
