---
id: computational-graphs
title: Computational Graphs and Automatic Differentiation
summary: How frameworks turn programs into derivatives. Programs as graphs, forward mode with dual numbers, reverse mode and why a gradient costs only a few forward passes, Jacobian–vector and vector–Jacobian products, gradient rules for tensors, higher derivatives, controlling gradients, and checking them.
minutes: 28
xp: 120
tags: autodiff, computational-graph, backpropagation, jacobian, frameworks
added: 0.5.0
---

In The Forge you built a small engine that records every operation and runs backwards to fill in gradients. This lesson looks at the ideas underneath: what exactly is being computed, the two ways of computing it, what each costs, and how real frameworks handle tensors, higher derivatives and gradients you want to change.

## Programs as graphs

Any numerical program, once it has run, can be written as a sequence of primitive steps, each of which computes one new value from earlier ones:

- $v_1 = x_1 \cdot x_2$
- $v_2 = \sin(x_1)$
- $v_3 = v_1 + v_2$

This sequence is called a **trace**, a **tape** or a Wengert list. Drawing each value as a node and each dependency as an edge gives a **computational graph**, a directed acyclic graph. Loops and branches in the original program leave no mark: the trace records only the steps that actually ran.

There are three ways to differentiate such a program:

- **Symbolic differentiation** manipulates formulas, as a computer-algebra system does. Repeated subexpressions can make the derivative's formula grow far larger than the original, and it can't handle control flow.
- **Numerical differentiation** nudges each input and watches the output. It needs one or two extra evaluations per input, which is hopeless for a billion parameters, and it is inexact (see below).
- **Automatic differentiation**, or autodiff, applies the chain rule to each primitive step of the trace. Its results are exact up to floating-point rounding, and its cost is a small multiple of the program's own.

Autodiff comes in two modes, which differ in the direction they apply the chain rule.

## Forward mode

Forward mode carries, alongside every value, its derivative along one chosen input direction: its **tangent**. A neat way to see it uses **dual numbers**: numbers of the form $a + b\varepsilon$, where $\varepsilon$ is a symbol with $\varepsilon^2 = 0$. Expanding any smooth function gives:

$$f(a + b\varepsilon) = f(a) + f'(a)\,b\,\varepsilon$$

So if you evaluate a program on dual numbers with tangent 1 on the input, the $\varepsilon$ part of the result is the derivative. Each primitive only needs to know its own derivative: the product rule gives $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$, because the $bd\,\varepsilon^2$ term vanishes.

For a function $f: \mathbb{R}^n \to \mathbb{R}^m$ with Jacobian $J$, one forward-mode pass computes a **Jacobian–vector product** (JVP), the change in every output when the inputs move in direction $\dot{x}$:

$$\dot{y} = J \dot{x}$$

The pass costs a small constant multiple of evaluating $f$, and needs no extra memory, because each tangent can be discarded as soon as its value is. The full Jacobian, though, needs $n$ passes, one per input direction.

## Reverse mode

Reverse mode runs the program forwards first, keeping the trace and its intermediate values. Then it walks the trace backwards, carrying for each value $v$ its **adjoint** $\bar{v} = \partial L / \partial v$: how much the final output changes per unit change in $v$. Each step backwards computes a **vector–Jacobian product** (VJP):

$$\bar{x} = J^\top \bar{y}$$

When a value feeds several later steps, its adjoint is the sum of the contributions from each of them. That sum is the multivariable chain rule, and it is why frameworks *accumulate* gradients rather than overwrite them.

One backward pass gives the adjoint of every input at once. So for a scalar loss, the gradient with respect to every parameter costs one forward pass plus one backward pass, a small constant multiple of the forward pass alone (about 2 to 3 times in neural networks) however many parameters there are. This result is sometimes called the cheap gradient principle, and without it, training large models wouldn't be practical.

The price is memory. The backward pass needs the forward pass's intermediate values, in reverse order, so they must all be kept until it reaches them. The memory-planning lesson shows how much that costs, and how to trade some recomputation for it.

Which mode to use depends on the shape of the function. For $f: \mathbb{R}^n \to \mathbb{R}^m$, a full Jacobian costs about $n$ forward-mode passes or $m$ reverse-mode passes. Training has one output, the loss, and millions of inputs, so it uses reverse mode. A function with a handful of inputs and many outputs, such as a simulation's sensitivity to three physical constants, is cheaper in forward mode.

## Gradient rules for tensors

Frameworks never build a Jacobian for a tensor operation. For $Y = AB$ with $A$ of shape $m \times k$ and $B$ of shape $k \times n$, the Jacobian has $mn(mk + kn)$ entries, almost all zero. Each primitive instead comes with a rule that computes its VJP directly. For matrix multiplication, the rule is:

$$\bar{A} = \bar{Y} B^\top, \qquad \bar{B} = A^\top \bar{Y}$$

A useful check: every adjoint has the same shape as its variable, and there is usually only one way to multiply the available matrices to get that shape. The other common rules:

- **Element-wise functions** multiply the adjoint element by element by their derivative: for $y = \tanh(x)$, $\bar{x} = \bar{y} \odot (1 - y^2)$.
- **Broadcasting.** When a value was repeated to match a bigger shape in the forward pass, its adjoint is the *sum* over the repeated axes. A bias of shape $(n)$ added to every row of a $(b, n)$ batch gets the column sums of the output's adjoint.
- **Reductions** reverse to broadcasts: the adjoint of a sum is copied back to every element, a mean also divides by the count, and a max sends it only to the element that won.
- **Indexing** reverses to scatter-adding. An embedding lookup's backward pass adds each row's adjoint into the rows that were looked up, so its gradient is sparse: it is zero for every row that wasn't used.
- **Softmax**, $y = \mathrm{softmax}(z)$, has $\bar{z} = y \odot (\bar{y} - \bar{y} \cdot y)$. Followed by cross-entropy with the true class $t$, the combination simplifies to $\bar{z} = y - \mathrm{onehot}(t)$, which is why frameworks provide the two as one fused, numerically stable operation.

## Higher derivatives

The backward pass is itself a program made of differentiable steps, so it can be differentiated again. A **Hessian–vector product** $Hv$, for instance, is the JVP of the gradient, and costs a few gradient evaluations without ever forming the $n \times n$ Hessian. Hessian–vector products power second-order optimisers, measurements of how sharp a minimum is, and influence functions, which estimate how much each training example affected a prediction. Meta-learning methods such as MAML go further and differentiate through whole steps of training.

Systems such as JAX make these transformations composable: `grad`, `jvp`, `vjp` and `vmap`, which vectorises a function over a batch, can be stacked in any order. For example, `vmap(grad(loss))` gives per-example gradients, which differentially private training needs.

## Controlling gradients

Sometimes you want a gradient other than the true one:

- **Stopping gradients.** `detach` in PyTorch or `stop_gradient` in JAX makes a value act as a constant in the backward pass. Reinforcement learning uses it for bootstrapped targets, and self-distillation uses it for the teacher.
- **The straight-through estimator.** Rounding, sampling and argmax have zero or undefined derivatives. The estimator runs the real operation in the forward pass but treats it as the identity in the backward pass, so gradients flow through anyway. Quantisation-aware training and VQ-VAEs depend on it.
- **Custom gradients.** A framework lets you write the backward rule for a function yourself, to make it numerically stable, to save memory, or to clip or reshape the gradient at one point in the graph.

Points where a function isn't differentiable, such as ReLU at 0, get a conventional value, usually 0, and rarely matter. NaNs matter more. The derivative of $\sqrt{x}$ is infinite at 0, so the norm of an all-zero vector produces NaN gradients. A `where(mask, a, b)` doesn't help on its own: the backward pass still computes the gradient of the unused branch and multiplies it by 0, and $0 \times \text{NaN}$ is NaN. Make the unused branch's *input* safe as well.

## Checking gradients

When you write a backward rule yourself, check it against finite differences. Central differences along a random direction $v$ compare one number from each side:

$$\frac{f(x + \varepsilon v) - f(x - \varepsilon v)}{2\varepsilon} \approx \nabla f(x)^\top v$$

The error of this approximation shrinks with $\varepsilon^2$, but if $\varepsilon$ is too small, rounding error in the subtraction takes over. In float64, $\varepsilon$ around $10^{-6}$ works well, so run the check in float64, not float32. Compare the two numbers by relative error, about $10^{-7}$ or smaller when the rule is right, and test a few random directions rather than every coordinate of a large tensor.

:::exercise
id: autodiff-rules
title: Dual numbers and tensor gradient rules
--- prompt
Implement forward mode and some reverse-mode rules, and a checker to test them.

- `Dual(val, tan)`: complete `__mul__`, and the functions `sin(x)` and `exp(x)`, which must accept a `Dual` or a plain number. Then `derivative(f, x)` evaluates `f` on a dual number with tangent 1 and returns the tangent of the result.
- `unbroadcast(grad, shape)`: sum `grad` down to `shape`, undoing NumPy broadcasting. Leading axes that broadcasting added are summed away; axes of size 1 in `shape` are summed with `keepdims=True`.
- `matmul_vjp(A, B, G)`: for `Y = A @ B` with adjoint `G`, return `(dA, dB)`.
- `softmax_vjp(y, g)`: `y` is softmax along the last axis and `g` is the adjoint of `y`; return the adjoint of the logits.
- `directional_check(f, grad, x, v, eps=1e-6)`: return the relative error `|a − n| / (|a| + |n|)` between `a = sum(grad * v)` and the central difference `n`.
--- starter
import math
import numpy as np


class Dual:
    def __init__(self, val, tan=0.0):
        self.val = val
        self.tan = tan

    def __add__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.val + other.val, self.tan + other.tan)

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.val * other.val, self.tan * other.tan)

    __rmul__ = __mul__


def sin(x):
    return Dual(math.sin(x.val), x.tan) if isinstance(x, Dual) else math.sin(x)


def exp(x):
    return Dual(math.exp(x.val), x.tan) if isinstance(x, Dual) else math.exp(x)


def derivative(f, x):
    return f(Dual(x, 1.0)).tan


def unbroadcast(grad, shape):
    return grad


def matmul_vjp(A, B, G):
    return G @ B, A @ G


def softmax_vjp(y, g):
    return y * g


def directional_check(f, grad, x, v, eps=1e-6):
    return 0.0
--- solution
import math
import numpy as np


class Dual:
    def __init__(self, val, tan=0.0):
        self.val = val
        self.tan = tan

    def __add__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.val + other.val, self.tan + other.tan)

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.val * other.val, self.val * other.tan + self.tan * other.val)

    __rmul__ = __mul__


def sin(x):
    return Dual(math.sin(x.val), math.cos(x.val) * x.tan) if isinstance(x, Dual) else math.sin(x)


def exp(x):
    if isinstance(x, Dual):
        e = math.exp(x.val)
        return Dual(e, e * x.tan)
    return math.exp(x)


def derivative(f, x):
    return f(Dual(x, 1.0)).tan


def unbroadcast(grad, shape):
    grad = np.asarray(grad)
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def matmul_vjp(A, B, G):
    return G @ B.T, A.T @ G


def softmax_vjp(y, g):
    return y * (g - (g * y).sum(axis=-1, keepdims=True))


def directional_check(f, grad, x, v, eps=1e-6):
    a = float(np.sum(grad * v))
    n = (f(x + eps * v) - f(x - eps * v)) / (2 * eps)
    return abs(a - n) / max(1e-12, abs(a) + abs(n))
--- tests
import math
import numpy as np

assert derivative(lambda x: x * x * x, 2.0) == 12.0, f"d/dx x³ at 2 is 12, got {derivative(lambda x: x * x * x, 2.0)}"
assert (3 + Dual(1.0, 1.0) * 2).tan == 2.0, "Plain numbers on either side should work"
d = derivative(lambda x: x * sin(x) + exp(2 * x), 0.7)
want = math.sin(0.7) + 0.7 * math.cos(0.7) + 2 * math.exp(1.4)
assert abs(d - want) < 1e-12, f"Expected {want}, got {d}"
d = derivative(lambda x: exp(sin(x * x)), 1.3)
want = math.cos(1.69) * 2.6 * math.exp(math.sin(1.69))
assert abs(d - want) < 1e-12, f"Chain rule through exp(sin(x²)): expected {want}, got {d}"

g = np.arange(24.0).reshape(2, 3, 4)
assert unbroadcast(g, (3, 4)).shape == (3, 4) and np.allclose(unbroadcast(g, (3, 4)), g.sum(axis=0)), "Sum away the leading axis that broadcasting added"
assert unbroadcast(g, (1, 4)).shape == (1, 4) and np.allclose(unbroadcast(g, (1, 4)), g.sum(axis=(0, 1)).reshape(1, 4)), "Sum axes of size 1 with keepdims"
assert unbroadcast(g, (3, 1)).shape == (3, 1), f"Expected shape (3, 1), got {np.shape(unbroadcast(g, (3, 1)))}"
assert np.shape(unbroadcast(g, ())) == () and float(unbroadcast(g, ())) == g.sum(), "A scalar's gradient is the sum of everything"

rng = np.random.default_rng(0)


def num_grad(f, x, eps=1e-6):
    out = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[i] = eps
        out[i] = (f(x + step) - f(x - step)) / (2 * eps)
    return out


X, W = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
b = rng.normal(size=(1, 4))
f_b = lambda b_: np.sum(W * np.tanh(X + b_))
assert np.allclose(unbroadcast(W * (1 - np.tanh(X + b) ** 2), b.shape), num_grad(f_b, b), atol=1e-6), "The bias gradient should sum over the broadcast rows"

A, B, C = rng.normal(size=(3, 5)), rng.normal(size=(5, 2)), rng.normal(size=(3, 2))
dA, dB = matmul_vjp(A, B, C)
assert dA.shape == A.shape and dB.shape == B.shape, "Each gradient has the shape of its variable"
assert np.allclose(dA, num_grad(lambda a: np.sum(C * (a @ B)), A), atol=1e-6), "dA is wrong"
assert np.allclose(dB, num_grad(lambda b_: np.sum(C * (A @ b_)), B), atol=1e-6), "dB is wrong"


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


Z, G = rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
assert np.allclose(softmax_vjp(softmax(Z), G), num_grad(lambda z: np.sum(G * softmax(z)), Z), atol=1e-6), "The softmax rule is wrong"
t = np.array([1, 0, 5, 2])
onehot = np.eye(6)[t]
assert np.allclose(softmax_vjp(softmax(Z), -onehot / softmax(Z)), softmax(Z) - onehot), "Softmax then cross-entropy should simplify to y − onehot"

x0, v = rng.normal(size=5), rng.normal(size=5)
sq = lambda x: float(np.sum(x ** 3))
assert directional_check(sq, 3 * x0 ** 2, x0, v) < 1e-8, "A correct gradient should pass the check"
assert directional_check(sq, 2 * x0 ** 2, x0, v) > 0.05, "A wrong gradient should fail the check"
assert abs(sin(0.5) - math.sin(0.5)) < 1e-12 and abs(exp(0.5) - math.exp(0.5)) < 1e-12, "sin and exp must accept a plain number as well as a Dual"
assert np.allclose(softmax_vjp(softmax(Z[0]), G[0]), softmax_vjp(softmax(Z), G)[0]), "A single vector of logits should work too: use the last axis"
assert abs(directional_check(sq, 6 * x0 ** 2, x0, v) - 1 / 3) < 1e-6 and abs(directional_check(sq, 6 * x0 ** 2, x0, -v) - 1 / 3) < 1e-6, "A gradient twice too large gives |2n - n| / (|2n| + |n|) = 1/3, whichever way v points"
--- hint
For `__mul__`, use the product rule on the tangents. `unbroadcast` first sums over axis 0 until the number of dimensions matches, then sums with `keepdims=True` over each axis where `shape` has a 1. For the matmul rule, check the shapes: `dA` must be `m × k`, so it is `G @ B.T`.
:::

:::quiz
Q: A loss depends on 1,000 parameters. How many forward-mode passes does the full gradient need?
= 1000 ~ 0
E: One per input direction. Reverse mode needs one backward pass, because the loss is a single output.

Q: What does one reverse-mode backward step compute?
+ A vector–Jacobian product, the output's adjoint times the step's Jacobian
- A Jacobian–vector product along one input direction
- The full Jacobian of the step
- A finite-difference estimate
E: $\bar{x} = J^\top \bar{y}$, computed directly by each primitive's rule without ever forming $J$.

Q: $Y = AB$, with $A$ of shape 32 × 64 and $B$ of shape 64 × 10. How is $\bar{A}$ computed?
+ $\bar{Y} B^\top$, a 32 × 64 matrix
- $A^\top \bar{Y}$, which is a 64 × 10 matrix
- $\bar{Y}^\top A$
- $B \bar{Y}$
E: $\bar{Y}$ is 32 × 10 and $B^\top$ is 10 × 64, the only product with $A$'s shape.

Q: A bias of shape $(n)$ is added to every row of a batch of shape $(b, n)$. What is the bias's gradient?
+ The output's adjoint summed over the batch axis
- The output's adjoint averaged over the batch axis
- The first row of the output's adjoint
- Zero, because addition has no parameters
E: Broadcasting copied the bias into every row, and the adjoints of the copies add up.

Q: Why does reverse mode use so much more memory than forward mode?
+ It must keep the forward pass's values until they're used
- It stores the full Jacobian of every one of the operations
- It runs the forward pass several times, and keeps each result
- Adjoints are stored in float64
E: Forward mode can discard each value and its tangent once they are used. Checkpointing trades recomputation for some of reverse mode's memory.

Q: Central differences have an error proportional to $\varepsilon^2$. If you halve $\varepsilon$, by what factor does that error shrink, before rounding error takes over?
= 4 ~ 0
E: $(1/2)^2 = 1/4$. Make $\varepsilon$ too small, though, and rounding error in $f(x + \varepsilon v) - f(x - \varepsilon v)$ dominates.

Q: What does the straight-through estimator do?
+ Treats the operation as the identity in the backward pass
- Removes the non-differentiable operations from the graph entirely
- Replaces the gradient with an estimate from finite differences
- Stops gradients from flowing through any non-differentiable operation
E: The forward pass still runs the non-differentiable operation as it is. It lets rounding in quantisation-aware training, or the codebook lookup in a VQ-VAE, pass gradients to the layers before it.
:::
