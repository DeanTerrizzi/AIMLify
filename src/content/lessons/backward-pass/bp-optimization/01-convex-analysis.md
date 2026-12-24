---
id: convex-analysis
title: Convex Sets and Functions
summary: The dividing line between problems with guarantees and problems without. Convex sets and projections, three ways to recognise a convex function, the rules for building them, strong convexity and smoothness, subgradients and the optimality conditions they give, proximal operators and soft thresholding, and Fenchel conjugates.
minutes: 28
xp: 130
tags: convex optimisation, subgradients, proximal methods, lasso, conjugates, optimisation theory
added: 0.5.0
---

Convexity is the dividing line in optimisation. For convex problems, every local minimum is global, efficient algorithms come with guarantees, and you can certify that an answer is optimal. Deep learning is not convex. Even so, convex analysis supplies its vocabulary, its local picture near a minimum, and the building blocks of most of its proofs. The Input Layer introduced convexity informally; this lesson makes it precise.

## Convex sets and projections

A set $C$ is **convex** if the segment between any two of its points stays inside: for $x, y \in C$ and $\theta \in [0, 1]$, $\theta x + (1 - \theta) y \in C$. Examples include half-spaces $\{x : a^\top x \le b\}$, balls in any norm, the probability simplex, and the cone of positive semidefinite matrices. Intersections of convex sets are convex, so polytopes, which are intersections of half-spaces, are convex too.

Every closed convex set has a unique nearest point to any $x$, its **projection** $P_C(x)$. Projections are **non-expansive**: $\|P_C(x) - P_C(y)\| \le \|x - y\|$. That's why projected gradient descent inherits the convergence guarantees of plain gradient descent.

## Recognising a convex function

A function is **convex** if its graph lies below every chord:

$$f(\theta x + (1 - \theta)y) \le \theta f(x) + (1 - \theta) f(y)$$

There are two more tests for differentiable functions, and they are usually easier to check:
- **First order**: the tangent lies below the graph everywhere, $f(y) \ge f(x) + \nabla f(x)^\top (y - x)$. So a point with zero gradient is a global minimum.
- **Second order**: the Hessian is positive semidefinite everywhere.

**Jensen's inequality**, $f(\mathbb{E}X) \le \mathbb{E}f(X)$ for convex $f$, follows from the definition. It's behind the non-negativity of KL divergence and the evidence lower bound in variational inference.

The fundamental consequence: for a convex function, every local minimum is global, and the set of minimisers is convex. There are no bad valleys to get stuck in.

## Building convex functions

You rarely check convexity from the definition. Instead you build functions from pieces that preserve it:
- Non-negative weighted sums of convex functions.
- Composition with an affine map: if $f$ is convex, so is $f(Ax + b)$.
- Pointwise maximum or supremum of convex functions.
- $h(g(x))$ when $g$ is convex and $h$ is convex and non-decreasing.

With these rules, most classical losses are convex in the parameters: squared error, the logistic loss $\log(1 + e^{-y w^\top x})$, the hinge loss $\max(0, 1 - y w^\top x)$, softmax cross-entropy as a function of the logits (log-sum-exp is convex), every norm, negative entropy $\sum_i p_i \log p_i$, and $-\log\det X$ on positive definite matrices.

Neural network losses are not convex in the weights. Permute the hidden units of a trained network and you get a different weight vector with exactly the same loss. Average the two, and the resulting network is usually much worse. A convex function couldn't do that.

## Strong convexity, smoothness and the condition number

Two quantitative refinements drive the convergence rates in the next lessons:
- $f$ is **$\mu$-strongly convex** if it curves up at least as fast as a quadratic: $f(y) \ge f(x) + \nabla f(x)^\top (y - x) + \tfrac{\mu}{2}\|y - x\|^2$.
- $f$ is **$L$-smooth** if it curves up at most that fast, with $\tfrac{L}{2}$ in place of $\tfrac{\mu}{2}$ and the inequality reversed.

A function with both properties is sandwiched between two quadratics, and the ratio $\kappa = L/\mu$ is its **condition number**. For $f(x) = \tfrac12 x^\top A x$, $\mu$ and $L$ are the smallest and largest eigenvalues of $A$. Adding $\tfrac{\lambda}{2}\|w\|^2$ to any convex loss makes it $\lambda$-strongly convex, one more reason ridge penalties help optimisation. The logistic loss is smooth but not strongly convex: it flattens out as the margins grow.

Strong convexity gives a unique minimiser and the **Polyak–Łojasiewicz inequality**, $\|\nabla f(x)\|^2 \ge 2\mu\,(f(x) - f^\star)$: a small gradient certifies a small suboptimality.

## Subgradients

Many useful convex functions have kinks: $|x|$, the hinge loss, ReLU, the $\ell_1$ norm. At a kink, use a **subgradient**: any $g$ with $f(y) \ge f(x) + g^\top (y - x)$ for all $y$. The set of them, the **subdifferential** $\partial f(x)$, replaces the gradient. For $|x|$ at zero it's the interval $[-1, 1]$.

The optimality condition becomes $0 \in \partial f(x^\star)$. For the **lasso**, minimising $\tfrac{1}{2n}\|y - Xw\|^2 + \lambda\|w\|_1$, it says:
- for every coordinate with $w_j \ne 0$, the correlation of feature $j$ with the residual, $g_j = \tfrac1n X_j^\top (y - Xw)$, equals exactly $\lambda\,\mathrm{sign}(w_j)$;
- for every coordinate with $w_j = 0$, $|g_j| \le \lambda$.

That second condition is where sparsity comes from. Any feature whose correlation with the residual stays below $\lambda$ gets a weight of *exactly* zero.

## Proximal operators

The **proximal operator** of a function $g$ finds a point that balances a small value of $g$ against staying close to $v$:

$$\mathrm{prox}_{\eta g}(v) = \arg\min_x \Big( g(x) + \tfrac{1}{2\eta}\|x - v\|^2 \Big)$$

Two special cases matter most:
- For $g = \lambda\|x\|_1$, the prox is **soft thresholding**: $\mathrm{sign}(v_i)\max(|v_i| - \eta\lambda, 0)$ in each coordinate.
- For the indicator of a convex set (0 inside, $\infty$ outside), the prox is the projection onto that set.

**Proximal gradient descent** minimises a smooth $f$ plus a simple non-smooth $g$ by alternating a gradient step on $f$ with a prox step on $g$. For the lasso this is ISTA, and its accelerated version, FISTA, uses the momentum from lesson 4. Projection onto the probability simplex is another useful prox. Applied to logits, it gives *sparsemax* (Martins and Astudillo, 2016), a softmax alternative that can output exact zeros.

## Conjugates

The **Fenchel conjugate** of $f$ is $f^*(y) = \sup_x \big(y^\top x - f(x)\big)$. It's always convex, being a supremum of affine functions. For closed convex $f$, conjugating twice gives back $f$. Some pairs to know:
- $\tfrac12\|x\|^2$ is its own conjugate.
- The conjugate of log-sum-exp is negative entropy, restricted to the probability simplex. That's the deep reason softmax and entropy appear together.
- The **Fenchel–Young inequality** $f(x) + f^*(y) \ge x^\top y$ defines a family of losses that includes cross-entropy (Blondel and others, 2020).

Conjugates are the bridge to duality, the subject of the next lesson.

:::exercise
id: convexity-tools
title: Convexity checks, projections and the lasso
--- prompt
Implement the following:

- `midpoint_convex(f, xs)` returns whether $f\big(\tfrac{a+b}{2}\big) \le \tfrac{f(a) + f(b)}{2} + 10^{-12}$ for every pair of points $a, b$ in `xs`.
- `quadratic_constants(A)` returns `(mu, L, kappa)` for $f(x) = \tfrac12 x^\top A x$ with symmetric positive definite $A$.
- `soft_threshold(v, t)` applies $\mathrm{sign}(v_i)\max(|v_i| - t, 0)$ to every entry of a NumPy array.
- `project_simplex(v)` returns the Euclidean projection of `v` onto $\{x : x_i \ge 0, \sum_i x_i = 1\}$. Sort `v` in decreasing order as `u`. Find the largest $j$ (counting from 1) with $u_j - (\sum_{i \le j} u_i - 1)/j > 0$. Set $\theta = (\sum_{i \le j} u_i - 1)/j$ and return $\max(v - \theta, 0)$.
- `ista(X, y, lam, steps=3000)` minimises $\tfrac{1}{2n}\|y - Xw\|^2 + \lambda\|w\|_1$ from $w = 0$. It uses step size $1/L$ with $L$ the largest eigenvalue of $X^\top X / n$, taking a gradient step and then soft thresholding with threshold $\lambda / L$.
- `lasso_violation(X, y, w, lam)` returns the largest violation of the lasso optimality conditions, with $g = X^\top (y - Xw)/n$. For coordinates with $w_j \ne 0$ the violation is $|g_j - \lambda\,\mathrm{sign}(w_j)|$; for $w_j = 0$ it is $\max(0, |g_j| - \lambda)$.
--- starter
import numpy as np

def midpoint_convex(f, xs):
    return True

def quadratic_constants(A):
    return 1.0, 1.0, 1.0

def soft_threshold(v, t):
    return np.asarray(v, float) - t

def project_simplex(v):
    v = np.maximum(np.asarray(v, float), 0)
    return v / v.sum()

def ista(X, y, lam, steps=3000):
    return np.zeros(X.shape[1])

def lasso_violation(X, y, w, lam):
    return 0.0
--- solution
import numpy as np

def midpoint_convex(f, xs):
    for a in xs:
        for b in xs:
            if f((a + b) / 2) > (f(a) + f(b)) / 2 + 1e-12:
                return False
    return True

def quadratic_constants(A):
    w = np.linalg.eigvalsh(A)
    return float(w[0]), float(w[-1]), float(w[-1] / w[0])

def soft_threshold(v, t):
    v = np.asarray(v, float)
    return np.sign(v) * np.maximum(np.abs(v) - t, 0)

def project_simplex(v):
    v = np.asarray(v, float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    j = np.arange(1, len(v) + 1)
    rho = j[u - (css - 1) / j > 0][-1]
    theta = (css[rho - 1] - 1) / rho
    return np.maximum(v - theta, 0)

def ista(X, y, lam, steps=3000):
    n = len(y)
    L = np.linalg.eigvalsh(X.T @ X / n)[-1]
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        grad = -X.T @ (y - X @ w) / n
        w = soft_threshold(w - grad / L, lam / L)
    return w

def lasso_violation(X, y, w, lam):
    g = X.T @ (y - X @ w) / len(y)
    worst = 0.0
    for gj, wj in zip(g, w):
        v = abs(gj - lam * np.sign(wj)) if wj != 0 else max(0.0, abs(gj) - lam)
        worst = max(worst, v)
    return float(worst)
--- tests
import math
import numpy as np
grid = np.linspace(-3, 3, 121)
assert midpoint_convex(lambda x: x * x, grid) and midpoint_convex(abs, grid), "x² and |x| are convex"
assert midpoint_convex(lambda x: math.log1p(math.exp(x)), grid), "softplus, log(1 + eˣ), is convex"
assert not midpoint_convex(math.sin, grid) and not midpoint_convex(lambda x: x ** 3, grid), "sin and x³ are not convex on [−3, 3]"
assert midpoint_convex(lambda x: x ** 3, np.linspace(0, 3, 61)), "x³ is convex on [0, ∞)"
mu, L, kappa = quadratic_constants(np.array([[10.0, 0.0], [0.0, 1.0]]))
assert (mu, L, kappa) == (1.0, 10.0, 10.0), "μ and L are the extreme eigenvalues"
assert np.allclose(soft_threshold(np.array([3.0, -0.5, 0.2, -2.0]), 1.0), [2.0, 0.0, 0.0, -1.0]), "Shrink towards zero by t, and stop at zero"
assert np.allclose(project_simplex([0.5, 0.5, 0.5]), [1 / 3] * 3) and np.allclose(project_simplex([2.0, 0.0, 0.0]), [1, 0, 0]), "Simple cases"
assert np.allclose(project_simplex([0.6, 0.3, -0.2]), [0.65, 0.35, 0.0]), "θ = −0.05: shift up and clip"
rng = np.random.default_rng(0)
for _ in range(50):
    v = rng.normal(size=6) * 2
    x = project_simplex(v)
    assert abs(x.sum() - 1) < 1e-12 and x.min() >= 0, "The projection lies in the simplex"
    for _ in range(20):
        z = rng.dirichlet(np.ones(6))
        assert (v - x) @ (z - x) <= 1e-10, "Optimality: v − x makes an obtuse angle with every direction into the simplex"
n, d = 200, 30
X = rng.normal(size=(n, d))
w_true = np.zeros(d)
w_true[[2, 7, 19]] = [1.5, -2.0, 1.0]
y = X @ w_true + 0.3 * rng.normal(size=n)
w = ista(X, y, 0.1)
assert lasso_violation(X, y, w, 0.1) < 1e-8, f"After 3,000 ISTA steps the optimality conditions hold; violation {lasso_violation(X, y, w, 0.1):.1e}"
assert set(np.flatnonzero(w)) == {2, 7, 19}, f"The lasso keeps exactly the three true features; got {sorted(np.flatnonzero(w))}"
assert np.all(np.abs(w[[2, 7, 19]]) < np.abs(w_true[[2, 7, 19]])), "Survivors are shrunk towards zero"
assert lasso_violation(X, y, np.zeros(d), 0.1) > 0.5, "w = 0 is far from optimal here"
assert quadratic_constants(np.diag([8.0, 2.0])) == (2.0, 8.0, 4.0), "κ = L / μ = 8 / 2"
assert abs(lasso_violation(np.array([[1.0]]), np.array([1.0]), np.array([1.0]), 0.5) - 0.5) < 1e-12, "The gradient term is 0 where it should be λ = 0.5: take the absolute difference"
--- hint
In `project_simplex`, `np.cumsum` of the sorted values gives every partial sum at once, and a boolean mask over `j = 1..n` finds the largest index that passes the test. In `ista`, the gradient of the smooth part is −Xᵀ(y − Xw)/n.
:::

:::quiz
Q: Which of these functions of w is convex?
+ log(1 + exp(−y·wᵀx)), the logistic loss
- The loss of a two-layer neural network as a function of all its weights
- sin(wᵀx)
E: The logistic loss is a convex function (softplus) of an affine function of w. Network losses have permutation symmetries that rule out convexity.

Q: For f(x) = ½xᵀAx with eigenvalues of A ranging from 0.1 to 50, what is the condition number κ?
= 500
E: κ = L/μ = 50 / 0.1.

Q: In the lasso solution, coordinate j has weight exactly zero. What do the optimality conditions say about feature j?
+ Its correlation with the residual, in absolute value, is at most λ
- It is uncorrelated with the target
- Its correlation with the residual equals λ exactly
E: The subdifferential of |w_j| at zero is [−1, 1], so zero is optimal whenever |g_j| ≤ λ. That's how the ℓ1 penalty produces exact zeros.

Q: What is the soft-thresholding of v = 0.3 with threshold 0.5?
= 0
E: |0.3| < 0.5, so the value is set exactly to zero.

Q: Why is the projection onto a closed convex set useful in optimisation proofs?
+ It never increases the distance between two points
- It always moves points to the origin, where the gradient is known to be zero
- It makes the objective convex
E: The projection is non-expansive: ‖P(x) − P(y)‖ ≤ ‖x − y‖. So projecting never increases distances to the optimum, which lies in the set, and projected gradient steps keep the convergence guarantees of ordinary ones.
:::
