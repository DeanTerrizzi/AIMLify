---
id: constrained-optimization
title: Constrained Optimisation and Lagrange Multipliers
summary: Optimise when the answer must obey rules, such as probabilities summing to one or budgets. Lagrange multipliers, the KKT conditions, and the practical tricks (projection and reparametrisation) used in ML code.
minutes: 22
xp: 85
tags: calculus, optimisation, lagrange multipliers, kkt
added: 0.5.0
---

Plain gradient descent assumes any parameter value is allowed. Often it isn't: probabilities must be non-negative and sum to 1, a variance must be positive, a fairness gap must stay under a limit, a robot arm can't pass through the floor. This lesson shows how to find optima under **constraints**, the theory behind support vector machines and maximum-entropy models, and the simple tricks ML code uses in practice.

## A first example

Maximise $f(x, y) = xy$ subject to $x + y = 10$. Without the constraint there's no maximum at all. With it, you could substitute $y = 10 - x$ and maximise $x(10 - x)$, giving $x = y = 5$ and $f = 25$. Substitution works here, but not when constraints are complicated. We need a general method.

## The geometry: gradients line up

Picture the contour lines of $f$ and the constraint curve $g(x, y) = 0$ (here $g = x + y - 10$). Walk along the constraint. While you cross contour lines, $f$ is still changing, so you're not at the best point yet. At the optimum, the constraint curve just *touches* a contour line without crossing it. Touching curves share a tangent, so their gradients are parallel:

$$\nabla f = \lambda\, \nabla g.$$

The number $\lambda$ is the **Lagrange multiplier**. For our example, $\nabla f = (y, x)$ and $\nabla g = (1, 1)$, so $y = \lambda$ and $x = \lambda$: hence $x = y$, and the constraint gives 5 each.

## The Lagrangian

Package this into one function, the **Lagrangian**:

$$\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) - \lambda\, g(\mathbf{x}).$$

Setting all its partial derivatives to zero gives back both $\nabla f = \lambda \nabla g$ *and* the constraint $g(\mathbf{x}) = 0$. A constrained problem in $n$ variables becomes an unconstrained one in $n + 1$.

The multiplier has a meaning too: $\lambda$ is roughly how much the optimal value would improve if the constraint were loosened by one unit. Economists call it a **shadow price**.

:::callout example Maximum entropy gives the uniform distribution
Which distribution $p_1, \dots, p_k$ over $k$ outcomes has the most entropy $H = -\sum_i p_i \log p_i$, subject to $\sum_i p_i = 1$? The Lagrangian condition is $-\log p_i - 1 = \lambda$ for every $i$. The right-hand side is the same for all $i$, so all the $p_i$ are equal: $p_i = 1/k$. With no other information, the most uncertain distribution is the uniform one. Add more constraints (say, a known mean) and the same method produces the exponential family of distributions behind logistic regression and softmax.
:::

## Inequality constraints: the KKT conditions

Many constraints are inequalities, $h(\mathbf{x}) \le 0$. At the optimum, each one is either:

- **inactive**: the optimum sits comfortably inside the allowed region, so the constraint might as well not exist; or
- **active**: the optimum is pressed against the boundary, and it behaves like an equality.

The **Karush–Kuhn–Tucker (KKT) conditions** capture both cases with multipliers $\mu_j \ge 0$. For minimising $f$ subject to $h_j(\mathbf{x}) \le 0$:

1. **Stationarity:** $\nabla f(\mathbf{x}) + \sum_j \mu_j \nabla h_j(\mathbf{x}) = \mathbf{0}$.
2. **Primal feasibility:** $h_j(\mathbf{x}) \le 0$.
3. **Dual feasibility:** $\mu_j \ge 0$.
4. **Complementary slackness:** $\mu_j\, h_j(\mathbf{x}) = 0$. Either the constraint is active ($h_j = 0$) or its multiplier is zero.

For convex problems these conditions are not just necessary but sufficient. Complementary slackness is exactly why **support vector machines** are called that: only the training points whose margin constraints are active (the ones on the margin) get non-zero multipliers, and the solution depends on them alone. The full theory, including duality, comes in the Backward Pass track.

## How ML code actually handles constraints

You rarely solve KKT systems by hand. Three practical tricks cover most cases:

- **Reparametrise** so the constraint holds automatically. Learn any real numbers $z_i$ and use $\operatorname{softmax}(\mathbf{z})$ to get valid probabilities; learn $\log\sigma$ instead of $\sigma$ to keep a scale positive.
- **Project** after each step. **Projected gradient descent** takes an ordinary gradient step, then moves to the nearest allowed point: clip to a box, rescale to a ball, or project onto the probability simplex.
- **Penalise** violations, adding a term like $\rho \cdot \max(0, h(\mathbf{x}))^2$ to the loss. It's simple, but only approximately satisfies the constraint.

:::exercise
id: calc-simplex-projection
title: Projecting onto the probability simplex
--- prompt
The **probability simplex** is the set of vectors with non-negative entries that sum to 1. Write `project_simplex(v)`, which returns the closest point (in Euclidean distance) on the simplex to the vector `v`.

The solution has the form $\max(v_i - \theta, 0)$ for a single threshold $\theta$. One way to find it:

1. Sort `v` in decreasing order to get `u`, and take cumulative sums `css = np.cumsum(u)`.
2. Find the largest index $j$ (counting from 1) with $u_j - (\text{css}_j - 1)/j > 0$; call it $\rho$.
3. Set $\theta = (\text{css}_\rho - 1)/\rho$ and return `np.maximum(v - theta, 0)`.

Then `projected_gd(grad, x0, lr, steps)` should run projected gradient descent: take a gradient step, then project, `steps` times.
--- starter
import numpy as np

def project_simplex(v):
    v = np.asarray(v, dtype=float)
    return v / v.sum()


def projected_gd(grad, x0, lr=0.1, steps=200):
    return np.asarray(x0, dtype=float)
--- solution
import numpy as np

def project_simplex(v):
    v = np.asarray(v, dtype=float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    j = np.arange(1, len(v) + 1)
    rho = j[u - (css - 1) / j > 0][-1]
    theta = (css[rho - 1] - 1) / rho
    return np.maximum(v - theta, 0)


def projected_gd(grad, x0, lr=0.1, steps=200):
    x = project_simplex(x0)
    for _ in range(steps):
        x = project_simplex(x - lr * grad(x))
    return x
--- tests
import numpy as np
p = project_simplex([0.5, 0.5])
assert np.allclose(p, [0.5, 0.5]), "A point already on the simplex stays put"
p = project_simplex([2.0, 0.0, -1.0])
assert np.allclose(p, [1.0, 0.0, 0.0]), "Far outside, the projection can land on a corner"
p = project_simplex([0.4, 0.3, 0.6])
assert np.allclose(p, [0.3, 0.2, 0.5]) and abs(p.sum() - 1) < 1e-12, "Subtract the same threshold (0.1 here) from every entry"
rng = np.random.default_rng(0)
for _ in range(20):
    q = project_simplex(rng.normal(size=5) * 3)
    assert q.min() >= 0 and abs(q.sum() - 1) < 1e-9, "Results must be non-negative and sum to 1"
    assert np.allclose(project_simplex(q), q), "Projecting twice changes nothing"
c = np.array([0.9, 0.6, -0.2])
x = projected_gd(lambda x: 2 * (x - c), np.ones(3) / 3, lr=0.1, steps=300)
assert np.allclose(x, project_simplex(c), atol=1e-6), "Minimising the distance to c over the simplex gives the projection of c"
--- hint
`rho = j[u - (css - 1) / j > 0][-1]` picks the largest qualifying index (with `j = np.arange(1, n + 1)`). Remember Python indexes from 0, so the cumulative sum at position $\rho$ is `css[rho - 1]`.
:::

:::quiz
Q: Maximise xy subject to x + y = 10. What is the maximum value of xy?
= 25
E: Both gradients line up when x = y, so x = y = 5 and xy = 25.

Q: At the optimum of f subject to an equality constraint g = 0, how are ∇f and ∇g related?
+ They are parallel: ∇f = λ∇g
- They are perpendicular
- ∇f is zero
- ∇g is zero
E: The constraint curve touches a contour of f, so the two gradients point along the same line.

Q: What does complementary slackness (μ h(x) = 0) say?
+ A constraint is active, or its multiplier is zero
- All multipliers are zero at the optimum, so constraints never matter
- All constraints are active at the optimum, so each one matters
- The multipliers must be negative
E: Inactive constraints don't affect the solution, so their multipliers vanish.

Q: A model must output a probability distribution over classes. What is the usual way to enforce that during training?
+ Learn unconstrained scores and pass them through a softmax
- Clip negative outputs to zero after training
- Add the KKT conditions to the loss
- Use a smaller learning rate
E: Reparametrising with softmax makes every output a valid distribution automatically.
:::
