---
id: duality-kkt
title: Lagrangian Duality and the KKT Conditions
summary: Every constrained problem has a shadow problem that bounds it. The Lagrangian and the dual function, weak duality and certificates of optimality, strong duality and Slater's condition, the KKT conditions and multipliers as prices, and three classic derivations: the SVM dual and the kernel trick, maximum entropy, and water-filling.
minutes: 28
xp: 130
tags: duality, kkt, lagrangian, svm, maximum entropy, optimisation theory
added: 0.5.0
---

The Input Layer introduced Lagrange multipliers and the KKT conditions as a recipe for constrained problems. The full story is **duality**. Every constrained optimisation problem has a companion, the dual problem, whose value bounds the original. The dual is always concave, often easier to solve, and frequently reveals structure the original hides, such as support vectors and the kernel trick.

## The Lagrangian and the dual function

Take a problem in standard form: minimise $f_0(x)$ subject to $f_i(x) \le 0$ for $i = 1, \dots, m$. Its **Lagrangian** adds each constraint with a multiplier $\lambda_i \ge 0$:

$$L(x, \lambda) = f_0(x) + \sum_i \lambda_i f_i(x)$$

Equality constraints get multipliers of either sign in the same way. The **dual function** is the Lagrangian minimised over $x$ with the multipliers held fixed:

$$g(\lambda) = \inf_x L(x, \lambda)$$

For each $x$, $L$ is affine in $\lambda$, and an infimum of affine functions is concave. So the dual function is **always concave**, even when the original problem is wildly non-convex.

## Weak duality and certificates

For any feasible $x$ and any $\lambda \ge 0$, each term $\lambda_i f_i(x)$ is at most zero, so

$$g(\lambda) \le L(x, \lambda) \le f_0(x)$$

Every dual-feasible $\lambda$ gives a lower bound on the optimal value $p^\star$. This is **weak duality**: the best lower bound, the dual optimum $d^\star$, satisfies $d^\star \le p^\star$. It holds for every problem.

The practical payoff is a **certificate**. If you have a feasible $x$ and a $\lambda \ge 0$, the **duality gap** $f_0(x) - g(\lambda)$ bounds how far $x$ is from optimal, without knowing $p^\star$. Convex solvers stop when the gap falls below a tolerance.

A worked example: minimise $x^2$ subject to $x \ge 1$, that is $1 - x \le 0$. The Lagrangian is $x^2 + \lambda(1 - x)$, minimised at $x = \lambda/2$, so $g(\lambda) = \lambda - \lambda^2/4$. This is maximised at $\lambda = 2$, where $g = 1$, and indeed the primal optimum is $x = 1$ with value 1. The gap is zero.

## Strong duality and Slater's condition

When $d^\star = p^\star$, we have **strong duality**. For convex problems it holds under mild conditions. The usual one is **Slater's condition**: some point satisfies every inequality constraint strictly. Non-convex problems can have a positive duality gap, but their duals still give useful bounds. Many approximation algorithms are built on relaxations of this kind, such as the semidefinite relaxation of max-cut by Goemans and Williamson (1995).

## The KKT conditions and multipliers as prices

Under strong duality, an optimal $x^\star$ and optimal multipliers $\lambda^\star$ satisfy the **KKT conditions** together: stationarity ($\nabla_x L = 0$), primal feasibility, dual feasibility ($\lambda^\star \ge 0$) and **complementary slackness** ($\lambda_i^\star f_i(x^\star) = 0$). For convex problems the conditions are also sufficient: any point satisfying them is optimal.

The multipliers have a meaning. Relax constraint $i$ to $f_i(x) \le u$. Then the optimal value changes at rate $-\lambda_i^\star$ as $u$ grows: $\lambda_i^\star$ is the **shadow price** of the constraint. A constraint with a zero multiplier costs nothing. One with a large multiplier is where the problem is being squeezed.

## The SVM dual and the kernel trick

The soft-margin support vector machine minimises $\tfrac12\|w\|^2 + C\sum_i \xi_i$ subject to $y_i(w^\top x_i + b) \ge 1 - \xi_i$ and $\xi_i \ge 0$. Working through the Lagrangian gives the dual: maximise over $\alpha$

$$\sum_i \alpha_i - \tfrac12 \sum_{i,j} \alpha_i \alpha_j y_i y_j\, x_i^\top x_j$$

subject to $0 \le \alpha_i \le C$ and $\sum_i \alpha_i y_i = 0$. Stationarity gives $w = \sum_i \alpha_i y_i x_i$. Two insights fall out:
- **Support vectors.** Complementary slackness forces $\alpha_i = 0$ for every point strictly outside the margin. The solution depends only on the points on or inside it.
- **The kernel trick.** The data appear only through inner products $x_i^\top x_j$. Replace them with a kernel $k(x_i, x_j)$ and you have trained a linear classifier in a feature space you never construct. The learning theory module explains which kernels are allowed.

## Maximum entropy and exponential families

Which distribution over values $x_1, \dots, x_k$ has the largest entropy among those with a given mean $m$? The Lagrangian adds a multiplier $\theta$ for the mean constraint and $\nu$ for normalisation. Stationarity gives $-\log p_i - 1 + \theta x_i + \nu = 0$, so

$$p_i = \frac{e^{\theta x_i}}{\sum_j e^{\theta x_j}}$$

That's the softmax, or Gibbs, distribution, with $\theta$ chosen to hit the mean. The dual problem in $\theta$ is to minimise $\log\sum_j e^{\theta x_j} - \theta m$, and that is exactly maximum-likelihood fitting of the exponential family. Maximum entropy and maximum likelihood are dual to each other. Jaynes's dice problem is the classic instance: a die whose long-run average is 4.5 instead of 3.5 gets probabilities that rise geometrically with the face value.

## Water-filling

Split a total budget $P$ across channels with noise levels $n_i$ to maximise $\sum_i \log(1 + p_i/n_i)$, with $p_i \ge 0$. The KKT conditions give

$$p_i = \max(0,\ \nu - n_i)$$

with the level $\nu$ chosen so the $p_i$ sum to $P$. Picture pouring water over a floor whose height is the noise: it fills the low spots first, and very noisy channels get nothing. The same shape appears in rate–distortion theory, in optimal power allocation, and whenever a budget meets diminishing returns.

## Duality in ML practice

- **Dual solvers.** Coordinate ascent on the SVM dual, as in LIBLINEAR, was the workhorse of large-scale linear classification.
- **Constrained learning.** To impose a fairness constraint or a safety cost limit in RL, form the Lagrangian and update the multiplier by gradient ascent alongside the model: the multiplier rises while the constraint is violated and falls when it isn't.
- **Optimal transport.** The Wasserstein-1 distance has a dual form as a supremum over 1-Lipschitz functions. That's why the Wasserstein GAN's critic must be kept Lipschitz.
- **Splitting methods.** ADMM solves large problems by splitting them into pieces linked through dual variables, which makes it a natural fit for distributed optimisation.

:::exercise
id: duality
title: Dual functions, water-filling and support vectors
--- prompt
Implement the following:

- `halfspace_projection(c, a, b)` minimises $\tfrac12\|x - c\|^2$ subject to $a^\top x \le b$. It returns `(x, lam)`: the multiplier is $\lambda = \max(0, (a^\top c - b)/\|a\|^2)$ and $x = c - \lambda a$.
- `halfspace_dual(c, a, b, lam)` returns the dual function $g(\lambda) = -\tfrac{\lambda^2}{2}\|a\|^2 + \lambda(a^\top c - b)$.
- `water_filling(noise, total, iters=200)` finds the level $\nu$ by bisection on $[\min_i n_i,\ \min_i n_i + \text{total}]$ and returns the powers $\max(0, \nu - n_i)$.
- `max_entropy(values, mean, iters=200)` finds $\theta$ by bisection on $[-50, 50]$ so that the Gibbs distribution $p_i \propto e^{\theta x_i}$ has the given mean, and returns $p$. The mean increases with $\theta$. Subtract the largest exponent before exponentiating.
- `svm_dual(X, y, steps=20000)` solves the hard-margin SVM without a bias term, whose dual is to maximise $\sum_i \alpha_i - \tfrac12 \alpha^\top Q \alpha$ subject to $\alpha \ge 0$, where $Q_{ij} = y_i y_j x_i^\top x_j$. Use projected gradient ascent from zero with step size $1/\lambda_{\max}(Q)$: $\alpha \leftarrow \max(0, \alpha + \eta(1 - Q\alpha))$. Return $\alpha$.
--- starter
import numpy as np

def halfspace_projection(c, a, b):
    return np.asarray(c, float), 0.0

def halfspace_dual(c, a, b, lam):
    return 0.0

def water_filling(noise, total, iters=200):
    noise = np.asarray(noise, float)
    return np.full(len(noise), total / len(noise))

def max_entropy(values, mean, iters=200):
    return np.full(len(values), 1 / len(values))

def svm_dual(X, y, steps=20000):
    return np.zeros(len(y))
--- solution
import numpy as np

def halfspace_projection(c, a, b):
    c, a = np.asarray(c, float), np.asarray(a, float)
    lam = max(0.0, (a @ c - b) / (a @ a))
    return c - lam * a, lam

def halfspace_dual(c, a, b, lam):
    c, a = np.asarray(c, float), np.asarray(a, float)
    return -lam * lam / 2 * (a @ a) + lam * (a @ c - b)

def water_filling(noise, total, iters=200):
    noise = np.asarray(noise, float)
    lo, hi = noise.min(), noise.min() + total
    for _ in range(iters):
        nu = (lo + hi) / 2
        if np.maximum(0, nu - noise).sum() > total:
            hi = nu
        else:
            lo = nu
    return np.maximum(0, (lo + hi) / 2 - noise)

def max_entropy(values, mean, iters=200):
    x = np.asarray(values, float)
    def gibbs(theta):
        z = theta * x
        p = np.exp(z - z.max())
        return p / p.sum()
    lo, hi = -50.0, 50.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if gibbs(mid) @ x < mean:
            lo = mid
        else:
            hi = mid
    return gibbs((lo + hi) / 2)

def svm_dual(X, y, steps=20000):
    Z = np.asarray(X, float) * np.asarray(y, float)[:, None]
    Q = Z @ Z.T
    eta = 1 / np.linalg.eigvalsh(Q)[-1]
    alpha = np.zeros(len(y))
    for _ in range(steps):
        alpha = np.maximum(0, alpha + eta * (1 - Q @ alpha))
    return alpha
--- tests
import numpy as np
x, lam = halfspace_projection([2.0, 2.0], [1.0, 1.0], 2.0)
assert np.allclose(x, [1, 1]) and abs(lam - 1) < 1e-12, "Project (2, 2) onto x₁ + x₂ ≤ 2: the point (1, 1), with multiplier 1"
primal = 0.5 * np.sum((x - np.array([2.0, 2.0])) ** 2)
assert abs(halfspace_dual([2, 2], [1, 1], 2, lam) - primal) < 1e-12, "Strong duality: the dual value at λ* equals the primal optimum"
assert all(halfspace_dual([2, 2], [1, 1], 2, l) <= primal + 1e-12 for l in np.linspace(0, 5, 51)), "Weak duality: every λ ≥ 0 gives a lower bound"
x, lam = halfspace_projection([0.0, 0.0], [1.0, 1.0], 2.0)
assert lam == 0 and np.allclose(x, [0, 0]), "Complementary slackness: an inactive constraint has a zero multiplier"
p = water_filling([0.5, 1.0, 2.0, 4.0], 3.0)
assert np.allclose(p, [5 / 3, 7 / 6, 1 / 6, 0], atol=1e-9), f"Water level 13/6 fills the three quietest channels; got {np.round(p, 4)}"
active = p > 0
assert np.allclose((np.array([0.5, 1.0, 2.0, 4.0]) + p)[active], 13 / 6), "Every active channel ends at the same level"
assert np.allclose(water_filling([1.0, 1.0], 2.0), [1, 1]), "Equal channels split the budget equally"
die = max_entropy(range(1, 7), 4.5)
assert abs(die @ np.arange(1, 7) - 4.5) < 1e-9 and abs(die.sum() - 1) < 1e-12, "The constraints hold"
assert np.allclose(die, [0.0544, 0.0788, 0.1142, 0.1654, 0.2398, 0.3475], atol=2e-4), f"Jaynes's die: probabilities rise geometrically; got {np.round(die, 4)}"
ratios = die[1:] / die[:-1]
assert np.allclose(ratios, ratios[0]), "Each face is e^θ times as likely as the one below"
assert np.allclose(max_entropy(range(1, 7), 3.5), 1 / 6), "With the natural mean, maximum entropy is uniform"
X = np.array([[2, 1], [3, 0.5], [1.5, 2], [2.5, 2.5], [-1, -2], [-2, -0.5], [-1.5, -1.5], [-3, -1]], float)
y = np.array([1, 1, 1, 1, -1, -1, -1, -1], float)
alpha = svm_dual(X, y)
w = (alpha * y) @ X
margins = y * (X @ w)
assert margins.min() > 1 - 1e-4, f"Every point is on the correct side with margin at least 1; smallest {margins.min():.5f}"
support = alpha > 1e-6
assert 1 <= support.sum() < len(y) and np.allclose(margins[support], 1, atol=1e-4), "Only points exactly on the margin have positive α"
assert abs(alpha.sum() - w @ w) < 1e-4, "At the optimum the duality gap closes: Σα = ‖w‖², so the primal ½‖w‖² equals the dual Σα − ½‖w‖²"
x, lam = halfspace_projection([6.0, 8.0], [3.0, 4.0], 37.5)
assert abs(lam - 0.5) < 1e-12 and np.allclose(x, [4.5, 6.0]), "λ = (50 - 37.5) / 25 = 0.5, and x moves back by λ times a"
--- hint
In `water_filling`, if the powers at the current level add up to more than the budget, the level is too high. For `svm_dual`, multiply each row of X by its label first; then Q is that matrix times its transpose.
:::

:::quiz
Q: For the problem "minimise x² subject to x ≥ 1", the dual function is g(λ) = λ − λ²/4. What is the dual optimum d*?
= 1
E: g is maximised at λ = 2, giving 1, equal to the primal optimum at x = 1. Strong duality holds.

Q: Why is the dual function always concave, even for a non-convex problem?
+ It is a pointwise infimum of functions that are affine in the multipliers
- Because the primal objective is always convex
- Because the multipliers are non-negative
E: For each fixed x the Lagrangian is affine in λ, and an infimum of affine functions is concave.

Q: In the SVM dual, a training point lies strictly outside the margin. What is its α?
+ Zero
- C
- Exactly 1
E: Complementary slackness: its margin constraint is inactive, so its multiplier vanishes and it isn't a support vector.

Q: In water-filling with noise levels 0.5, 1, 2 and 4 and a budget of 3, what is the water level ν?
= 2.1667 ~ 0.001
E: Try the three quietest channels: ν = (3 + 0.5 + 1 + 2)/3 = 13/6, which is below 4, so the noisiest channel gets nothing.

Q: A solver reports a feasible point with objective 10.3 and a dual-feasible point with dual value 10.1. What can you conclude?
+ The feasible point is within 0.2 of optimal
- The problem has no solution
- The optimum is exactly 10.2
E: By weak duality, 10.1 ≤ p* ≤ 10.3. The duality gap certifies the accuracy.
:::
