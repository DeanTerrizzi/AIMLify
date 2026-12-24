---
id: real-analysis
title: Real Analysis for Machine Learning
summary: The theory of limits behind every convergence proof. Sequences and rates, series and step-size schedules, continuity, Lipschitz constants and smoothness, when minimisers exist, Taylor's theorem and the descent lemma, contractions and fixed points, and what universal approximation does and doesn't promise.
minutes: 28
xp: 130
tags: real analysis, limits, lipschitz, taylor, fixed points, mathematical maturity
added: 0.5.0
---

Real analysis is the careful theory of limits. Machine learning uses it constantly, usually without saying so. "Training converges", "the network is robust to small perturbations", "a minimiser exists", "a wide enough network can approximate any function": each is a statement about limits, and each has a precise version with conditions attached. This lesson collects the parts research papers rely on.

## Sequences and rates of convergence

A sequence $a_t$ **converges** to $L$ if for every $\varepsilon > 0$ there is an $N$ with $|a_t - L| < \varepsilon$ for all $t \ge N$. Optimisation papers care about *how fast*. Write $e_t$ for the error at step $t$:
- **Sublinear**: $e_t = O(1/t)$ or $O(1/\sqrt t)$. Halving the error takes twice, or four times, as many steps. Gradient descent on smooth convex functions, and SGD, live here.
- **Linear** (geometric): $e_t \le C \rho^t$ with $\rho < 1$. Each step removes a fixed fraction of the error, so you gain one correct digit every $\log(10)/\log(1/\rho)$ steps. Gradient descent on strongly convex functions is linear.
- **Quadratic**: $e_{t+1} \le C e_t^2$. The number of correct digits roughly doubles each step. Newton's method near a solution does this.

Two facts recur. A **monotone bounded** sequence converges: if the training loss never increases and is bounded below by zero, it converges. But it may converge to something other than the minimum, so proofs then show that the gradient goes to zero. A **Cauchy** sequence, whose terms eventually stay arbitrarily close to *each other*, converges in $\mathbb{R}^n$ because $\mathbb{R}^n$ is **complete**. Completeness is also why the function spaces of the learning theory module are Hilbert spaces.

## Series and step-size schedules

A series $\sum_t a_t$ converges if its partial sums do. The geometric series $\sum_t \rho^t = 1/(1 - \rho)$ converges for $|\rho| < 1$. The harmonic series $\sum_t 1/t$ diverges, slowly, like $\ln T$, while $\sum_t 1/t^2 = \pi^2/6$ converges.

These facts govern learning-rate schedules. Robbins and Monro (1951) showed that stochastic approximation converges when the step sizes satisfy

$$\sum_t \eta_t = \infty \quad \text{and} \quad \sum_t \eta_t^2 < \infty$$

The first condition lets the iterates travel any distance; the second makes the accumulated noise finite. $\eta_t = 1/t$ satisfies both. A constant step fails the second, which is why constant-step SGD hovers around the optimum instead of reaching it. $\eta_t = 1/\sqrt t$ also fails the second, but it works when combined with averaging the iterates.

## Continuity, Lipschitz constants and smoothness

A function is **continuous** at $a$ if nearby inputs give nearby outputs: for every $\varepsilon$ there is a $\delta$. It is **uniformly continuous** if one $\delta$ works at every point. A function is **$L$-Lipschitz** if

$$|f(x) - f(y)| \le L\,\|x - y\| \text{ for all } x, y$$

which makes the $\delta$ explicit: $\delta = \varepsilon / L$.
- ReLU is 1-Lipschitz and the sigmoid is $\tfrac14$-Lipschitz, its largest slope. $x^2$ is continuous but not Lipschitz on all of $\mathbb{R}$, because its slope grows without bound.
- Lipschitz constants **multiply under composition**. For a network with 1-Lipschitz activations, $L \le \prod_\ell \|W_\ell\|_2$, the product of the layers' spectral norms. That product is usually a huge overestimate, but it's a certificate: no input change of size $r$ can move the output by more than $Lr$. Spectral normalisation in GANs (Miyato and others, 2018) divides each layer by its spectral norm to keep the critic 1-Lipschitz.

A differentiable function is **$L$-smooth** when its *gradient* is $L$-Lipschitz. For twice-differentiable functions that means every Hessian eigenvalue lies in $[-L, L]$. Smoothness is the assumption behind nearly every optimisation proof in the next module.

## When does a minimiser exist?

The **extreme value theorem**: a continuous function on a closed and bounded set attains its minimum. On all of $\mathbb{R}^n$ you need more. A continuous **coercive** function, one with $f(x) \to \infty$ as $\|x\| \to \infty$, attains its minimum, which is why adding $\lambda \|w\|^2$ guarantees a solution exists.

Without such a condition, a minimiser may not exist even when the infimum is finite. Logistic regression on linearly separable data is the standard example. The loss can be made as close to zero as you like by scaling up $w$, but no finite $w$ achieves zero. Gradient descent then sends $\|w\| \to \infty$ while the *direction* of $w$ converges to the maximum-margin separator (Soudry and others, 2018), the implicit bias from the Latent Space track.

## Taylor's theorem and the descent lemma

The **mean value theorem** says $f(y) - f(x) = f'(c)(y - x)$ for some $c$ between $x$ and $y$. Its higher-order version, **Taylor's theorem with remainder**, says that for some point $\xi$ on the segment between $x$ and $y$:

$$\begin{aligned} f(y) = f(x) &+ \nabla f(x)^\top (y - x) \\ &+ \tfrac12 (y - x)^\top \nabla^2 f(\xi)\, (y - x) \end{aligned}$$

If $f$ is $L$-smooth, the last term is at most $\tfrac{L}{2}\|y - x\|^2$, giving the **descent lemma**:

$$f(y) \le f(x) + \nabla f(x)^\top (y - x) + \tfrac{L}{2}\|y - x\|^2$$

Put in a gradient step, $y = x - \eta \nabla f(x)$, and the right-hand side becomes $f(x) - \eta(1 - \tfrac{L\eta}{2})\|\nabla f(x)\|^2$. With $\eta \le 1/L$, every step decreases the loss by at least $\tfrac{\eta}{2}\|\nabla f(x)\|^2$. That one inequality starts almost every convergence proof for gradient methods.

## Contractions and fixed points

A map $T$ is a **contraction** if $\|T(x) - T(y)\| \le q\|x - y\|$ for some $q < 1$. **Banach's fixed-point theorem**: on a complete space, a contraction has exactly one fixed point $x^\star = T(x^\star)$, and iterating $x_{t+1} = T(x_t)$ from anywhere converges to it geometrically. You can even bound the error before you start:

$$\|x_t - x^\star\| \le \frac{q^t}{1 - q}\,\|x_1 - x_0\|$$

Two places you've met this:
- **Value iteration.** The Bellman operator is a $\gamma$-contraction in the max norm, so value iteration converges to the unique optimal value function from any starting point.
- **Gradient descent.** On a $\mu$-strongly convex, $L$-smooth function, the map $x \mapsto x - \tfrac{1}{L}\nabla f(x)$ is a contraction with $q = 1 - \mu/L$. That gives the linear rate.

## What universal approximation promises

A sequence of functions $f_n$ converges **pointwise** to $f$ if $f_n(x) \to f(x)$ at each $x$. It converges **uniformly** if $\sup_x |f_n(x) - f(x)| \to 0$. Uniform convergence is the stronger notion, and it's the one approximation theorems use.

The **universal approximation theorem** (Cybenko, 1989; Hornik, 1991) says that one-hidden-layer networks can approximate any continuous function on a closed bounded set to any accuracy in the uniform sense, given enough hidden units. Weierstrass proved the same for polynomials in 1885. Read the quantifiers carefully. The theorem says such a network *exists*. It says nothing about how many units you need (possibly exponentially many in the dimension), whether gradient descent will find it, or how well it generalises from finite data. Those questions are what the rest of this track is about.

:::exercise
id: analysis-tools
title: Lipschitz constants, step sizes and fixed points
--- prompt
Implement the following:

- `lipschitz_estimate(f, xs)` sorts the points `xs` and returns the largest slope $|f(b) - f(a)| / (b - a)$ over *consecutive* pairs. This is a lower bound on the true Lipschitz constant on that interval.
- `network_lipschitz_bound(weights)` returns the product of the spectral norms (`np.linalg.norm(W, 2)`) of a list of weight matrices: an upper bound for a network with 1-Lipschitz activations.
- `step_sums(eta, T)` returns `(sum of eta(t), sum of eta(t)**2)` for `t = 1, ..., T`.
- `fixed_point(T, x0, tol=1e-10, max_iter=100000)` iterates `x = T(x)` until the largest absolute change in one step falls below `tol`, and returns `(x, steps)`. It must work for numbers and for NumPy arrays.
- `steps_needed(q, first_step, eps)` returns the smallest $t$ for which Banach's bound $q^t \cdot \text{first\_step} / (1 - q)$ is at most `eps`.
--- starter
import numpy as np

def lipschitz_estimate(f, xs):
    xs = np.sort(np.asarray(xs, dtype=float))
    return float(abs(f(xs[-1]) - f(xs[0])) / (xs[-1] - xs[0]))

def network_lipschitz_bound(weights):
    return float(sum(np.linalg.norm(W, 2) for W in weights))

def step_sums(eta, T):
    return 0.0, 0.0

def fixed_point(T, x0, tol=1e-10, max_iter=100000):
    return T(x0), 1

def steps_needed(q, first_step, eps):
    return 0
--- solution
import numpy as np

def lipschitz_estimate(f, xs):
    xs = np.sort(np.asarray(xs, dtype=float))
    ys = np.array([f(x) for x in xs], dtype=float)
    return float(np.max(np.abs(np.diff(ys)) / np.diff(xs)))

def network_lipschitz_bound(weights):
    return float(np.prod([np.linalg.norm(W, 2) for W in weights]))

def step_sums(eta, T):
    s1 = s2 = 0.0
    for t in range(1, T + 1):
        e = eta(t)
        s1 += e
        s2 += e * e
    return s1, s2

def fixed_point(T, x0, tol=1e-10, max_iter=100000):
    x = x0
    for step in range(1, max_iter + 1):
        new = T(x)
        if np.max(np.abs(np.asarray(new) - np.asarray(x))) < tol:
            return new, step
        x = new
    return x, max_iter

def steps_needed(q, first_step, eps):
    t = 0
    while q ** t * first_step / (1 - q) > eps:
        t += 1
    return t
--- tests
import math
import numpy as np
grid = np.linspace(0, 2 * np.pi, 2001)
assert abs(lipschitz_estimate(np.sin, grid) - 1) < 1e-3, "sin is 1-Lipschitz, with slope 1 at 0"
sig = lambda x: 1 / (1 + np.exp(-x))
assert abs(lipschitz_estimate(sig, np.linspace(-6, 6, 2401)) - 0.25) < 1e-3, "The sigmoid's steepest slope is 1/4, at 0"
small = lipschitz_estimate(lambda x: x * x, np.linspace(-1, 1, 201))
big = lipschitz_estimate(lambda x: x * x, np.linspace(-10, 10, 2001))
assert abs(small - 1.99) < 0.02 and abs(big - 19.99) < 0.02, "x² has slope 2|x|, so its constant grows with the interval: not Lipschitz on the whole line"
rng = np.random.default_rng(0)
W1, W2 = rng.normal(size=(20, 5)), rng.normal(size=(1, 20))
bound = network_lipschitz_bound([W1, W2])
assert abs(bound - np.linalg.norm(W1, 2) * np.linalg.norm(W2, 2)) < 1e-9, "Multiply the spectral norms"
net = lambda x: W2 @ np.maximum(W1 @ x, 0)
ratios = []
for _ in range(2000):
    a, b = rng.normal(size=5), rng.normal(size=5)
    ratios.append(abs((net(a) - net(b))[0]) / np.linalg.norm(a - b))
assert max(ratios) <= bound, "No pair of inputs beats the certified bound"
assert max(ratios) < 0.7 * bound, f"The bound is loose: the largest observed ratio is {max(ratios) / bound:.0%} of it"
s1, s2 = step_sums(lambda t: 1 / t, 100000)
assert abs(s1 - (math.log(100000) + 0.5772157)) < 1e-4 and abs(s2 - math.pi ** 2 / 6) < 2e-5, "For 1/t the first sum grows like ln T and the second converges to π²/6"
r1, r2 = step_sums(lambda t: 1 / math.sqrt(t), 10000)
assert abs(r2 - s1 + sum(1 / t for t in range(10001, 100001))) < 1e-6 and r1 > 190, "For 1/√t the squares sum to the harmonic series, which diverges"
x, steps = fixed_point(math.cos, 1.0)
assert abs(x - 0.7390851332) < 1e-9 and 40 < steps < 80, f"cos(x) = x at 0.739085..., reached in about 60 steps; got {x}, {steps}"
P = np.array([[0.9, 0.1, 0.0], [0.0, 0.5, 0.5], [0.2, 0.0, 0.8]])
R = np.array([1.0, 0.0, 2.0])
V, n = fixed_point(lambda v: R + 0.9 * P @ v, np.zeros(3))
assert np.allclose(V, np.linalg.solve(np.eye(3) - 0.9 * P, R), atol=1e-8), "Policy evaluation is a 0.9-contraction; its fixed point solves (I − γP)V = R"
assert steps_needed(0.5, 1.0, 1e-3) == 11, "0.5^11 / 0.5 ≈ 0.00098"
t = steps_needed(0.99, 1.0, 1e-6)
assert 0.99 ** t / 0.01 <= 1e-6 < 0.99 ** (t - 1) / 0.01 and t == 1833, f"With γ = 0.99 the guarantee needs 1,833 steps; got {t}"
assert abs(lipschitz_estimate(lambda x: -3 * x, grid) - 3) < 1e-9, "A falling line is as steep as a rising one"
assert fixed_point(lambda x: x / 2, 1.0, tol=0.1) == (0.0625, 4), "The changes are 0.5, 0.25, 0.125 and 0.0625: the fourth step is the first to move less than 0.1"
assert steps_needed(0.5, 2.0, 1e-3) == 12 and steps_needed(0.5, 1.0, 5.0) == 0, "A first step twice as large needs one more halving; a loose enough target needs none"
--- hint
`np.diff` gives consecutive differences of an array. In `fixed_point`, convert both the new and the old value with `np.asarray` before subtracting, so the same code handles numbers and vectors.
:::

:::quiz
Q: Which step-size schedule satisfies both Robbins–Monro conditions?
+ η_t = 1/t
- η_t = 0.01, a constant
- η_t = 1/√t
- η_t = 1/t²
E: Σ1/t diverges and Σ1/t² converges. A constant and 1/√t have divergent sums of squares; 1/t² has a convergent sum, so the iterates can't travel far enough.

Q: A network has 1-Lipschitz activations and layers with spectral norms 3, 2 and 0.5. What is the certified Lipschitz bound?
= 3
E: Lipschitz constants multiply under composition: 3 × 2 × 0.5 = 3.

Q: Why does unregularised logistic regression on linearly separable data have no minimiser?
+ The loss approaches zero as the weights grow, but never gets there
- The loss is not continuous, because the labels jump from 0 to 1 at the boundary
- The loss is not convex
E: The infimum is zero and is never attained, so gradient descent sends the weight norm to infinity. Adding λ‖w‖² makes the loss coercive and a minimiser exists.

Q: For an L-smooth function and step size η ≤ 1/L, what does the descent lemma guarantee for a gradient step?
+ The loss decreases by at least (η/2)‖∇f(x)‖²
- The loss reaches its minimum in one step
- The gradient's norm doubles
E: Substitute y = x − η∇f(x) into the descent lemma.

Q: What does the universal approximation theorem guarantee?
+ A wide enough network can come close to any continuous function
- Gradient descent will find a good approximation
- A network of modest size is always enough for any continuous function
- The approximating network will generalise from finite data
E: For any continuous function on a bounded region, and any accuracy, a network with one hidden layer that achieves it exists. It's an existence result. Size, trainability and generalisation are separate questions.
:::
