---
id: gd-sgd-convergence
title: Convergence of Gradient Descent and SGD
summary: The handful of short proofs behind every optimisation guarantee. Stationary points for non-convex functions, the 1/T rate for convex ones, the linear rate under strong convexity or the Polyak–Łojasiewicz condition, what quadratics reveal about step sizes, SGD's noise floor and decaying steps, and what the theory says about batch sizes, schedules and interpolation.
minutes: 30
xp: 140
tags: gradient descent, sgd, convergence rates, polyak-lojasiewicz, learning rate schedules, optimisation theory
added: 0.5.0
---

Convergence proofs for gradient methods are short. Most are a few lines long, built from the descent lemma and one assumption about the function. Knowing the four or five core arguments lets you read most optimisation papers, judge which assumptions a result really needs, and predict how changing the step size, the batch size or the schedule will behave.

Throughout, $f$ is $L$-smooth, $x^\star$ is a minimiser, $f^\star = f(x^\star)$, and gradient descent takes steps $x_{t+1} = x_t - \eta\nabla f(x_t)$.

## The engine: the descent lemma

From the real analysis lesson, smoothness gives $f(y) \le f(x) + \nabla f(x)^\top(y - x) + \tfrac{L}{2}\|y - x\|^2$. Substitute a gradient step with $\eta = 1/L$:

$$f(x_{t+1}) \le f(x_t) - \frac{1}{2L}\|\nabla f(x_t)\|^2$$

Every step decreases the loss by an amount proportional to the squared gradient. Each result below combines this inequality with a different assumption.

## Non-convex functions: stationary points

Add the inequality up over $T$ steps. The losses telescope, and since $f$ can't go below $f^\star$:

$$\min_{t < T} \|\nabla f(x_t)\|^2 \le \frac{2L\,(f(x_0) - f^\star)}{T}$$

Some iterate has a squared gradient norm of order $1/T$. That's all you can say without more structure: the point could be a minimum, a saddle or a plateau. This is the standard guarantee in non-convex optimisation papers, and it's why they report "an $\varepsilon$-stationary point in $O(1/\varepsilon^2)$ steps".

## Convex functions: the 1/T rate

With convexity, the gradient points usefully towards the minimiser, and a slightly longer telescoping argument on $\|x_t - x^\star\|^2$ gives

$$f(x_T) - f^\star \le \frac{L\,\|x_0 - x^\star\|^2}{2T}$$

The loss gap now shrinks like $1/T$ for the last iterate itself. To get within $\varepsilon$ takes $O(1/\varepsilon)$ steps.

## Strong convexity and PL: linear convergence

If $f$ is $\mu$-strongly convex, the **Polyak–Łojasiewicz (PL) inequality** holds: $\|\nabla f(x)\|^2 \ge 2\mu\,(f(x) - f^\star)$. Plug it into the descent lemma:

$$f(x_{t+1}) - f^\star \le \Big(1 - \frac{\mu}{L}\Big)\big(f(x_t) - f^\star\big)$$

Two lines, and the error shrinks by a constant factor every step: **linear convergence**. Reaching accuracy $\varepsilon$ takes about $\kappa\ln(1/\varepsilon)$ steps, where $\kappa = L/\mu$. Notice that the proof used only the PL inequality, not convexity. Karimi and others (2016) showed that PL alone gives linear rates, and Liu and others (2022) showed that wide neural networks satisfy a PL-type condition near their initialisation. That's one explanation for why overparameterised networks train to zero loss so reliably.

## Quadratics show everything

For $f(x) = \tfrac12 x^\top A x$, gradient descent is $x_{t+1} = (I - \eta A)x_t$. Along the eigenvector with eigenvalue $\lambda_i$, each step multiplies the error by $1 - \eta\lambda_i$. Consequences:
- **Stability.** Every factor must be below 1 in size, so you need $\eta < 2/L$. One step size too large in the steepest direction makes the whole run diverge.
- **The best fixed step.** $\eta = 2/(L + \mu)$ balances the steepest and flattest directions, with a rate of $(\kappa - 1)/(\kappa + 1)$ per step.
- **Zigzag and crawl.** A step size that suits the steep directions barely moves the flat ones, and the iterates bounce across the steep walls of a narrow valley.

The lab runs gradient descent and its accelerated relatives on a two-dimensional quadratic. Change the condition number and the step size to see each of these effects.

:::widget convergence
:::

## Stochastic gradient descent

SGD replaces the gradient with an unbiased estimate $g_t$, a minibatch gradient, with variance at most $\sigma^2$. Running the strongly convex argument in expectation gives

$$\mathbb{E}f(x_{t+1}) - f^\star \le (1 - \eta\mu)\big(\mathbb{E}f(x_t) - f^\star\big) + \frac{L\eta^2\sigma^2}{2}$$

The first term contracts as before; the second injects noise every step. With a **constant step**, the error converges linearly but only down to a **noise floor** proportional to $\eta\sigma^2/\mu$. Halve the step and you halve the floor, but approach it half as fast.

With **decaying steps** $\eta_t \propto 1/(\mu t)$, the error goes to zero like $\sigma^2/(\mu t)$. No stochastic first-order method can do better in general, because even estimating the mean of a distribution from $t$ samples has error of order $1/t$. For convex functions that aren't smooth, averaging the iterates with steps $\propto 1/\sqrt T$ gives error $O(1/\sqrt T)$.

## What the theory says about practice

- **Batch size.** A batch of $B$ examples divides the gradient variance by $B$. Up to a point, a $B$-times-larger batch with a $B$-times-larger step reaches the same noise floor in $B$ times fewer steps: the **linear scaling rule** (Goyal and others, 2017). Past the **critical batch size**, the step size is limited by curvature ($\eta < 2/L$) instead of noise, and larger batches stop helping (McCandlish and others, 2018).
- **Schedules.** The noise floor explains why the loss drops sharply when the learning rate is decayed. A high constant rate makes fast progress to a noisy plateau, and decaying it removes the noise. Warmup-stable-decay schedules for LLMs follow this pattern.
- **Interpolation.** When a model can fit every training example exactly, every example's gradient vanishes at the optimum, so the noise disappears there. SGD with a *constant* step then converges linearly (Ma and others, 2018), one reason heavily overparameterised models train so smoothly.
- **The limits.** Deep-learning losses are neither convex nor globally smooth. Full-batch gradient descent on networks typically runs at the **edge of stability** (Cohen and others, 2021): the sharpness rises until it hovers around $2/\eta$, and the loss keeps falling, though not monotonically, which the classical theory forbids. Theory gives the vocabulary and the right questions; experiments still decide.

:::exercise
id: convergence-rates
title: Rates you can predict
--- prompt
Implement the following:

- `gd_quadratic(A, x0, eta, steps)` runs gradient descent on $f(x) = \tfrac12 x^\top A x$ and returns a NumPy array of the `steps + 1` losses $f(x_0), \dots, f(x_{\text{steps}})$.
- `contraction(A, eta)` returns $\max_i |1 - \eta\lambda_i|$, the factor by which the worst direction's error shrinks each step.
- `best_step(A)` returns `(eta, rate)` with $\eta = 2/(L + \mu)$ and rate $(\kappa - 1)/(\kappa + 1)$.
- `steps_for(kappa, eps)` returns the smallest whole $t$ with $t \ge \kappa \ln(1/\varepsilon)$: enough steps for the strongly convex rate to reach accuracy $\varepsilon$.
- `noise_floor(eta, mu, sigma)` returns the long-run average of $f(x) = \tfrac{\mu}{2}x^2$ under SGD with gradient noise of standard deviation $\sigma$: $\eta\sigma^2 / (2(2 - \eta\mu))$.
- `simulate_sgd(mu, sigma, eta, steps, chains=20000, seed=0)` runs `chains` independent copies of $x_{t+1} = x_t - \eta(\mu x_t + \sigma\xi_t)$ from $x_0 = 1$, with standard normal $\xi_t$ from `np.random.default_rng(seed)`, and returns the mean of $\tfrac{\mu}{2}x^2$ over the chains after the last step.
- `stationarity_bound(L, gap, T)` returns $2L \cdot \text{gap} / T$.
--- starter
import math
import numpy as np

def gd_quadratic(A, x0, eta, steps):
    x = np.asarray(x0, float)
    return np.array([0.5 * x @ A @ x] * (steps + 1))

def contraction(A, eta):
    return 1 - eta * np.linalg.eigvalsh(A)[-1]

def best_step(A):
    w = np.linalg.eigvalsh(A)
    return 1 / w[-1], 1 - w[0] / w[-1]

def steps_for(kappa, eps):
    return 0

def noise_floor(eta, mu, sigma):
    return 0.0

def simulate_sgd(mu, sigma, eta, steps, chains=20000, seed=0):
    return 0.0

def stationarity_bound(L, gap, T):
    return gap / T
--- solution
import math
import numpy as np

def gd_quadratic(A, x0, eta, steps):
    x = np.asarray(x0, float)
    out = [0.5 * x @ A @ x]
    for _ in range(steps):
        x = x - eta * (A @ x)
        out.append(0.5 * x @ A @ x)
    return np.array(out)

def contraction(A, eta):
    return float(np.max(np.abs(1 - eta * np.linalg.eigvalsh(A))))

def best_step(A):
    w = np.linalg.eigvalsh(A)
    mu, L = w[0], w[-1]
    kappa = L / mu
    return 2 / (L + mu), (kappa - 1) / (kappa + 1)

def steps_for(kappa, eps):
    return math.ceil(kappa * math.log(1 / eps))

def noise_floor(eta, mu, sigma):
    return eta * sigma ** 2 / (2 * (2 - eta * mu))

def simulate_sgd(mu, sigma, eta, steps, chains=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.ones(chains)
    for _ in range(steps):
        x = x - eta * (mu * x + sigma * rng.standard_normal(chains))
    return float(np.mean(mu * x ** 2 / 2))

def stationarity_bound(L, gap, T):
    return 2 * L * gap / T
--- tests
import math
import numpy as np
A = np.diag([1.0, 10.0])
f = gd_quadratic(A, [1.0, 1.0], 0.1, 10)
assert len(f) == 11 and abs(f[0] - 5.5) < 1e-12, "Start at f(x₀) = (1 + 10)/2"
assert abs(f[10] - 0.5 * 0.81 ** 10) < 1e-12, "η = 1/L kills the steep direction in one step; the flat one shrinks by 0.9 per step, so f by 0.81"
assert abs(contraction(A, 0.1) - 0.9) < 1e-12 and abs(contraction(A, 0.21) - 1.1) < 1e-12, "At η = 0.21 > 2/L the steep direction grows by 1.1 each step"
assert gd_quadratic(A, [1.0, 1.0], 0.21, 60)[-1] > 1e3, "So the run diverges"
eta, rate = best_step(A)
assert abs(eta - 2 / 11) < 1e-12 and abs(rate - 9 / 11) < 1e-12, "η = 2/(L + μ) gives (κ − 1)/(κ + 1)"
assert abs(contraction(A, eta) - rate) < 1e-12, "and the two extreme directions contract equally"
assert steps_for(100, 1e-6) == 1382 and steps_for(1000, 1e-6) == 13816, "κ ln(1/ε): ten times the condition number, ten times the steps"
assert abs(noise_floor(0.1, 1.0, 1.0) - 0.1 / 3.8) < 1e-12, "η σ² / (2(2 − ημ))"
sim = simulate_sgd(1.0, 1.0, 0.1, 300)
assert abs(sim - noise_floor(0.1, 1.0, 1.0)) < 0.0015, f"The simulated plateau ({sim:.4f}) matches the formula ({noise_floor(0.1, 1.0, 1.0):.4f})"
small = simulate_sgd(1.0, 1.0, 0.01, 3000)
assert abs(small - noise_floor(0.01, 1.0, 1.0)) < 2e-4 and small < 0.15 * sim, "A ten-times-smaller step gives a roughly ten-times-lower floor, after ten times as many steps"
early = simulate_sgd(1.0, 1.0, 0.01, 30)
assert early > 0.25, f"With the small step, the loss is still about 0.27 after 30 steps, a hundred times the floor; got {early:.3f}"
g = lambda x: x + 2 * math.cos(x)
fun = lambda x: x * x / 2 + 2 * math.sin(x)
Lc, x, grads = 3.0, 3.0, []
for _ in range(50):
    grads.append(g(x) ** 2)
    x -= g(x) / Lc
fmin = min(fun(z) for z in np.linspace(-5, 5, 100001))
assert min(grads) <= stationarity_bound(Lc, fun(3.0) - fmin, 50), "On a non-convex function, some iterate has a small gradient, as the bound promises"
--- hint
For the noise floor, the stationary variance of x solves v = (1 − ημ)²v + η²σ², and f's average is μv/2. In `simulate_sgd`, update the whole vector of chains at once with `rng.standard_normal(chains)`.
:::

:::quiz
Q: Gradient descent with η = 1/L on a μ-strongly convex function has κ = 50. Roughly how many steps does it need to reduce the error by a factor of a million?
= 691 ~ 5
E: κ ln(10⁶) = 50 × 13.8 ≈ 691.

Q: On f(x) = ½xᵀAx with eigenvalues 1 and 100, which step size makes gradient descent diverge?
+ 0.025
- 0.019
- 0.01
E: Stability needs η < 2/L = 0.02. At 0.025 the steep direction is multiplied by |1 − 2.5| = 1.5 each step.

Q: SGD with a constant step size on a strongly convex problem levels off at a loss above the optimum. What lowers that floor?
+ A smaller step size or a larger batch
- More steps at the same step size
- A larger step size
E: The floor scales like ησ²/μ, and a batch of B divides σ² by B. More steps at the same step only bring you to the same floor.

Q: Which assumption is enough for gradient descent to converge linearly, even without convexity?
+ The Polyak–Łojasiewicz inequality, ‖∇f‖² ≥ 2μ(f − f*)
- The function has a unique stationary point
- The function is Lipschitz continuous
E: The linear-rate proof combines the descent lemma with PL and never uses convexity.

Q: What does the non-convex guarantee min ‖∇f(x_t)‖² ≤ 2L(f(x₀) − f*)/T tell you?
+ Some iterate is nearly stationary
- The last iterate is a global minimum
- The loss decreases like 1/T to the global optimum
E: It could still be close to a saddle point or a poor local minimum. Stationarity is all smoothness alone can promise. The next-but-one lesson covers saddles.
:::
