---
id: nonconvex-second-order
title: Non-Convex Landscapes and Second-Order Methods
summary: What can be proved when the loss isn't convex, and what curvature buys you. Classifying critical points, why saddles dominate in high dimensions and how gradient methods escape them, landscapes with no bad local minima, Newton's method and its safer cousins, and Hessian-vector products, natural gradient and K-FAC at scale.
minutes: 28
xp: 130
tags: non-convex optimisation, saddle points, newton's method, natural gradient, hessian, optimisation theory
added: 0.5.0
---

Neural network losses are non-convex, yet gradient descent trains them reliably. Theory can't yet explain all of that, but it explains a good deal: how gradient methods deal with saddle points, why some non-convex problems have no bad local minima at all, and when information about curvature is worth its cost.

## Classifying critical points

At a **critical point** the gradient is zero, and the Hessian's eigenvalues say what kind of point it is:
- all positive: a strict **local minimum**;
- all negative: a local **maximum**;
- some positive and some negative: a **saddle point**;
- some zero and none of the opposite sign: **degenerate**, and the second-order test is inconclusive.

A saddle with at least one strictly negative eigenvalue is a **strict saddle**. In high dimensions, saddles vastly outnumber minima. Heuristically, if each Hessian eigenvalue at a random critical point were equally likely to have either sign, all $d$ of them would be positive with probability $2^{-d}$. Dauphin and others (2014) argued from random-matrix theory and experiments that critical points at high loss are almost all saddles, while minima concentrate at low loss. Slow progress in training is more often a saddle or plateau than a bad minimum.

## How gradient methods handle saddles

Near a strict saddle, the negative-curvature direction is unstable for gradient descent: a displacement $\delta$ along it grows by a factor of about $1 + \eta|\lambda_{\min}|$ per step. Two results make this precise:
- **Escaping almost surely.** From a random initialisation, gradient descent converges to a strict saddle with probability zero (Lee and others, 2016). The starting points that lead to a saddle form a lower-dimensional set.
- **Escaping quickly.** "Almost surely" doesn't mean "fast". Gradient descent can take exponentially long passing near a chain of saddles (Du and others, 2017). Adding small random perturbations when the gradient is small fixes this. Perturbed gradient descent (Jin and others, 2017) reaches an approximate *second-order* stationary point, with a small gradient and no strongly negative curvature, in a number of steps only polylogarithmically worse than finding a first-order one. SGD's own noise plays the same role in practice.

The escape time from a saddle is roughly $\ln(r/\delta)\,/\,\ln(1 + \eta|\lambda_{\min}|)$ steps to grow from displacement $\delta$ to distance $r$. It depends on the starting displacement only logarithmically, which is why a tiny amount of noise is enough.

## Landscapes with no bad minima

Some non-convex problems are **benign**: every local minimum is global and every other critical point is a strict saddle. Then perturbed gradient descent provably finds a global minimum. Examples include:
- finding the top eigenvector, by maximising $x^\top A x$ on the unit sphere;
- low-rank matrix factorisation and sensing, and matrix completion under standard conditions (Ge and others, 2016);
- deep *linear* networks, whose every local minimum is global (Kawaguchi, 2016).

For real networks, the evidence points to a different kind of benign structure. Independently trained solutions can be joined by paths along which the loss stays low (Garipov and others, 2018; Draxler and others, 2018). After permuting one network's hidden units to line up with the other's, the straight line between them is often low-loss too (Ainsworth and others, 2023). The low-loss region seems to be one large connected set, not a scatter of isolated valleys.

## Newton's method

Newton's method jumps to the minimum of the local quadratic model:

$$x_{t+1} = x_t - \big[\nabla^2 f(x_t)\big]^{-1}\nabla f(x_t)$$

Near a non-degenerate minimum it converges **quadratically**: the error is squared each step, so the number of correct digits roughly doubles. It's also **affine invariant**. Rescaling or rotating the variables doesn't change its path, so the condition number that cripples gradient descent doesn't affect it at all.

Its weaknesses are serious for deep learning:
- **Cost.** Forming and solving with a $d \times d$ Hessian costs $O(d^2)$ memory and $O(d^3)$ time.
- **Saddles attract it.** Newton's method solves $\nabla f = 0$, and it's just as happy to converge to a saddle or a maximum as to a minimum. Along a negative-curvature direction, the Newton step points the wrong way.
- **Instability far away.** Far from the optimum, the quadratic model can be poor, and full steps can overshoot.

Safer variants fix the last two. **Damped Newton** uses a line search. **Trust-region** methods minimise the quadratic model only within a ball where it's trusted. **Cubic regularisation** (Nesterov and Polyak, 2006) adds $\tfrac{M}{6}\|s\|^3$ to the model, which makes the step use negative curvature to escape saddles. It finds approximate second-order stationary points in $O(\varepsilon^{-3/2})$ steps, against $O(\varepsilon^{-2})$ for gradient methods.

## Curvature at scale

You never form a large network's Hessian. Instead:
- **Hessian-vector products.** Differentiating the gradient along a direction $v$, forward-over-reverse in autodiff (Pearlmutter, 1994), gives $\nabla^2 f(x)\,v$ for about the cost of two gradients. Pair it with conjugate gradient to approximate Newton steps (Hessian-free optimisation), with power iteration to measure the sharpness $\lambda_{\max}$, or with Lanczos to estimate the whole eigenvalue spectrum (Ghorbani and others, 2019).
- **Natural gradient.** For probabilistic models, the **Fisher information** matrix measures how the output distribution changes with the parameters. Preconditioning by its inverse gives steepest descent in KL divergence rather than in Euclidean distance, which doesn't depend on how the model is parameterised (Amari, 1998). For cross-entropy losses, the Fisher equals the **generalised Gauss–Newton** matrix, which is always positive semidefinite, unlike the Hessian.
- **K-FAC.** Martens and Grosse (2015) approximate each layer's Fisher block as a Kronecker product of the input covariance and the output-gradient covariance. Inverting two small matrices then replaces inverting one huge one. Shampoo, from the previous lesson, is a close relative.
- **Quasi-Newton.** BFGS and its limited-memory form L-BFGS build a curvature estimate from successive gradient differences. They're the default for full-batch problems of moderate size, such as logistic regression or fitting a physics model. With noisy minibatch gradients they tend to break down.

:::exercise
id: second-order
title: Saddles, escapes and Newton's method
--- prompt
Implement the following:

- `classify(H, tol=1e-9)` returns `'minimum'`, `'maximum'`, `'saddle'` or `'degenerate'` for a symmetric Hessian at a critical point. Treat eigenvalues within `tol` of zero as zero. A saddle has strictly positive and strictly negative eigenvalues; degenerate means at least one zero and no opposite signs.
- `hvp(grad, x, v, eps=1e-5)` approximates the Hessian-vector product $\nabla^2 f(x)\,v$ by the central difference $\big(\nabla f(x + \varepsilon v) - \nabla f(x - \varepsilon v)\big) / (2\varepsilon)$.
- `newton(grad, hess, x0, steps)` takes `steps` full Newton steps (use `np.linalg.solve`) and returns the list of iterates, starting with `x0`. It must also work in one dimension, where `grad` and `hess` return numbers.
- `escape_steps(lam, eta, delta, radius)` returns the smallest whole $t$ with $\delta(1 + \eta|\lambda|)^t \ge r$.
--- starter
import math
import numpy as np

def classify(H, tol=1e-9):
    return 'minimum'

def hvp(grad, x, v, eps=1e-5):
    return np.asarray(grad(x)) * 0

def newton(grad, hess, x0, steps):
    return [x0] * (steps + 1)

def escape_steps(lam, eta, delta, radius):
    return 0
--- solution
import math
import numpy as np

def classify(H, tol=1e-9):
    w = np.linalg.eigvalsh(np.asarray(H, float))
    pos, neg = np.any(w > tol), np.any(w < -tol)
    if pos and neg:
        return 'saddle'
    if np.any(np.abs(w) <= tol):
        return 'degenerate'
    return 'minimum' if pos else 'maximum'

def hvp(grad, x, v, eps=1e-5):
    x, v = np.asarray(x, float), np.asarray(v, float)
    return (np.asarray(grad(x + eps * v)) - np.asarray(grad(x - eps * v))) / (2 * eps)

def newton(grad, hess, x0, steps):
    xs = [x0]
    x = x0
    for _ in range(steps):
        H, g = hess(x), grad(x)
        if np.ndim(H) == 0:
            x = x - g / H
        else:
            x = x - np.linalg.solve(H, g)
        xs.append(x)
    return xs

def escape_steps(lam, eta, delta, radius):
    return math.ceil(math.log(radius / delta) / math.log(1 + eta * abs(lam)))
--- tests
import math
import numpy as np
assert classify(np.diag([1.0, 2.0])) == 'minimum' and classify(np.diag([-1.0, -3.0])) == 'maximum', "All positive, all negative"
assert classify(np.diag([1.0, -1.0])) == 'saddle' and classify(np.diag([2.0, 0.0])) == 'degenerate', "Mixed signs; a zero eigenvalue"
R, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
assert classify(R @ np.diag([3.0, 1.0, -0.5]) @ R.T) == 'saddle', "Rotating doesn't change the type"
grad4 = lambda x: x ** 3 + np.array([x[1], x[0], 0.0])
x, v = np.array([0.5, -1.0, 2.0]), np.array([1.0, 2.0, -1.0])
H = np.diag(3 * x ** 2) + np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
assert np.allclose(hvp(grad4, x, v), H @ v, atol=1e-6), "Two gradient calls give the Hessian times v, without forming the Hessian"
xs = newton(lambda x: math.exp(x) - 2, lambda x: math.exp(x), 1.0, 4)
errs = [abs(z - math.log(2)) for z in xs]
assert all(errs[k + 1] < errs[k] ** 2 for k in range(3)) and errs[4] < 1e-12, f"Quadratic convergence: each error is below the square of the last; got {['%.1e' % e for e in errs]}"
fgrad = lambda p: np.array([p[0], p[1] ** 3 - p[1]])
fhess = lambda p: np.array([[1.0, 0.0], [0.0, 3 * p[1] ** 2 - 1]])
def gd(p, steps=600, eta=0.1):
    p = np.array(p, float)
    path = [p]
    for _ in range(steps):
        p = p - eta * fgrad(p)
        path.append(p)
    return path
stuck = gd([1.0, 0.0])[-1]
assert np.allclose(stuck, [0, 0], atol=1e-9) and classify(fhess(stuck)) == 'saddle', "Started exactly on the saddle's stable line, gradient descent converges to the saddle"
path = gd([1.0, 1e-8])
assert np.allclose(path[-1], [0, 1], atol=1e-6) and classify(fhess(path[-1])) == 'minimum', "A displacement of 10⁻⁸ is enough to escape to a minimum"
first = next(t for t, p in enumerate(path) if abs(p[1]) >= 0.5)
predicted = escape_steps(-1.0, 0.1, 1e-8, 0.5)
assert predicted == 186 and abs(first - predicted) <= 10, f"The escape takes about ln(r/δ)/ln(1 + η|λ|) = {predicted} steps; observed {first}"
ns = newton(fgrad, fhess, np.array([0.1, 0.1]), 8)
assert np.allclose(ns[-1], [0, 0], atol=1e-12) and classify(fhess(ns[-1])) == 'saddle', "Newton's method happily converges to the saddle"
assert escape_steps(-2.0, 0.1, 1e-8, 0.5) == 98, "Growing by 20% a step, 10⁻⁸ reaches 0.5 after 98 steps"
--- hint
In `classify`, compute the eigenvalues with `np.linalg.eigvalsh`, then use boolean tests such as `np.any(w > tol)`. In `newton`, `np.ndim(H) == 0` tells you whether you're in one dimension.
:::

:::quiz
Q: A critical point's Hessian has eigenvalues 4, 0.5 and −0.01. What kind of point is it?
+ A strict saddle
- A local minimum, since most eigenvalues are positive
- A degenerate point
E: One strictly negative eigenvalue makes it a saddle, and gradient descent with noise will eventually escape along that direction, slowly.

Q: Why is Newton's method attracted to saddle points?
+ It seeks any point where the gradient is zero
- It uses a step size that is too small to get away from them
- It ignores the gradient, and follows only the curvature
E: It uses the curvature without regard to its sign. Along a negative-curvature direction, the Newton step points uphill towards the saddle. Trust-region and cubic-regularised methods fix this.

Q: Gradient descent with η = 0.1 starts 10⁻⁶ away from a saddle along a direction with eigenvalue −2. Roughly how many steps until the displacement reaches 1?
= 76 ~ 2
E: ln(10⁶)/ln(1.2) ≈ 13.8/0.182 ≈ 75.8, so 76 steps. The dependence on the starting displacement is only logarithmic.

Q: What property makes Newton's method immune to bad conditioning?
+ Linear changes of variables don't change its iterates
- It uses a fixed step size of 1/L, which suits the steepest direction
- It only works on quadratics
E: This is called affine invariance. Multiplying by the inverse Hessian undoes any linear rescaling, so κ doesn't enter its local rate.

Q: How can you compute a Hessian-vector product for a network with a billion parameters?
+ Differentiate the gradient along the vector, which costs about two gradient evaluations
- Form the Hessian and multiply
- It's impossible without second derivatives of every layer
E: Pearlmutter's trick: forward-mode differentiation of the reverse-mode gradient. No d × d matrix is ever built.
:::
