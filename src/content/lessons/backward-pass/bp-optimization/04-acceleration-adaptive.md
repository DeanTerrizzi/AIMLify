---
id: acceleration-adaptive
title: Momentum, Acceleration and Adaptive Methods
summary: How to beat gradient descent with gradients alone, and why you can't beat it by more. Heavy-ball momentum and its failure mode, Nesterov acceleration, lower bounds and the ODE view, conjugate gradient, what momentum does under noise, and the adaptive and matrix methods used to train large models: AdaGrad, Adam, Shampoo and Muon.
minutes: 30
xp: 140
tags: momentum, nesterov, acceleration, adam, shampoo, muon, optimisation theory
added: 0.5.0
---

Gradient descent needs about $\kappa\ln(1/\varepsilon)$ steps on a strongly convex problem with condition number $\kappa$. With $\kappa = 10^4$, that's tens of thousands of steps per few digits of accuracy. Using only gradients, can you do better? Yes: about $\sqrt\kappa\ln(1/\varepsilon)$, a hundredfold saving at that $\kappa$. And provably no better. This lesson covers how acceleration works, why it's optimal, and the adaptive methods that actually train today's large models.

## Heavy-ball momentum

Polyak's **heavy-ball method** (1964) adds a fraction of the previous step to each update:

$$x_{t+1} = x_t - \eta\nabla f(x_t) + \beta(x_t - x_{t-1})$$

Think of a ball rolling with friction: momentum carries it along a gentle valley floor, while oscillations across a steep valley partly cancel. On a quadratic with eigenvalues between $\mu$ and $L$, the tuned choices $\eta = 4/(\sqrt L + \sqrt\mu)^2$ and $\beta = \big((\sqrt\kappa - 1)/(\sqrt\kappa + 1)\big)^2$ give an error rate of $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ per step, roughly $1 - 2/\sqrt\kappa$.

There's a catch. Lessard and others (2016) found a strongly convex, smooth function, not a quadratic, on which heavy ball with these parameters cycles forever instead of converging. Its guarantee is a fact about quadratics.

## Nesterov's accelerated gradient

Nesterov's method (1983) evaluates the gradient at a look-ahead point:

$$y_t = x_t + \beta(x_t - x_{t-1}), \qquad x_{t+1} = y_t - \tfrac{1}{L}\nabla f(y_t)$$

Its guarantees hold for *every* smooth convex function. With a momentum schedule that increases towards 1, the error falls like $2L\|x_0 - x^\star\|^2/T^2$, against gradient descent's $1/T$. For strongly convex functions, with $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$, it falls like $(1 - 1/\sqrt\kappa)^t$.

**These rates are optimal.** Nesterov also constructed a worst-case quadratic in which each gradient step reveals one more coordinate of the solution. On it, any method whose iterates lie in the span of past gradients needs on the order of $\sqrt\kappa\ln(1/\varepsilon)$ steps, or $1/\sqrt\varepsilon$ in the merely convex case, as long as the dimension is large. Acceleration closes the gap between gradient descent and what is possible.

Why does it work? Su and others (2014) showed that as the step size shrinks, Nesterov's method traces the differential equation $\ddot x + \tfrac{3}{t}\dot x + \nabla f(x) = 0$: a heavy ball whose friction fades over time. Restarting the momentum whenever the loss goes up (O'Donoghue and Candès, 2015) recovers fast linear convergence without knowing $\mu$.

## Conjugate gradient

For quadratics, which means solving $Ax = b$ with $A$ positive definite, the **conjugate gradient** method gets the accelerated $\sqrt\kappa$ rate with no parameters at all. Each step chooses the best point in a growing subspace spanned by $b, Ab, A^2b, \dots$, called a Krylov subspace. In exact arithmetic it finishes in at most $n$ steps. In floating point, rounding gradually spoils this, so on badly conditioned problems it can take a few times $n$ steps, still far fewer than gradient descent. Hessian-free optimisation (Martens, 2010), TRPO's natural-gradient step and large Gaussian-process solvers all use it, because it needs only matrix–vector products.

## Momentum under noise

In deep learning, SGD with momentum $\beta = 0.9$ is the standard optimiser for many vision models. The acceleration theory doesn't carry over directly, though. When gradient noise dominates, momentum behaves much like plain SGD with a larger effective step of $\eta/(1 - \beta)$. The acceleration benefit appears mainly when curvature, not noise, limits the step, as in large-batch training (Kidambi and others, 2018; Zhang and others, 2019). Momentum still smooths the noisy gradients and lets larger steps stay stable, which is much of its practical value.

## Adaptive methods

Adaptive methods give every coordinate its own step size based on the gradients it has seen:
- **AdaGrad** (Duchi and others, 2011) divides each coordinate's step by the square root of the sum of its past squared gradients. Rare features, such as infrequent words, keep large steps, and it has strong guarantees for online convex optimisation. But the sum only grows, so the steps shrink too fast for deep networks.
- **RMSProp** replaces the sum with an exponential moving average.

**Adam** (Kingma and Ba, 2015) combines momentum on the gradient with RMSProp on its square. With $\beta_1 = 0.9$, $\beta_2 = 0.999$ and a small $\epsilon$, the update is

$$x \leftarrow x - \eta\,\frac{\hat m}{\sqrt{\hat v} + \epsilon}$$

where $\hat m$ and $\hat v$ are the moving averages of $g$ and $g^2$ divided by $1 - \beta^t$ to correct their bias towards zero early on. Rescale the gradient and the update is unchanged, so Adam is insensitive to how each parameter is scaled. On its very first step, every coordinate moves by about $\eta$ against the sign of its gradient, whatever the gradient's size.

Adam isn't flawless. Reddi and others (2018) built a simple convex problem on which it fails to converge, because its effective step size can grow, and proposed AMSGrad as a fix. AdamW (Loshchilov and Hutter, 2019) decouples weight decay from the adaptive step, and it's the default for transformers. Why do transformers need Adam when SGD trains convolutional networks well? Two explanations have evidence behind them: transformer gradient noise is heavy-tailed (Zhang and others, 2020), and curvature differs wildly between parameter blocks such as embeddings, attention and MLPs, which a single global step size can't handle (Zhang and others, 2024).

## Matrix-aware optimisers

Adam treats each weight separately. Newer methods precondition whole weight matrices:
- **Shampoo** (Gupta and others, 2018) keeps two small statistics per weight matrix, one for its rows and one for its columns, and preconditions with their inverse fourth roots. A distributed implementation won the external tuning track of the AlgoPerf training-algorithms benchmark in 2024.
- **Muon** (Jordan and others, 2024) replaces each matrix's momentum $G = U\Sigma V^\top$ by its orthogonal part $UV^\top$, computed with a few Newton–Schulz iterations instead of an SVD. Every direction then gets the same step size. This is steepest descent with respect to the spectral norm (Bernstein and Newhouse, 2024). Moonshot AI trained the trillion-parameter Kimi K2 (2025) with a Muon variant.
- **Lion** (Chen and others, 2023), found by automated program search, applies the sign of a blend of momentum and gradient.

The cubic Newton–Schulz iteration $X \leftarrow \tfrac32 X - \tfrac12 XX^\top X$, started from $G/\|G\|_F$, maps each singular value $s$ to $\tfrac32 s - \tfrac12 s^3$. That pushes every singular value between 0 and $\sqrt3$ towards 1 while leaving the singular vectors alone. Muon uses a tuned higher-order version that needs only about five steps.

:::exercise
id: momentum-methods
title: Acceleration, conjugate gradient, Adam and orthogonalisation
--- prompt
All the quadratic problems are $f(x) = \tfrac12 x^\top A x$ with symmetric positive definite $A$, $\mu$ and $L$ its extreme eigenvalues and $\kappa = L/\mu$. Implement:

- `heavy_ball(A, x0, steps)` with $\eta = 4/(\sqrt L + \sqrt\mu)^2$ and $\beta = \big((\sqrt\kappa - 1)/(\sqrt\kappa + 1)\big)^2$, starting with $x_{-1} = x_0$. Return the array of `steps + 1` losses.
- `nesterov(A, x0, steps)` with step $1/L$ and $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$, also starting with $x_{-1} = x_0$ and returning the losses.
- `conjugate_gradient(A, b, iters)` solves $Ax = b$ from $x = 0$ and returns $x$. With residual $r = b - Ax$ and direction $p = r$ at the start, each iteration sets $\alpha = r^\top r / p^\top A p$, updates $x \mathrel{+}= \alpha p$ and $r_{\text{new}} = r - \alpha A p$, then $p = r_{\text{new}} + (r_{\text{new}}^\top r_{\text{new}} / r^\top r)\,p$. Stop early if $\|r\|$ falls below $10^{-12}$.
- `adam(grad, x0, lr, steps, b1=0.9, b2=0.999, eps=1e-8)` returns the final $x$ after `steps` Adam updates with bias correction.
- `newton_schulz(G, steps=25)` returns the cubic iteration's result, started from $G / \|G\|_F$.
--- starter
import numpy as np

def _f(A, x):
    return 0.5 * x @ A @ x

def heavy_ball(A, x0, steps):
    x = np.asarray(x0, float)
    L = np.linalg.eigvalsh(A)[-1]
    out = [_f(A, x)]
    for _ in range(steps):
        x = x - A @ x / L
        out.append(_f(A, x))
    return np.array(out)

def nesterov(A, x0, steps):
    return heavy_ball(A, x0, steps)

def conjugate_gradient(A, b, iters):
    return np.zeros(len(b))

def adam(grad, x0, lr, steps, b1=0.9, b2=0.999, eps=1e-8):
    x = np.asarray(x0, float)
    for _ in range(steps):
        x = x - lr * grad(x)
    return x

def newton_schulz(G, steps=25):
    return G / np.linalg.norm(G)
--- solution
import numpy as np

def _f(A, x):
    return 0.5 * x @ A @ x

def _constants(A):
    w = np.linalg.eigvalsh(A)
    return w[0], w[-1]

def heavy_ball(A, x0, steps):
    mu, L = _constants(A)
    k = L / mu
    eta = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
    beta = ((np.sqrt(k) - 1) / (np.sqrt(k) + 1)) ** 2
    prev = x = np.asarray(x0, float)
    out = [_f(A, x)]
    for _ in range(steps):
        x, prev = x - eta * (A @ x) + beta * (x - prev), x
        out.append(_f(A, x))
    return np.array(out)

def nesterov(A, x0, steps):
    mu, L = _constants(A)
    k = L / mu
    beta = (np.sqrt(k) - 1) / (np.sqrt(k) + 1)
    prev = x = np.asarray(x0, float)
    out = [_f(A, x)]
    for _ in range(steps):
        y = x + beta * (x - prev)
        x, prev = y - (A @ y) / L, x
        out.append(_f(A, x))
    return np.array(out)

def conjugate_gradient(A, b, iters):
    b = np.asarray(b, float)
    x = np.zeros(len(b))
    r = b.copy()
    p = r.copy()
    for _ in range(iters):
        if np.linalg.norm(r) < 1e-12:
            break
        Ap = A @ p
        alpha = (r @ r) / (p @ Ap)
        x = x + alpha * p
        r_new = r - alpha * Ap
        p = r_new + (r_new @ r_new) / (r @ r) * p
        r = r_new
    return x

def adam(grad, x0, lr, steps, b1=0.9, b2=0.999, eps=1e-8):
    x = np.asarray(x0, float)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for t in range(1, steps + 1):
        g = grad(x)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mhat = m / (1 - b1 ** t)
        vhat = v / (1 - b2 ** t)
        x = x - lr * mhat / (np.sqrt(vhat) + eps)
    return x

def newton_schulz(G, steps=25):
    X = G / np.linalg.norm(G)
    for _ in range(steps):
        X = 1.5 * X - 0.5 * X @ X.T @ X
    return X
--- tests
import numpy as np
eigs = np.geomspace(1, 1000, 50)
A = np.diag(eigs)
x0 = np.ones(50)
gd = [0.5 * x0 @ A @ x0]
x = x0.copy()
for _ in range(300):
    x = x - A @ x / 1000
    gd.append(0.5 * x @ A @ x)
hb, nag = heavy_ball(A, x0, 300), nesterov(A, x0, 300)
assert len(hb) == 301 and len(nag) == 301 and abs(hb[0] - gd[0]) < 1e-9, "Return the 301 losses, starting at f(x₀)"
assert gd[-1] > 1.0, f"With κ = 1000, gradient descent has barely touched the flat directions after 300 steps (f = {gd[-1]:.2f})"
assert hb[-1] < 1e-6 and nag[-1] < 1e-4, f"Momentum gets there: heavy ball {hb[-1]:.1e}, Nesterov {nag[-1]:.1e}"
rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.normal(size=(30, 30)))
M = Q @ np.diag(np.geomspace(1, 1e4, 30)) @ Q.T
b = rng.normal(size=30)
sol = np.linalg.solve(M, b)
err = lambda k: np.linalg.norm(conjugate_gradient(M, b, k) - sol) / np.linalg.norm(sol)
assert err(80) < 1e-10, f"With κ = 10⁴, conjugate gradient solves the 30-dimensional system to near machine precision in 80 steps; error {err(80):.1e}"
assert err(10) > 0.1, "Ten steps aren't enough"
assert err(30) > 1e-3, "In exact arithmetic 30 steps would be exact; in floating point, rounding spoils the conjugacy and it takes longer"
grad = lambda x: np.array([1000.0, 0.001]) * x
x1 = adam(grad, [1.0, 1.0], 0.01, 1)
assert np.allclose(x1, [0.99, 0.99], atol=1e-6), f"Adam's first step moves every coordinate by lr, whatever the gradient's scale; got {x1}"
xa = adam(grad, [1.0, 1.0], 0.01, 1000)
xg = np.array([1.0, 1.0])
for _ in range(1000):
    xg = xg - grad(xg) / 1000
assert abs(xa[1]) < 0.05 and abs(xg[1]) > 0.99, f"Per-coordinate scaling fixes a 10⁶ condition number: Adam's flat coordinate reaches {xa[1]:.3f}, gradient descent's is still {xg[1]:.3f}"
G = rng.normal(size=(4, 6))
U, s, Vt = np.linalg.svd(G, full_matrices=False)
O = newton_schulz(G)
assert np.allclose(O, U @ Vt, atol=1e-6), "Newton–Schulz converges to UVᵀ: same singular vectors, every singular value 1"
assert np.allclose(O @ O.T, np.eye(4), atol=1e-6), "The rows become orthonormal"
steep = np.diag([4.0, 36.0])
assert np.allclose(heavy_ball(steep, [1.0, 1.0], 2), [20, 29.25, 18.5]), "With μ = 4 and L = 36, η = 4/8² = 1/16 and β = (2/4)² = 1/4"
assert np.allclose(nesterov(steep, [1.0, 1.0], 2), [20, 1.580247, 1.097394], atol=1e-6), "With μ = 4 and L = 36, the step is 1/36 and β = 2/4"
--- hint
Keep the previous iterate in a second variable and update both at once with tuple assignment, `x, prev = new_x, x`. In Adam, bias correction divides by `1 - b1 ** t` and `1 - b2 ** t` with t starting at 1.
:::

:::quiz
Q: A strongly convex problem has κ = 10,000. Roughly how many times fewer steps does an accelerated method need than gradient descent for the same accuracy?
= 100 ~ 5
E: κ ln(1/ε) against √κ ln(1/ε): a ratio of √κ = 100.

Q: What does Nesterov's lower bound say?
+ No method built from past gradients can beat order √κ ln(1/ε) steps
- Gradient descent is already optimal, so momentum can't help on any convex function
- Momentum methods need second derivatives
E: That's in the worst case, for methods whose iterates stay in the span of past gradients, so acceleration is optimal. The worst-case quadratic reveals one new coordinate of the solution per gradient step.

Q: Why can heavy-ball momentum with its quadratic-tuned parameters be risky on general convex functions?
+ Its guarantee holds only for quadratics
- It requires the Hessian, which may not exist
- It always diverges on non-quadratic functions
E: Lessard and others found a smooth strongly convex function on which it cycles for ever. Nesterov's look-ahead gradient gives guarantees for every smooth convex function.

Q: Adam takes its first step from any starting point. How far does each coordinate move, approximately?
+ By the learning rate, whatever the gradient's size
- By the learning rate times the gradient, as in plain gradient descent
- Not at all, because of bias correction
E: After bias correction, m̂/√v̂ = g/|g| on the first step. So only the gradient's sign matters, and each coordinate moves the opposite way.

Q: What does Muon do to each weight matrix's momentum before applying it?
+ It replaces G = UΣVᵀ by UVᵀ, so every singular direction gets the same step
- It divides each entry by its running root-mean-square
- It clips the update's norm to 1
E: That's steepest descent under the spectral norm, computed cheaply with Newton–Schulz iterations.
:::
