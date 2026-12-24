---
id: flows-flow-matching
title: Normalising Flows and Flow Matching
summary: Generative models built from invertible maps. The change-of-variables formula; coupling and autoregressive flows; continuous flows and their likelihoods; flow matching, which trains a continuous flow by plain regression; why the conditional target works; straight paths, optimal-transport pairing and reflow; diffusion as a special case; and where flow matching is used.
minutes: 28
xp: 130
tags: normalising flows, flow matching, rectified flow, optimal transport, generative models
added: 0.5.0
---

A normalising flow turns simple noise into data with a map that can be run both ways. Because the map is invertible, the model gives an exact likelihood, which VAEs, GANs and plain diffusion models don't. Flows lost the race for image quality around 2020. Then their continuous version came back in a new form: **flow matching**, which trains them by plain regression and now underlies Stable Diffusion 3, Flux and Meta's Movie Gen.

This lesson uses the flow-matching convention: noise $x_0$ at time $t = 0$ and data $x_1$ at $t = 1$. That's the reverse of the diffusion lessons, where time runs towards the noise.

## The change-of-variables formula

Take an invertible map $f$ from data $x$ to a latent $z = f(x)$, where $z$ has a simple distribution $p_Z$ such as a standard normal. The density of $x$ is then exact:

$$\log p_X(x) = \log p_Z(f(x)) + \log\,\lvert\det J_f(x)\rvert$$

The determinant of the Jacobian measures how much $f$ stretches space near $x$. Where $f$ squeezes a region of data space into a small region of latent space, density piles up. In one dimension, if $z = 2x$ and $z$ is standard normal, then $x$ has half the spread, and its density at 0 is twice the latent density there.

Training maximises this log-likelihood directly. Sampling runs the map backwards: draw $z$, return $f^{-1}(z)$. Both need the map to be invertible and its determinant cheap, which for a general $d \times d$ Jacobian costs $O(d^3)$.

## Building invertible networks

The trick is to design layers whose Jacobians are triangular, so that the determinant is just the product of the diagonal.

**Coupling layers** (NICE in 2014, RealNVP in 2016) split the input into two halves $x_a$ and $x_b$. They pass $x_a$ through unchanged and transform $x_b$ with a scale and shift computed from $x_a$ by any network at all, however complicated:

$$z_b = x_b \odot e^{s(x_a)} + t(x_a)$$

The log-determinant is just the sum of $s(x_a)$, and inverting is easy because $x_a$ is still there to recompute $s$ and $t$: $x_b = (z_b - t(x_a)) \odot e^{-s(x_a)}$. Stacking layers, and swapping or permuting the halves between them, lets every part of the input be transformed. Glow (2018) learned the permutation as an invertible 1×1 convolution.

**Autoregressive flows** transform each coordinate using all the earlier ones. MAF computes densities in one pass but samples one coordinate at a time; IAF is the reverse, fast to sample but slow to evaluate.

Flows pay for their exactness. Every layer must keep the dimension, so there's no bottleneck, and a continuous invertible map can't change the shape of space: it can't cleanly split one blob of noise into separate clusters without leaving thin bridges of density between them. Flows remain useful where an exact density matters, such as flexible posteriors in variational inference and simulation-based inference in science.

## Continuous flows

Instead of a stack of layers, let the points move along a **velocity field** for a unit of time:

$$\frac{dx}{dt} = v_\theta(x, t)$$

Any smooth velocity field gives an invertible map (run the ODE backwards to invert), so the network has no architectural restrictions at all. This is a *continuous normalising flow* (Chen and others, 2018, "Neural ODEs"). The log-density changes along a path at a rate set by the divergence of the field, the trace of its Jacobian, which FFJORD (2019) estimated with random projections:

$$\frac{d \log p(x(t))}{dt} = -\operatorname{tr}\frac{\partial v_\theta}{\partial x}$$

The catch is training. Maximum likelihood needs the ODE solved for every training example at every step, and the solver can take hundreds of network evaluations that grow as training proceeds. Continuous flows were elegant and slow.

## Flow matching: training by regression

In 2022, three groups found the same way round this. Lipman and others called it **flow matching**, Liu and others **rectified flow**, and Albergo and Vanden-Eijnden **stochastic interpolants**. Instead of solving the ODE, choose in advance how each noise point should travel to a data point, and regress the network onto that motion. The simplest choice pairs random noise $x_0$ with a random data point $x_1$ and moves in a straight line:

$$x_t = (1 - t)\,x_0 + t\,x_1$$

That path has the constant velocity $x_1 - x_0$, so the training loss is

$$\mathcal L(\theta) = \mathbb E\,\big\lVert v_\theta(x_t, t) - (x_1 - x_0)\big\rVert^2$$

with $t$ drawn at random each time. No ODE is solved during training. Each step costs one network evaluation, just like training a diffusion model. To sample, draw noise and integrate $dx/dt = v_\theta$ from $t = 0$ to 1 with any ODE solver.

## Why the conditional target works

Many straight lines pass through the same point $x$ at time $t$, each with a different velocity, so the target for a given input is noisy. As with denoising score matching, a squared error is minimised by the *average* target:

$$v^\star(x, t) = \mathbb E[x_1 - x_0 \mid x_t = x]$$

This averaged field is the **marginal velocity**. Lipman and others proved that following it moves the whole cloud of noise points so that at every time it has the same distribution as the cloud of interpolated points. At $t = 1$, that's the data. So training on easy per-pair targets learns the one field that transports noise to data, without ever writing that field down. The loss can't fall to zero, because the averaging leaves an irreducible spread of targets.

In the exercise you can check this directly. For Gaussian noise and Gaussian data the marginal velocity has a closed form, and a least-squares fit on the per-pair targets recovers it.

## Straight paths and few steps

The individual lines are straight, but the averaged field isn't. Where lines cross, their velocities are averaged, and the paths the ODE actually follows bend. Bent paths need many solver steps. In the extreme case, a single Euler step from $t = 0$ fails badly. At $t = 0$ the noise point says nothing about which data point it's paired with, so the average velocity points every sample at the *mean* of the data, and one step collapses all of them onto it. That's the same blur that a one-step denoiser produces.

Two ideas straighten the paths:
- **Better pairing.** Pair noise and data points so that their lines don't cross. Within each minibatch, solve a small optimal-transport problem that pairs points with as little total movement as possible (Tong and others, and Pooladian and others, 2023). In one dimension that's just sorting both samples and pairing them in order. When no lines cross, every point has a single velocity, the field equals the per-pair target, and one Euler step is enough.
- **Reflow.** Train a model, use it to generate pairs of noise and the samples they produce, then train a new model on those pairs. The paths an ODE follows never cross, so the straight lines joining these pairs cross far less than random pairs do, and each round straightens the paths. InstaFlow (2023) used reflow and distillation to generate images in one step.

## Diffusion is flow matching with Gaussian paths

Diffusion models fit this picture too. Their noising process is a Gaussian path, a mixture of data and noise whose proportions depend on time, and the straight line above is another Gaussian path. For Gaussian paths the velocity can be computed from the score, so a velocity network and a score network carry the same information. For the straight-line path:

$$v(x, t) = \frac{x + (1 - t)\,\nabla_x \log p_t(x)}{t}$$

So "diffusion or flow matching?" is less a choice of model than of three design decisions:
- **Path.** The schedule that mixes noise and data.
- **Prediction target.** Noise, clean data, score or velocity. The "v-prediction" of Salimans and Ho (2022) is the velocity along a trigonometric path.
- **Time weighting.** Which times training emphasises. Stable Diffusion 3 (Esser and others, 2024) used straight paths with a velocity target, and drew $t$ more often from the middle, where predicting the velocity is hardest.

## Where flow matching is used

- **Images:** Stable Diffusion 3 and Black Forest Labs' Flux are rectified-flow transformers.
- **Video:** Meta's Movie Gen (2024) trained its video model with flow matching.
- **Speech:** Meta's Voicebox (2023) used flow matching for speech generation and editing.
- **Robotics:** Physical Intelligence's π0 (2024) generates robot actions with a flow-matching head on a vision-language model.
- **Text:** discrete relatives of diffusion and flow matching generate many tokens in parallel by repeatedly unmasking them, as in the 8-billion-parameter LLaDA (2025). Inception Labs' Mercury and Google's Gemini Diffusion were early commercial examples.

:::exercise
id: flow-matching
title: A coupling flow and flow matching
--- prompt
Implement two kinds of flow with NumPy.

A **coupling flow** on 2-D points, as arrays of shape `(n, 2)`, with `params = (ws, bs, wt, bt)`:
- `coupling_forward(x, params)` keeps the first coordinate $a$ and transforms the second. With $s = \tanh(w_s a + b_s)$, it returns `(z, log_det)`, where `z` has first coordinate $a$ and second coordinate $x_b e^{s} + w_t a + b_t$, and `log_det` is $s$ for each point.
- `coupling_inverse(z, params)` undoes it.
- `flow_log_prob(x, layers)` passes the points through each layer in turn, swapping the two coordinates after every layer (`z[:, ::-1]`). It returns the standard normal log-density of the result plus the summed log-determinants.

**Flow matching** in one dimension, with noise $x_0$ at $t = 0$ and data $x_1$ at $t = 1$:
- `cfm_pair(x0, x1, t)` returns `(x_t, target)`: the straight-line interpolation and its velocity $x_1 - x_0$.
- `gaussian_velocity(x, t, mu, s)` returns the marginal velocity when $x_0 \sim \mathcal N(0, 1)$ and $x_1 \sim \mathcal N(\mu, s^2)$ are paired at random. It is $\mu + c\,(x - t\mu)$, where $c = (t s^2 - (1 - t)) / ((1 - t)^2 + t^2 s^2)$.
- `euler_sample(velocity, x0, n_steps)` integrates $dx/dt = v(x, t)$ from $t = 0$ to 1 in `n_steps` equal Euler steps, where `velocity(x, t)` gives $v$.
- `fit_velocity(x0, x1, t)` fits $a x_t + b$ to the targets by least squares at one time $t$, and returns `(a, b)` as floats.
- `ot_pairs(x0, x1)` re-pairs the samples by sorting, so that the smallest `x0` goes with the smallest `x1`, and so on. Return the values of `x1` rearranged so that element `i` is the partner of `x0[i]`.
--- starter
import math
import numpy as np

def coupling_forward(x, params):
    x = np.asarray(x, dtype=float)
    return x.copy(), np.zeros(len(x))

def coupling_inverse(z, params):
    return np.asarray(z, dtype=float).copy()

def flow_log_prob(x, layers):
    return np.zeros(len(x))

def cfm_pair(x0, x1, t):
    return np.asarray(x0, dtype=float), np.asarray(x1, dtype=float)

def gaussian_velocity(x, t, mu, s):
    return np.zeros_like(np.asarray(x, dtype=float))

def euler_sample(velocity, x0, n_steps):
    return np.array(x0, dtype=float)

def fit_velocity(x0, x1, t):
    return 0.0, 0.0

def ot_pairs(x0, x1):
    return np.asarray(x1, dtype=float)
--- solution
import math
import numpy as np

def coupling_forward(x, params):
    ws, bs, wt, bt = params
    x = np.asarray(x, dtype=float)
    a, b = x[:, 0], x[:, 1]
    log_scale = np.tanh(ws * a + bs)
    z = np.stack([a, b * np.exp(log_scale) + wt * a + bt], axis=1)
    return z, log_scale

def coupling_inverse(z, params):
    ws, bs, wt, bt = params
    z = np.asarray(z, dtype=float)
    a, zb = z[:, 0], z[:, 1]
    log_scale = np.tanh(ws * a + bs)
    return np.stack([a, (zb - wt * a - bt) * np.exp(-log_scale)], axis=1)

def flow_log_prob(x, layers):
    z = np.asarray(x, dtype=float)
    total = np.zeros(len(z))
    for params in layers:
        z, log_det = coupling_forward(z, params)
        total += log_det
        z = z[:, ::-1]
    return total - 0.5 * np.sum(z ** 2, axis=1) - math.log(2 * math.pi)

def cfm_pair(x0, x1, t):
    x0, x1 = np.asarray(x0, dtype=float), np.asarray(x1, dtype=float)
    return (1 - t) * x0 + t * x1, x1 - x0

def gaussian_velocity(x, t, mu, s):
    x = np.asarray(x, dtype=float)
    c = (t * s ** 2 - (1 - t)) / ((1 - t) ** 2 + t ** 2 * s ** 2)
    return mu + c * (x - t * mu)

def euler_sample(velocity, x0, n_steps):
    x = np.array(x0, dtype=float)
    dt = 1.0 / n_steps
    for k in range(n_steps):
        x = x + dt * velocity(x, k * dt)
    return x

def fit_velocity(x0, x1, t):
    xt, target = cfm_pair(x0, x1, t)
    design = np.stack([xt, np.ones_like(xt)], axis=1)
    (a, b), *_ = np.linalg.lstsq(design, target, rcond=None)
    return float(a), float(b)

def ot_pairs(x0, x1):
    x0, x1 = np.asarray(x0, dtype=float), np.asarray(x1, dtype=float)
    paired = np.empty_like(x1)
    paired[np.argsort(x0)] = np.sort(x1)
    return paired
--- tests
import math
import numpy as np
p1, p2 = (0.8, 0.2, 0.5, -0.3), (-0.6, 0.1, -0.4, 0.5)
z, log_det = coupling_forward(np.array([[1.0, 2.0]]), p1)
assert np.allclose(z, [[1.0, 2.0 * math.exp(math.tanh(1.0)) + 0.2]]) and np.allclose(log_det, [math.tanh(1.0)]), "With a = 1 and b = 2: s = tanh(1.0), and z_b = 2 e^s + 0.2"
rng = np.random.default_rng(0)
x = rng.normal(size=(6, 2)) * 2
z, log_det = coupling_forward(x, p1)
assert np.allclose(z[:, 0], x[:, 0]), "A coupling layer passes the first coordinate through unchanged"
assert np.allclose(coupling_inverse(z, p1), x), "coupling_inverse should undo coupling_forward"
h = 1e-6
for i in range(len(x)):
    J = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        J[:, j] = (coupling_forward((x[i] + e)[None], p1)[0][0] - coupling_forward((x[i] - e)[None], p1)[0][0]) / (2 * h)
    assert abs(math.log(abs(np.linalg.det(J))) - log_det[i]) < 1e-6, "log_det should equal log |det J| for the layer"
assert abs(flow_log_prob(np.zeros((1, 2)), [])[0] + math.log(2 * math.pi)) < 1e-12, "With no layers, it's the standard normal log-density"
pts = x[:3]
z1, l1 = coupling_forward(pts, p1)
z2, l2 = coupling_forward(z1[:, ::-1], p2)
expected = l1 + l2 - 0.5 * np.sum(z2 ** 2, axis=1) - math.log(2 * math.pi)
assert np.allclose(flow_log_prob(pts, [p1, p2]), expected), "Swap the coordinates after each layer and add up the log-determinants"
g = np.arange(-10, 10, 0.05) + 0.025
X, Y = np.meshgrid(g, g)
grid = np.stack([X.ravel(), Y.ravel()], axis=1)
mass = np.exp(flow_log_prob(grid, [p1, p2])).sum() * 0.05 ** 2
assert abs(mass - 1) < 0.01, f"The flow's density should integrate to 1, not {mass:.3f}"
xt, target = cfm_pair(np.array([0.0, 1.0]), np.array([2.0, -1.0]), 0.25)
assert np.allclose(xt, [0.5, 0.5]) and np.allclose(target, [2.0, -2.0]), "x_t = (1 - t) x0 + t x1, and the target is x1 - x0"
mu, s = 3.0, 0.5
assert np.allclose(gaussian_velocity(np.array([-1.0, 0.0, 2.0]), 0.0, mu, s), [4.0, 3.0, 1.0]), "At t = 0 every point heads for the data mean: v = mu - x"
x0 = rng.normal(size=100000)
velocity = lambda z, t: gaussian_velocity(z, t, mu, s)
many = euler_sample(velocity, x0, 200)
assert np.abs(many - (mu + s * x0)).max() < 0.05, "200 Euler steps should carry each x0 to mu + s x0"
one = euler_sample(velocity, x0, 1)
assert one.std() < 1e-6 and abs(one.mean() - mu) < 1e-6, "One step with the marginal velocity collapses every sample onto the data mean"
x1 = rng.normal(mu, s, size=100000)
for t in (0.0, 0.3, 0.7):
    a, b = fit_velocity(x0, x1, t)
    c = (t * s ** 2 - (1 - t)) / ((1 - t) ** 2 + t ** 2 * s ** 2)
    assert abs(a - c) < 0.02 and abs(b - (mu - c * t * mu)) < 0.03, f"Regressing on x1 - x0 at t = {t} should recover the marginal velocity"
x1_ot = ot_pairs(x0, x1)
assert np.allclose(np.sort(x1_ot), np.sort(x1)), "ot_pairs only re-pairs: it returns the same x1 values"
assert np.mean((x1_ot - x0) ** 2) < np.mean((x1 - x0) ** 2) - 0.5, "Sorted pairing should cut the total distance moved"
order = np.argsort(x0)
xt_ot, _ = cfm_pair(x0, x1_ot, 0.5)
assert np.all(np.diff(xt_ot[order]) >= 0), "With sorted pairs, no two paths cross"
a, b = fit_velocity(x0, x1_ot, 0.0)
assert np.abs(x0 + a * x0 + b - (mu + s * x0)).max() < 0.05, "With straight paths that don't cross, one Euler step lands each sample in the right place"
--- hint
In `coupling_inverse`, the first coordinate is unchanged, so you can recompute $s$ and the shift from it and solve for $x_b$. For `fit_velocity`, build a design matrix with columns `x_t` and ones and call `np.linalg.lstsq`. For `ot_pairs`, `paired[np.argsort(x0)] = np.sort(x1)` puts the k-th smallest `x1` where the k-th smallest `x0` is.
:::

:::quiz
Q: A one-dimensional flow maps x to z = 2x, and z is standard normal. What is the density of x at 0? (The standard normal density at 0 is 0.399.)
= 0.798 ~ 0.005
E: p_X(0) = p_Z(0) × |dz/dx| = 0.399 × 2. Squeezing x into half the spread doubles its density.

Q: Why are coupling layers cheap to invert and to compute the log-determinant of?
+ Half the input passes through unchanged, so the Jacobian is triangular
- They use only linear maps, whose determinant can be found by elimination in a single pass
- Their determinant is always 1
E: The log-determinant is just the sum of the log-scales, however complicated the network that computes them.

Q: Flow matching trains on the velocity x₁ − x₀ of one random pair. What does the network learn?
+ The average velocity of all the pairs at each point
- The velocity of whichever pair passes nearest to each point
- A different velocity field for every training example
E: A squared error is minimised by the average target, and that average is the marginal velocity. Following it moves the noise distribution to the data distribution.

Q: With randomly paired noise and data, why does a single Euler step from t = 0 send every sample to the data mean?
+ A noise point at t = 0 says nothing about its partner
- The step size is too small, so that the samples don't get far enough from their start
- The velocity network isn't trained at t = 0
E: Averaging over all possible partners gives E[x₁] − x₀, so x₀ + 1 × (E[x₁] − x₀) = E[x₁] for every sample.

Q: What does pairing noise and data by minibatch optimal transport change?
+ The learned paths are straighter
- It makes the model's density exact
- It removes the need for noise at the start
E: When lines don't cross, the average velocity at each point equals the per-pair velocity, so the paths stay straight. Fewer solver steps are then needed.
:::
