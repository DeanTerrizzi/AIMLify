---
id: score-sde
title: Score-Based Models and SDEs
summary: The continuous view of diffusion. What a score is and why it ignores the normalising constant; sampling with Langevin dynamics; learning scores by denoising; Tweedie's formula; why many noise levels are needed; the forward and reverse SDEs; the probability flow ODE; guidance as score arithmetic; and the fast samplers used today.
minutes: 28
xp: 130
tags: score matching, langevin dynamics, sde, diffusion, generative models
added: 0.5.0
---

The diffusion lesson trained a network to predict the noise in a noisy image, and noted in passing that this is the same as estimating a *score*. This lesson takes that remark seriously. Thinking in scores explains why diffusion needs many noise levels. It also puts DDPM and the other noise-based models into one framework, and it's where the fast samplers in today's image and video models come from.

## What a score is

The **score** of a distribution is the gradient of its log-density:

$$s(x) = \nabla_x \log p(x)$$

It points uphill, towards where the data is denser. Its great advantage is that it ignores the normalising constant. Many models are easy to write as $p(x) = e^{-E(x)}/Z$ with an energy $E$, but $Z$ is an integral over every possible $x$ and usually impossible to compute. Because $\log Z$ doesn't depend on $x$, its gradient is zero:

$$\nabla_x \log p(x) = -\nabla_x E(x)$$

Two examples:
- For a Gaussian $\mathcal N(\mu, \sigma^2)$ the score is $-(x - \mu)/\sigma^2$, a pull back towards the mean that is stronger when the distribution is narrow.
- For a mixture, the score is an average of the components' scores, weighted by how likely each component is to have produced $x$. Close to one component, that component's pull dominates.

## Sampling with only a score: Langevin dynamics

If you know the score, you can draw samples without ever knowing $p$. **Langevin dynamics** takes small steps uphill and adds noise:

$$x_{k+1} = x_k + \tfrac{\eta}{2}\, s(x_k) + \sqrt{\eta}\; z_k$$

Here $z_k$ is fresh standard normal noise at every step. Without the noise this would be gradient ascent, and every point would pile up on a peak. The noise spreads the points out by just the right amount: as the step size $\eta$ shrinks and the number of steps grows, the points end up distributed according to $p$. A finite step size leaves a small bias. Adding a Metropolis accept-or-reject test, as in the MCMC lesson, removes it, and the result is called MALA.

Two problems stop plain Langevin dynamics working on real data:
1. **Modes don't mix.** Suppose the data forms two well-separated clusters holding 80% and 20% of the points. A chain finds the nearest cluster quickly but almost never crosses the empty valley between them. Start chains spread evenly and you get roughly 50/50, not 80/20. The score inside one cluster says nothing about how much mass the other one holds.
2. **The score is unreliable where there's no data.** A learned score is only trained where the training points are. Real data such as images lies near a thin, low-dimensional surface, so most of space has no data at all, and a chain that starts there follows a score that was never trained.

## Learning a score without the density

You can't regress a network onto $\nabla \log p$ directly, because you don't know it. There are three ways round this:
- **Score matching** (Hyvärinen, 2005) rewrites the regression loss so that it depends only on the network: it becomes the average of $\tfrac12\lVert s_\theta\rVert^2$ plus the trace of the network's Jacobian. That trace costs one backward pass per input dimension, far too many for images.
- **Sliced score matching** (Song and others, 2019) estimates the trace along a few random directions instead, at the cost of one extra product per direction.
- **Denoising score matching** (Vincent, 2011) is the one that won. Add Gaussian noise to each training point, $\tilde x = x + \sigma\varepsilon$, and regress on the score of the noise you added, which you know exactly: $-\varepsilon/\sigma$.

$$\mathcal L(\theta) = \mathbb E\,\big\lVert s_\theta(x + \sigma\varepsilon) + \varepsilon/\sigma \big\rVert^2$$

The target is noisy, because one noisy point could have come from many clean ones. But a squared error is minimised by the *average* target, and averaging over every clean point that could have produced $\tilde x$ gives exactly the score of $p_\sigma$, the data blurred by noise of scale $\sigma$. The loss never reaches zero. Its floor is the part of the target that $\tilde x$ can't explain, so watch whether the loss falls, not its absolute value.

At the optimum, $\varepsilon/\sigma$ is predicted by $-s(\tilde x)$. So predicting the noise and predicting the score are the same task on a different scale, and the noise-prediction loss from the diffusion lesson is denoising score matching in disguise.

## Tweedie's formula: the best denoiser

Given a noisy $\tilde x = x + \sigma\varepsilon$, the best guess of the clean $x$ in squared error is its posterior mean, and that has a remarkably simple form:

$$\mathbb E[x \mid \tilde x] = \tilde x + \sigma^2\, \nabla \log p_\sigma(\tilde x)$$

This is **Tweedie's formula**, published by Herbert Robbins in 1956, who credited Maurice Tweedie. The score of the noisy data says which way the clean data lies, and $\sigma^2$ says how far to go. A good denoiser and a good score model are therefore interchangeable. Many diffusion networks are trained to output a denoised image $D(\tilde x; \sigma)$, and samplers recover the score as $(D - \tilde x)/\sigma^2$.

For Gaussian data the formula gives the familiar shrinkage towards the mean: the noisier the observation, the further it is pulled back.

## Many noise levels

Noise fixes both problems with Langevin dynamics. Heavily blurred data fills the whole space, so its score is trained everywhere, and the blur joins the clusters so chains move between them freely. But heavily blurred data isn't the data. **Noise-conditional score networks** (Song and Ermon, 2019) therefore learn the score at a whole sequence of noise levels, with one network that takes $\sigma$ as an input. The largest level is about the distance between the furthest-apart training points, and the smallest is almost nothing. The levels are spaced geometrically, so that neighbouring blurred distributions overlap well.

To sample, **annealed Langevin dynamics** runs a few Langevin steps at each level, from the largest to the smallest, with step sizes proportional to $\sigma^2$:
- At high noise the clusters are joined, and the chains settle across them in the right proportions.
- As the noise falls, each chain is caught by the cluster it's in.
- The final levels sharpen the details.

In the exercise, plain Langevin dynamics on an 80/20 mixture gives 50/50, while annealing gives close to the right 80/20.

## One framework: stochastic differential equations

Song and others (2021) took the number of noise levels to infinity. Adding noise continuously over a time $t$ from 0 to $T$ is a **stochastic differential equation** (SDE):

$$dx = f(x, t)\,dt + g(t)\,dw$$

Here $f$ is a deterministic drift, $g$ sets how quickly noise is added, and $dw$ is a tiny random kick (Brownian motion). Two choices cover the main families of models:
- **Variance exploding** (VE): no drift, and the noise grows without limit, so $x_t = x_0 + \sigma(t)\,\varepsilon$. This is the continuous version of noise-conditional score networks.
- **Variance preserving** (VP): a drift shrinks $x$ as noise is added, keeping the total variance near 1, so $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$. This is the continuous version of DDPM.

A result of Brian Anderson (1982) says that a diffusion like this can be run backwards in time. The reverse process is another SDE, and it needs only the score of the noisy data at each time:

$$dx = \big[f - g^2\, \nabla_x \log p_t(x)\big]\,dt + g\, d\bar w$$

Here time runs from $T$ back to 0, and $d\bar w$ is Brownian motion running backwards. Learn $\nabla \log p_t$ for every $t$ by denoising score matching, with $t$ as an input, and you can turn noise into data by solving this equation numerically. DDPM's sampler is one way of discretising it.

## The probability flow ODE

The same paper showed that a *deterministic* process has exactly the same distribution at every time:

$$\frac{dx}{dt} = f(x,t) - \tfrac12\, g(t)^2\, \nabla_x \log p_t(x)$$

This **probability flow ODE** moves each point along a smooth path with no random kicks. Yet a cloud of points following it has the same spread at every moment as one following the SDE. Being deterministic brings three benefits:
- **Exact likelihoods.** The ODE is a continuous normalising flow (next lesson), so the change-of-variables formula gives $\log p(x)$.
- **Encoding.** Each data point maps to one noise vector and back, so you can edit or interpolate in noise space. DDIM is a discretisation of this ODE, which is why DDIM inversion works.
- **Fast solvers.** Smooth ODEs can be solved accurately in far fewer steps than SDEs.

For the variance-exploding process with $\sigma(t) = t$, the ODE takes an especially simple form, used by the EDM samplers below:

$$\frac{dx}{d\sigma} = -\sigma\, \nabla_x \log p_\sigma(x)$$

Solving it from a large $\sigma$ down to almost zero carries pure noise to data. In the exercise, 18 steps of it turn noise into the 80/20 mixture with the right proportions, a job that took annealed Langevin dynamics 1,000 steps.

## Guidance is score arithmetic

Bayes' rule becomes very simple in terms of scores, because the evidence term doesn't depend on $x$ and its gradient vanishes:

$$\nabla_x \log p(x \mid y) = \nabla_x \log p(x) + \nabla_x \log p(y \mid x)$$

So you can steer an unconditional model towards a condition $y$ by adding a second gradient:
- **Classifier guidance** (Dhariwal and Nichol, 2021) adds the gradient of a classifier trained on noisy images, scaled up to strengthen the effect.
- **Classifier-free guidance**, from the diffusion lesson, needs no classifier. The difference between the conditional and unconditional scores *is* the classifier's gradient, by the same rule.
- **Inverse problems** such as deblurring, inpainting or MRI reconstruction add the gradient of a measurement model, so that the sample agrees with what was observed. Diffusion posterior sampling (Chung and others, 2023) is one such method.

## Samplers in practice

Karras and others (2022), in a paper known as **EDM**, separated design choices that earlier papers had tangled together, and tuned each one.

**Solver.** Heun's method takes an Euler step, measures the slope again at its end, and redoes the step with the average of the two slopes. For the same number of network evaluations it's far more accurate than Euler's method.

**Step schedule.** Evenly spaced noise levels waste steps at high noise, where the paths are nearly straight, and leave too few for low noise, where fine detail is decided. EDM spaces $N$ levels evenly in $\sigma^{1/\rho}$. With $a = \sigma_{\max}^{1/\rho}$ and $b = \sigma_{\min}^{1/\rho}$:

$$\sigma_i = \Big(a + \tfrac{i}{N-1}\,(b - a)\Big)^{\rho}$$

For images scaled to $[-1, 1]$, they used $\sigma_{\max} = 80$, $\sigma_{\min} = 0.002$ and $\rho = 7$. As $\rho$ grows, the spacing approaches a geometric one.

**Preconditioning.** Scale the network's inputs and outputs so that they have unit variance at every noise level, and train mostly on the noise levels that matter.

**Stochasticity.** Adding a little fresh noise during sampling can correct earlier errors, but with a good ODE solver it often isn't needed.

With these choices, 18 Heun steps (35 network evaluations) reached a record FID of 1.79 on class-conditional CIFAR-10. Solvers such as **DPM-Solver** (Lu and others, 2022) exploit the ODE's structure, solving the linear part exactly, and make good images in 10 to 20 evaluations. Below that, distillation takes over: **consistency models** (Song and others, 2023) learn to jump from any point on an ODE path straight to its end, in one or two steps.

:::exercise
id: score-sde
title: Scores, Langevin dynamics and the probability flow ODE
--- prompt
Implement the score machinery in one dimension with NumPy. Every function should work on arrays of points.

- `gmm_score(x, means, sigmas, weights)` returns the score of a Gaussian mixture at each point. Work out each component's log weight plus log-density, turn these into responsibilities with a stable softmax (subtract the largest before exponentiating), and return the responsibility-weighted average of the component scores $(\mu_k - x)/\sigma_k^2$. It must stay finite far from every component.
- `langevin(score, x, step, n_steps, rng)` runs unadjusted Langevin dynamics. `score` is a function of the array of points; draw the noise with `rng.normal`.
- `annealed_langevin(means, sigmas, weights, x, noise_levels, steps_per_level, eps, rng)` runs `langevin` at each noise level in turn, on the mixture blurred by that level: each component's standard deviation becomes $\sqrt{\sigma_k^2 + \text{level}^2}$. Use step size `eps * level**2`.
- `dsm_loss(score, data, sigma, rng)` returns the denoising score matching loss: the mean over the data of $(s(x + \sigma\varepsilon) + \varepsilon/\sigma)^2$, with one draw of $\varepsilon$ per point.
- `tweedie_denoise(x_noisy, sigma, score)` returns the posterior mean, given the score already evaluated at the noisy points.
- `edm_sigmas(n, sigma_min=0.002, sigma_max=80.0, rho=7.0)` returns EDM's `n` noise levels, from `sigma_max` down to `sigma_min`.
- `ode_sample(score_at, x, sigmas, heun=False)` solves $dx/d\sigma = -\sigma\, s(x, \sigma)$ from `sigmas[0]` to `sigmas[-1]`, where `score_at(x, sigma)` gives the score of the blurred data. Take Euler steps. With `heun=True`, redo each step with the average of the slopes at its start and its end, except when the next level is 0.
--- starter
import math
import numpy as np

def gmm_score(x, means, sigmas, weights):
    return np.zeros_like(np.asarray(x, dtype=float))

def langevin(score, x, step, n_steps, rng):
    x = np.array(x, dtype=float)
    for _ in range(n_steps):
        x = x + step * score(x)
    return x

def annealed_langevin(means, sigmas, weights, x, noise_levels, steps_per_level, eps, rng):
    return langevin(lambda z: gmm_score(z, means, sigmas, weights), x, eps, steps_per_level, rng)

def dsm_loss(score, data, sigma, rng):
    return 0.0

def tweedie_denoise(x_noisy, sigma, score):
    return np.asarray(x_noisy, dtype=float)

def edm_sigmas(n, sigma_min=0.002, sigma_max=80.0, rho=7.0):
    return np.linspace(sigma_max, sigma_min, n)

def ode_sample(score_at, x, sigmas, heun=False):
    return np.array(x, dtype=float)
--- solution
import math
import numpy as np

def gmm_score(x, means, sigmas, weights):
    x = np.asarray(x, dtype=float)[..., None]
    means, sigmas, weights = (np.asarray(p, dtype=float) for p in (means, sigmas, weights))
    log_comp = np.log(weights) - np.log(sigmas) - 0.5 * ((x - means) / sigmas) ** 2
    resp = np.exp(log_comp - log_comp.max(axis=-1, keepdims=True))
    resp /= resp.sum(axis=-1, keepdims=True)
    return np.sum(resp * (means - x) / sigmas ** 2, axis=-1)

def langevin(score, x, step, n_steps, rng):
    x = np.array(x, dtype=float)
    for _ in range(n_steps):
        x = x + 0.5 * step * score(x) + math.sqrt(step) * rng.normal(size=x.shape)
    return x

def annealed_langevin(means, sigmas, weights, x, noise_levels, steps_per_level, eps, rng):
    x = np.array(x, dtype=float)
    for level in noise_levels:
        widened = np.sqrt(np.asarray(sigmas, dtype=float) ** 2 + level ** 2)
        x = langevin(lambda z: gmm_score(z, means, widened, weights), x, eps * level ** 2, steps_per_level, rng)
    return x

def dsm_loss(score, data, sigma, rng):
    data = np.asarray(data, dtype=float)
    eps = rng.normal(size=data.shape)
    return float(np.mean((score(data + sigma * eps) + eps / sigma) ** 2))

def tweedie_denoise(x_noisy, sigma, score):
    return np.asarray(x_noisy, dtype=float) + sigma ** 2 * np.asarray(score, dtype=float)

def edm_sigmas(n, sigma_min=0.002, sigma_max=80.0, rho=7.0):
    a, b = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    return (a + np.arange(n) / (n - 1) * (b - a)) ** rho

def ode_sample(score_at, x, sigmas, heun=False):
    x = np.array(x, dtype=float)
    for s, s_next in zip(sigmas[:-1], sigmas[1:]):
        slope = -s * score_at(x, s)
        x_next = x + (s_next - s) * slope
        if heun and s_next > 0:
            slope_next = -s_next * score_at(x_next, s_next)
            x_next = x + (s_next - s) * 0.5 * (slope + slope_next)
        x = x_next
    return x
--- tests
import math
import numpy as np
assert np.allclose(gmm_score(np.array([0.0, 1.0, -2.0]), [0.0], [1.0], [1.0]), [0.0, -1.0, 2.0]), "For N(0, 1) the score is -x"
assert abs(float(gmm_score(np.array([0.0]), [-1.0, 1.0], [1.0, 1.0], [0.5, 0.5])[0])) < 1e-12, "Halfway between two equal components, their pulls cancel"
m3, s3, w3 = np.array([-2.0, 0.5, 3.0]), np.array([0.5, 1.0, 0.7]), np.array([0.3, 0.5, 0.2])
def log_density(x):
    x = np.asarray(x, dtype=float)[:, None]
    return np.log(np.sum(w3 / (s3 * math.sqrt(2 * math.pi)) * np.exp(-0.5 * ((x - m3) / s3) ** 2), axis=1))
grid = np.linspace(-4, 5, 37)
numeric = (log_density(grid + 1e-5) - log_density(grid - 1e-5)) / 2e-5
assert np.allclose(gmm_score(grid, m3, s3, w3), numeric, atol=1e-5), "gmm_score should be the derivative of the mixture's log-density"
assert np.all(np.isfinite(gmm_score(np.array([60.0, -60.0]), m3, s3, w3))), "Use a stable softmax, so the score stays finite far from every component"
rng = np.random.default_rng(0)
xs = langevin(lambda z: -(z - 2.0) / 0.25, rng.normal(size=3000), 0.01, 800, rng)
assert abs(xs.mean() - 2.0) < 0.05 and abs(xs.std() - 0.5) < 0.05, f"Langevin dynamics on N(2, 0.5²) should match its mean and spread, not {xs.mean():.2f} and {xs.std():.2f}"
means, sig, w = [-4.0, 4.0], [0.5, 0.5], [0.8, 0.2]
start = rng.uniform(-8, 8, size=2000)
plain = langevin(lambda z: gmm_score(z, means, sig, w), start, 0.01, 500, rng)
assert (plain > 0).mean() > 0.4, "Plain Langevin dynamics can't cross between the modes, so it keeps roughly the starting split"
annealed = annealed_langevin(means, sig, w, start, np.geomspace(10.0, 0.1, 10), 100, 0.1, rng)
share = (annealed > 0).mean()
assert 0.15 < share < 0.3, f"Annealed Langevin dynamics should put about 20% of the points in the right-hand mode, not {share:.0%}"
assert abs(annealed[annealed < 0].std() - 0.5) < 0.1, "Annealing should finish with each mode at its true width"
data = rng.normal(1.0, 2.0, size=20000)
sigma = 1.5
noised = lambda z: -(z - 1.0) / (4.0 + sigma ** 2)
clean = lambda z: -(z - 1.0) / 4.0
loss = lambda f: dsm_loss(f, data, sigma, np.random.default_rng(1))
assert abs(loss(noised) - (1 / sigma ** 2 - 1 / (4 + sigma ** 2))) < 0.01, "With the true score of the blurred data, the loss sits at its floor of 1/σ² − 1/(s² + σ²)"
assert loss(noised) < loss(clean), "The loss is minimised by the score of the blurred data, not the clean data"
assert loss(noised) < min(loss(lambda z: 1.2 * noised(z)), loss(lambda z: 0.8 * noised(z))), "Scaling the right score up or down makes the loss worse"
mu, s = 1.0, 2.0
noisy = np.array([0.0, 3.0, -5.0])
assert np.allclose(tweedie_denoise(noisy, sigma, -(noisy - mu) / (s ** 2 + sigma ** 2)), mu + s ** 2 / (s ** 2 + sigma ** 2) * (noisy - mu)), "For Gaussian data, Tweedie's formula is shrinkage towards the mean"
sched = edm_sigmas(18)
assert len(sched) == 18 and abs(sched[0] - 80.0) < 1e-9 and abs(sched[-1] - 0.002) < 1e-12, "The schedule runs from sigma_max down to sigma_min"
assert np.all(np.diff(sched) < 0), "The noise level should fall at every step"
assert np.allclose(edm_sigmas(5, 1.0, 5.0, rho=1.0), [5, 4, 3, 2, 1]), "With rho = 1 the levels are evenly spaced"
assert abs(edm_sigmas(3)[1] - ((80 ** (1 / 7) + 0.002 ** (1 / 7)) / 2) ** 7) < 1e-9, "The middle level is halfway between the ends in sigma^(1/rho)"
x_T = np.array([-120.0, -30.0, 0.0, 50.0, 160.0])
exact = mu + (x_T - mu) * math.sqrt(s ** 2 + 0.002 ** 2) / math.sqrt(s ** 2 + 80.0 ** 2)
score_at = lambda z, level: -(z - mu) / (s ** 2 + level ** 2)
euler_err = np.abs(ode_sample(score_at, x_T, edm_sigmas(18)) - exact).max()
heun_err = np.abs(ode_sample(score_at, x_T, edm_sigmas(18), heun=True) - exact).max()
assert euler_err < 1.0, f"Euler steps should carry noise close to the exact Gaussian map (largest error {euler_err:.2f})"
assert heun_err < euler_err / 2, "Heun's correction should more than halve Euler's error on the same schedule"
assert np.abs(ode_sample(score_at, x_T, edm_sigmas(40), heun=True) - exact).max() < 0.05, "With 40 Heun steps the ODE lands on the exact Gaussian map"
guarded = lambda z, level: score_at(z, level) if level > 0 else np.full_like(z, np.nan)
assert np.all(np.isfinite(ode_sample(guarded, x_T, np.append(edm_sigmas(18), 0.0), heun=True))), "Skip Heun's correction when the next level is 0"
mix_score = lambda z, level: gmm_score(z, means, np.sqrt(np.asarray(sig) ** 2 + level ** 2), w)
samples = ode_sample(mix_score, np.random.default_rng(3).normal(size=4000) * 80.0, edm_sigmas(18), heun=True)
share = (samples > 0).mean()
assert 0.15 < share < 0.27, f"18 Heun steps of the ODE should reproduce the 80/20 split, not {1 - share:.0%}/{share:.0%}"
--- hint
In `gmm_score`, use `x[..., None]` so that each point lines up against every component, compute `log(w) - log(sigma) - 0.5 * ((x - mu) / sigma)**2`, subtract the row maximum, exponentiate and normalise. In `ode_sample`, the slope is `-s * score_at(x, s)`. A Heun step takes the Euler step to `x_next`, works out the slope there at `s_next`, and then steps from `x` again with the average slope.
:::

:::quiz
Q: Why doesn't a score need the normalising constant Z?
+ log Z doesn't depend on x, so its gradient is zero
- Z is always 1 for neural networks
- The score is only defined for Gaussians
E: The gradient of log p = −E − log Z is just −∇E, which is why score models can use any unnormalised model.

Q: Plain Langevin dynamics, started from points spread evenly, gives a 50/50 split on an 80/20 mixture of two distant clusters. Why?
+ Chains almost never cross the empty valley, so each stays in the cluster nearest its start
- The step size is too small to reach either cluster
- The score of a mixture is undefined between the clusters
E: The score inside one cluster carries no information about the other's weight. Annealing over noise levels fixes this.

Q: Data follows N(0, 1). It's observed with added noise of standard deviation 1, giving x̃ = 2. What does Tweedie's formula estimate for the clean value?
= 1 ~ 0.01
E: The noisy data follows N(0, 2), whose score at 2 is −2/2 = −1. So the estimate is 2 + 1² × (−1) = 1.

Q: What does the probability flow ODE give you that the reverse SDE doesn't?
+ A deterministic map between noise and data
- Samples from a different, sharper distribution that matches the data more closely
- Training without a noise schedule
E: Both processes have the same distribution at every time, but only the ODE pairs each data point with one noise vector. That allows exact likelihoods and fast high-order solvers.

Q: How does classifier-free guidance relate to Bayes' rule in score form?
+ Its two scores differ by an implied classifier's gradient
- It replaces the score with the logits of a separate classifier
- It removes the evidence term of Bayes' rule by sampling twice
E: Since ∇log p(x | y) = ∇log p(x) + ∇log p(y | x), the difference between the two scores is the classifier gradient that guidance scales up.
:::
