---
id: mcmc-variational
title: Approximate Inference with MCMC and Variational Methods
summary: When the posterior has no closed form. Metropolis–Hastings and Hamiltonian Monte Carlo, convergence diagnostics, variational inference and the ELBO, and the reparameterisation trick behind VAEs.
minutes: 24
xp: 100
tags: mcmc, variational inference, elbo, bayesian
---

Conjugate models are the exception. For almost any interesting model, the evidence $p(D) = \int p(D \mid \theta)p(\theta)\,d\theta$ is an intractable integral, so the posterior is known only **up to a constant**: we can evaluate $p(D \mid \theta)p(\theta)$ at any $\theta$, but not normalise it. Two families of methods handle this: **sampling** (MCMC) and **optimisation** (variational inference).

## Markov chain Monte Carlo

MCMC builds a random walk whose long-run distribution is the posterior. Run it long enough and its states are (correlated) samples, which you can average to estimate anything: means, intervals, predictions.

**Metropolis–Hastings**, the simplest version, with a symmetric proposal:

1. From the current point $\theta$, propose $\theta' = \theta + \text{step} \cdot \varepsilon$ with $\varepsilon \sim \mathcal N(0, 1)$.
2. Accept with probability $\min\!\big(1, \tilde p(\theta') / \tilde p(\theta)\big)$, where $\tilde p$ is the unnormalised posterior.
3. If accepted, move to $\theta'$; otherwise **stay** and record $\theta$ again.

The ratio is why MCMC works without the normalising constant: it cancels. Work in log space ($\log u < \log\tilde p(\theta') - \log\tilde p(\theta)$) to avoid underflow.

## Tuning and diagnostics

- **Step size**: too small and nearly every proposal is accepted but the chain crawls; too large and nearly everything is rejected. For random-walk proposals in many dimensions, theory suggests an acceptance rate around 0.23.
- **Burn-in**: discard early samples taken before the chain reaches the high-probability region.
- **Autocorrelation**: consecutive samples are correlated, so 10,000 draws might carry the information of a few hundred independent ones: the **effective sample size**.
- **Multiple chains**: start several chains from different points. The **R-hat** statistic compares variance between and within chains; values near 1 (say, below 1.01) suggest they've converged to the same distribution. Trace plots should look like stationary noise, not trends.

## Hamiltonian Monte Carlo

Random walks scale badly with dimension. **HMC** treats $-\log\tilde p$ as a potential energy, gives the parameters momentum and simulates physics using the **gradient**, so it can travel far along the posterior and still be accepted. **NUTS** (the no-U-turn sampler) tunes the trajectory length automatically. It's the default in Stan, PyMC and NumPyro, and the workhorse for Bayesian models with up to thousands of parameters.

## Variational inference

VI turns inference into optimisation. Choose a tractable family $q_\phi(\theta)$, such as independent Gaussians (**mean-field**), and make it as close as possible to the posterior. The key identity:

$$\begin{aligned} \log p(D) &= \underbrace{\mathbb E_{q}\big[\log p(D, \theta)\big] - \mathbb E_{q}\big[\log q(\theta)\big]}_{\text{ELBO}(q)} \\[0.8em] &\quad + \text{KL}\big(q(\theta)\,\Vert\,p(\theta \mid D)\big) \end{aligned}$$

Since $\log p(D)$ is fixed and KL is non-negative, maximising the **evidence lower bound** (ELBO) minimises the KL to the true posterior, and needs only the unnormalised joint.

- VI minimises the **reverse** KL, $\text{KL}(q \Vert p)$, which is **mode-seeking**: $q$ avoids putting mass where $p$ has none, so it tends to **underestimate** posterior variance and can lock onto one mode of a multimodal posterior.
- **Stochastic VI** estimates the ELBO's gradient on mini-batches, so it scales to huge datasets in a way MCMC doesn't.

## The reparameterisation trick

To differentiate $\mathbb E_{q_\phi}[f(\theta)]$ with respect to $\phi$, write the sample as a deterministic function of noise: $\theta = \mu + \sigma \odot \varepsilon$ with $\varepsilon \sim \mathcal N(0, I)$. Gradients then flow through $\mu$ and $\sigma$ with low variance. Add an **encoder network** that outputs $\mu$ and $\sigma$ for each data point (**amortised inference**) and you have the variational autoencoder from the Generative Models module.

| | MCMC | Variational inference |
|---|---|---|
| Result | Samples, exact in the limit | An approximating distribution, biased |
| Speed | Slow, hard to scale to big data | Fast, mini-batch friendly |
| Uncertainty | Faithful, given convergence | Often underestimated |
| Diagnostics | R-hat, effective sample size | ELBO curve, posterior predictive checks |

:::exercise
id: mcmc-metropolis
title: A Metropolis–Hastings sampler
--- prompt
Write `metropolis(log_p, x0, n, step, seed=0)` for a 1-D target given by an **unnormalised** log density `log_p`. Use `rng = np.random.default_rng(seed)`; at each of the `n` steps propose `x + step * rng.normal()`, accept if `np.log(rng.random()) < log_p(proposal) - log_p(x)`, and record the current point (whether or not you moved). Return `(samples, acceptance_rate)`, with `samples` a NumPy array of length `n`.
--- starter
import numpy as np

def metropolis(log_p, x0, n, step, seed=0):
    return np.full(n, float(x0)), 0.0
--- solution
import numpy as np

def metropolis(log_p, x0, n, step, seed=0):
    rng = np.random.default_rng(seed)
    x = float(x0)
    lp = log_p(x)
    samples = np.empty(n)
    accepted = 0
    for i in range(n):
        prop = x + step * rng.normal()
        lp_prop = log_p(prop)
        if np.log(rng.random()) < lp_prop - lp:
            x, lp = prop, lp_prop
            accepted += 1
        samples[i] = x
    return samples, accepted / n
--- tests
import numpy as np
log_p = lambda x: -0.5 * (x - 3) ** 2 / 4
s, acc = metropolis(log_p, x0=0.0, n=20000, step=2.5, seed=1)
s = np.asarray(s)
assert len(s) == 20000, "Record one sample per step, repeating the current point after a rejection"
assert abs(s[2000:].mean() - 3) < 0.25, "After burn-in, the sample mean should be close to the target mean of 3"
assert abs(s[2000:].std() - 2) < 0.25, "…and the sample standard deviation close to 2"
_, acc_small = metropolis(log_p, 0.0, 5000, step=0.05, seed=2)
_, acc_big = metropolis(log_p, 0.0, 5000, step=50.0, seed=3)
assert acc_small > 0.9 and acc_big < 0.15, "Tiny steps are almost always accepted; huge steps are almost always rejected"
s2, _ = metropolis(lambda x: log_p(x) + 100.0, x0=0.0, n=20000, step=2.5, seed=1)
assert np.allclose(np.asarray(s2), s), "Adding a constant to log p must change nothing: the normalising constant cancels"
assert abs(acc - np.mean(np.diff(s) != 0)) < 1e-3, "The acceptance rate is the share of steps that moved"
--- hint
Keep the current log density in a variable so you evaluate `log_p` once per step. After a rejection, append the current `x` again: repeats are how the chain spends more time in likely regions.
:::

:::quiz
Q: Why can Metropolis–Hastings sample from a posterior known only up to a constant?
+ Its ratio of two densities cancels the constant
- It estimates the constant first, from a long run of samples that it throws away
- It only works when the constant is 1
E: Only ratios of the target are ever needed.

Q: A random-walk sampler accepts 99% of its proposals. What is the most likely problem?
+ The step size is too small, so the chain explores very slowly
- The step size is too large
- The sampler has converged perfectly
E: Tiny steps are nearly always accepted but barely move.

Q: Variational inference minimises KL(q ‖ p). What does this tend to do to the approximate posterior?
+ Underestimate its variance, concentrating on a mode
- Overestimate its variance
- Match it exactly whenever the ELBO is maximised
E: Reverse KL heavily penalises q putting mass where p has little, so q stays narrow.

Q: What does the reparameterisation trick enable?
+ Low-variance gradients through random samples
- Sampling without random numbers, by a fixed formula
- Computing the evidence exactly, without any samples
E: Writing θ = μ + σε moves the randomness into ε, so gradients flow through μ and σ.
:::
