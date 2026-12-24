---
id: sampling-monte-carlo
title: Sampling and Monte Carlo
summary: Answer hard probability questions by simulation. Monte Carlo averages and their 1/√n error, inverse-transform and rejection sampling, and importance sampling, the engine of RL and off-policy evaluation.
minutes: 20
xp: 80
tags: probability, monte carlo, sampling, importance sampling
added: 0.5.0
---

Many quantities in machine learning are expectations that are impossible to compute exactly: the average loss over all possible data, the expected return of a policy, the probability that a model's output is toxic. **Monte Carlo** methods replace the impossible integral with a simple recipe: draw random samples and average.

## The Monte Carlo estimate

To estimate $\mathbb{E}[f(X)]$, draw $X_1, \dots, X_n$ independently and compute

$$\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^{n} f(X_i).$$

The **law of large numbers** guarantees $\hat{\mu}_n$ approaches the true value as $n$ grows, and the estimate is **unbiased**: right on average for any $n$. Every mini-batch gradient is a Monte Carlo estimate of the full gradient in exactly this sense.

## How accurate? The 1/√n law

By the central limit theorem, the error is roughly normal with standard deviation

$$\frac{\sigma}{\sqrt{n}}, \qquad \sigma^2 = \operatorname{Var}[f(X)].$$

Two consequences matter in practice:

- **Accuracy is expensive.** To halve the error you need four times as many samples; to gain one more decimal digit, a hundred times as many.
- **You can measure your own error.** Estimate $\sigma$ from the samples and report $\hat{\mu}_n \pm 2\sigma/\sqrt{n}$. Any evaluation built on sampled outputs, such as an LLM benchmark scored on 500 questions, should come with this error bar.

The classic demonstration: throw random darts at a unit square. The fraction landing inside the quarter circle estimates $\pi/4$.

:::widget monte-carlo
{}
:::

## Generating samples

Computers produce uniform random numbers between 0 and 1. Turning those into samples from other distributions is a core skill.

**Inverse-transform sampling.** If $F$ is a distribution's cumulative distribution function (CDF), then $F^{-1}(U)$ with $U$ uniform has exactly that distribution. For the exponential distribution with rate $\lambda$, $F(x) = 1 - e^{-\lambda x}$, so

$$X = -\frac{\ln(1 - U)}{\lambda}.$$

**Rejection sampling.** To sample from a density $p$ that's hard to invert, find an easy density $q$ and a constant $M$ with $p(x) \le M q(x)$ everywhere. Propose $x \sim q$ and accept it with probability $p(x) / (M q(x))$. Accepted points follow $p$ exactly, but if $M$ is large you waste most proposals, which is a serious problem in high dimensions.

## Importance sampling

Sometimes you can only sample from the *wrong* distribution. You have data collected under one policy $q$, say, but want to know how a new policy $p$ would perform. Reweight each sample:

$$\begin{aligned} \mathbb{E}_{p}[f(X)] &= \mathbb{E}_{q}\!\left[f(X)\,\frac{p(X)}{q(X)}\right] \\[0.8em] &\approx \frac{1}{n}\sum_{i=1}^{n} f(X_i)\,\frac{p(X_i)}{q(X_i)} \end{aligned}$$

Here the samples $X_i$ are drawn from $q$, and the ratios $w_i = p(X_i)/q(X_i)$ are **importance weights**. This identity powers off-policy evaluation in recommendation and reinforcement learning, and the probability ratios in PPO, the algorithm behind much of LLM fine-tuning.

The catch is **variance**. If $q$ rarely produces samples that $p$ cares about, a few samples get enormous weights and the estimate swings wildly. A common diagnostic is the **effective sample size**, $(\sum_i w_i)^2 / \sum_i w_i^2$: if it's tiny compared with $n$, don't trust the estimate. Practical fixes include clipping weights (accepting a little bias) and normalising them by their sum.

:::callout tip Beyond independent samples
When you can only evaluate a density up to a constant, as with Bayesian posteriors, **Markov chain Monte Carlo** (MCMC) builds a random walk whose long-run distribution is the one you want. You'll meet it in the Probabilistic ML module.
:::

:::exercise
id: prob-monte-carlo
title: Three Monte Carlo tools
--- prompt
Write three functions. Each takes a NumPy `Generator` called `rng` or ready-made samples.

- `estimate_pi(n, rng)`: draw `n` points uniformly in the unit square with `rng.random((n, 2))` and return 4 × the fraction with $x^2 + y^2 \le 1$.
- `sample_exponential(n, lam, rng)`: return `n` samples from the exponential distribution with rate `lam` using inverse-transform sampling on `rng.random(n)`.
- `importance_mean(f, p_pdf, q_pdf, xs)`: given samples `xs` drawn from `q`, estimate $\mathbb{E}_p[f(X)]$ with importance weights (all functions take and return NumPy arrays).
--- starter
import numpy as np

def estimate_pi(n, rng):
    return 3.0


def sample_exponential(n, lam, rng):
    return rng.random(n)


def importance_mean(f, p_pdf, q_pdf, xs):
    return float(np.mean(f(xs)))
--- solution
import numpy as np

def estimate_pi(n, rng):
    pts = rng.random((n, 2))
    inside = (pts ** 2).sum(axis=1) <= 1.0
    return 4.0 * inside.mean()


def sample_exponential(n, lam, rng):
    u = rng.random(n)
    return -np.log(1.0 - u) / lam


def importance_mean(f, p_pdf, q_pdf, xs):
    w = p_pdf(xs) / q_pdf(xs)
    return float(np.mean(f(xs) * w))
--- tests
import numpy as np
est = estimate_pi(200000, np.random.default_rng(1))
assert abs(est - np.pi) < 0.02, "With 200,000 darts the estimate should be within about 0.02 of pi"
s = sample_exponential(100000, 2.0, np.random.default_rng(2))
assert s.min() >= 0, "Exponential samples are never negative"
assert abs(s.mean() - 0.5) < 0.01, "An exponential with rate 2 has mean 1/2"
assert abs(np.median(s) - np.log(2) / 2) < 0.01, "and median ln(2)/2"
rng = np.random.default_rng(3)
xs = rng.normal(0.0, 2.0, 200000)
norm = lambda x, m, sd: np.exp(-0.5 * ((x - m) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
est = importance_mean(lambda x: x, lambda x: norm(x, 1.0, 1.0), lambda x: norm(x, 0.0, 2.0), xs)
assert abs(est - 1.0) < 0.03, "Samples from N(0, 2^2), reweighted, should estimate the mean of N(1, 1), which is 1"
--- hint
Inverse transform: `-np.log(1 - u) / lam`. Importance sampling: weights `p_pdf(xs) / q_pdf(xs)`, then the mean of `f(xs) * weights`.
:::

:::quiz
Q: A Monte Carlo estimate has standard error 0.04 with 1,000 samples. Roughly how many samples would bring it down to 0.02?
= 4000
E: The error scales like 1/√n, so halving it needs four times as many samples.

Q: Which transformation turns a uniform U into an exponential sample with rate λ?
+ −ln(1 − U) / λ
- 1 − e^(−λU)
- −λ · ln(1 − U)
- (1 − e^(−U)) / λ
E: It's the inverse of the exponential CDF F(x) = 1 − e^(−λx).

Q: In importance sampling, the weight for a sample x drawn from q, when you want expectations under p, is…
+ p(x) / q(x)
- q(x) / p(x)
- p(x) q(x)
- 1 / q(x)
E: Reweighting by p/q corrects for having sampled from the wrong distribution.

Q: Why can importance-sampling estimates be unreliable?
+ A few huge weights can dominate, so the variance explodes
- They are always biased, however many samples are drawn from q
- They need p to be normalised exactly
- They only work in one dimension
E: This happens when q rarely samples where p matters. Check the effective sample size; clipping or normalising the weights trades a little bias for much less variance.
:::
