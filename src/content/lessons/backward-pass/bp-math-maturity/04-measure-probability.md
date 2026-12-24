---
id: measure-probability
title: Measure-Theoretic Probability
summary: The language behind "almost surely" and "absolutely continuous". Probability spaces and random variables, densities as Radon–Nikodym derivatives and what that means for importance sampling and KL divergence, modes of convergence and the limit theorems, when you may swap limits, expectations and gradients, and conditional expectation.
minutes: 28
xp: 130
tags: probability, measure theory, importance sampling, convergence, gradient estimators, mathematical maturity
added: 0.5.0
---

Open a theory paper and you'll meet sentences such as "let $(\Omega, \mathcal{F}, \mathbb{P})$ be a probability space", "$P$ is absolutely continuous with respect to $Q$" or "the iterates converge almost surely". This is **measure-theoretic probability**. You rarely need to prove its foundations, but you do need to read it fluently, and to recognise the handful of situations where the fine print changes the answer.

## Why measure theory?

Undergraduate probability treats discrete variables with sums and continuous ones with integrals. That split breaks down quickly in ML:
- **Mixed distributions.** The output of a ReLU applied to a zero-mean Gaussian is exactly zero half the time and spread continuously otherwise. It has neither a probability mass function nor a density.
- **Distributions over functions.** A Gaussian process or the path of a diffusion process is a random *function*, and there's no uniform "volume" on a space of functions to take densities against.
- **Sets you can't measure.** You can't consistently assign a probability to every subset of $[0, 1]$. Some sets are pathological enough to break additivity, so probabilities are defined only on a suitable collection of events.
- **Conditioning on probability zero.** "Given that $X = 0.5$" for a continuous $X$ conditions on an event of probability zero. Done naively, different ways of taking the limit give different answers. This is the Borel–Kolmogorov paradox.

Measure theory handles all of these with one framework, in which sums and integrals are the same operation.

## Probability spaces and random variables

A **probability space** $(\Omega, \mathcal{F}, \mathbb{P})$ has three parts:
- a sample space $\Omega$ of outcomes;
- a **σ-algebra** $\mathcal{F}$: the events you're allowed to assign probabilities to. It contains $\Omega$ and is closed under complements and countable unions;
- a **probability measure** $\mathbb{P}$ on $\mathcal{F}$. It is **countably additive**: the probability of a countable union of disjoint events is the sum of their probabilities.

A **random variable** is a measurable function $X : \Omega \to \mathbb{R}$, meaning every question of the form "is $X$ in this interval?" is an event. Its **distribution** is $P_X(B) = \mathbb{P}(X \in B)$. **Expectation** is the Lebesgue integral $\mathbb{E}[X] = \int X \, d\mathbb{P}$, which is a sum for discrete variables, an ordinary integral for continuous ones, and handles mixtures without special cases. Statements "almost surely" (a.s.) hold except on an event of probability zero.

## Densities are Radon–Nikodym derivatives

$P$ is **absolutely continuous** with respect to $Q$, written $P \ll Q$, if every event with $Q$-probability zero also has $P$-probability zero. The **Radon–Nikodym theorem** says that then $P$ has a density with respect to $Q$: a function $\tfrac{dP}{dQ}$ with $P(A) = \int_A \tfrac{dP}{dQ}\, dQ$. An ordinary density is the special case where $Q$ is length or volume; a probability mass function is the case where $Q$ counts points.

This matters in practice. **Importance sampling** rewrites an expectation under $P$ as one under a proposal $Q$:

$$\mathbb{E}_P[f(X)] = \mathbb{E}_Q\!\left[f(X)\,\frac{dP}{dQ}(X)\right]$$

It's valid only if $P \ll Q$: the proposal must put probability wherever the target does. Even then, if $Q$ has lighter tails than $P$, the weights can have *infinite variance*. The **effective sample size** $(\sum_i w_i)^2 / \sum_i w_i^2$ exposes this. Off-policy reinforcement learning has the same requirement: the behaviour policy must cover the actions of the policy you're evaluating.

Two more consequences:
- **KL divergence** $\mathrm{KL}(P \,\|\, Q) = \mathbb{E}_P[\log \tfrac{dP}{dQ}]$ is *infinite* unless $P \ll Q$. Real images and a generator's outputs typically lie on thin, non-overlapping sets, so the KL divergence between them is infinite and the Jensen–Shannon divergence is stuck at $\log 2$, giving no useful gradient. Arjovsky and others (2017) used this to motivate the Wasserstein GAN.
- **Change of variables.** If $y = g(x)$ for an invertible, differentiable $g$, densities transform with the Jacobian: $p_Y(y) = p_X(x)\,|\det \partial g/\partial x|^{-1}$. Normalising flows are built on this.

## Modes of convergence

A sequence of random variables $X_n$ can converge to $X$ in several non-equivalent senses:
- **Almost surely**: $\mathbb{P}(X_n \to X) = 1$.
- **In probability**: $\mathbb{P}(|X_n - X| > \varepsilon) \to 0$ for every $\varepsilon > 0$.
- **In mean square**: $\mathbb{E}[(X_n - X)^2] \to 0$.
- **In distribution**: the CDFs converge at every point where the limit's CDF is continuous.

Almost-sure and mean-square convergence each imply convergence in probability, which implies convergence in distribution. None of the reverse implications holds in general.

The great limit theorems are statements in these terms. The **weak law of large numbers** says the sample mean of i.i.d. variables with finite mean converges in probability; the **strong law** upgrades this to almost surely. The **central limit theorem** says $\sqrt{n}(\bar X_n - \mu)/\sigma$ converges *in distribution* to a standard normal, which is why "mean ± 1.96 standard errors" works for large samples. SGD convergence theorems are usually stated almost surely or in expectation, and it's worth checking which.

## Swapping limits, expectations and gradients

Is $\mathbb{E}[\lim_n X_n] = \lim_n \mathbb{E}[X_n]$? Not always. Let $U$ be uniform on $[0, 1]$ and $X_n = n \cdot \mathbf{1}[U < 1/n]$. For every outcome with $U > 0$, $X_n$ is eventually $0$, so $X_n \to 0$ almost surely. But $\mathbb{E}[X_n] = n \cdot \tfrac{1}{n} = 1$ for every $n$. The mass escapes to infinity. Two theorems say when swapping is safe:
- **Monotone convergence**: if $0 \le X_1 \le X_2 \le \dots$, the swap is allowed.
- **Dominated convergence**: if $|X_n| \le Y$ for a single $Y$ with $\mathbb{E}[Y] < \infty$, the swap is allowed. In the counterexample, no such $Y$ exists.

Dominated convergence is what justifies **differentiating under the expectation**, $\nabla_\theta \mathbb{E}[f(X, \theta)] = \mathbb{E}[\nabla_\theta f(X, \theta)]$: it holds when the gradient is bounded by an integrable function. ML uses two ways to estimate the gradient of an expectation, and both rely on such a swap:
- The **score-function** (REINFORCE) estimator differentiates the density: $\nabla_\theta \mathbb{E}_{p_\theta}[f(X)] = \mathbb{E}_{p_\theta}[f(X)\, \nabla_\theta \log p_\theta(X)]$. It works even for non-differentiable $f$, such as a reward, but its variance is often large.
- The **reparameterisation** estimator writes $X = g(\theta, \varepsilon)$ with noise $\varepsilon$ that doesn't depend on $\theta$, and differentiates through $g$: $\mathbb{E}_\varepsilon[\nabla_\theta f(g(\theta, \varepsilon))]$. It needs a differentiable $f$ and usually has far lower variance. VAEs rely on it.

**Fubini's theorem** plays the same role for swapping two integrals or sums, for example an expectation over the data with one over SGD's randomness. It needs the double integral of the absolute value to be finite.

## Conditional expectation and martingales

The conditional expectation $\mathbb{E}[X \mid \mathcal{G}]$ is the best mean-square prediction of $X$ using only the information in $\mathcal{G}$. Geometrically, it's an orthogonal projection. It satisfies the **tower property** $\mathbb{E}[\mathbb{E}[X \mid \mathcal{G}]] = \mathbb{E}[X]$, which is the law of total expectation in disguise, and the law of total variance follows from it.

A **martingale** is a sequence with $\mathbb{E}[M_{t+1} \mid \text{past}] = M_t$: a fair game. The accumulated noise in SGD, $\sum_t \eta_t(g_t - \nabla f(x_t))$, is a martingale because each stochastic gradient is unbiased given the past. Martingale versions of the concentration inequalities in the next lesson, such as Azuma–Hoeffding, are how SGD's high-probability guarantees are proved.

:::exercise
id: measure-probability
title: Importance weights, gradient estimators and convergence
--- prompt
Implement the following:

- `importance_estimate(f, p_pdf, q_pdf, xs)` estimates $\mathbb{E}_P[f]$ from samples `xs` drawn from $Q$: the mean of $f(x)\,p(x)/q(x)$.
- `effective_sample_size(w)` returns $(\sum_i w_i)^2 / \sum_i w_i^2$ for an array of weights.
- `kl_discrete(p, q)` returns $\sum_i p_i \log(p_i/q_i)$ in nats. Terms with $p_i = 0$ contribute zero, and the answer is `float('inf')` if some $p_i > 0$ has $q_i = 0$.
- `score_function_samples(f, mu, eps)` returns the per-sample score-function estimates of $\frac{d}{d\mu}\mathbb{E}[f(X)]$ for $X \sim N(\mu, 1)$, using $X = \mu + \varepsilon$ for the standard normal draws `eps`. For this distribution, $\frac{d}{d\mu}\log p_\mu(x) = x - \mu$.
- `reparam_samples(df, mu, eps)` returns the per-sample reparameterisation estimates, where `df` is the derivative of $f$.
- `tail_probability(n, eps, trials, seed=0)` simulates `trials` sample means of `n` uniform draws on $[0, 1]$ (use `np.random.default_rng(seed).random((trials, n))`) and returns the fraction that differ from $0.5$ by more than `eps`.
--- starter
import math
import numpy as np

def importance_estimate(f, p_pdf, q_pdf, xs):
    return float(np.mean(f(xs)))

def effective_sample_size(w):
    return float(len(w))

def kl_discrete(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(np.sum(p * np.log(p / q)))

def score_function_samples(f, mu, eps):
    return np.zeros_like(eps)

def reparam_samples(df, mu, eps):
    return np.zeros_like(eps)

def tail_probability(n, eps, trials, seed=0):
    return 0.0
--- solution
import math
import numpy as np

def importance_estimate(f, p_pdf, q_pdf, xs):
    return float(np.mean(f(xs) * p_pdf(xs) / q_pdf(xs)))

def effective_sample_size(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w ** 2))

def kl_discrete(p, q):
    total = 0.0
    for pi, qi in zip(p, q):
        if pi == 0:
            continue
        if qi == 0:
            return float("inf")
        total += pi * math.log(pi / qi)
    return total

def score_function_samples(f, mu, eps):
    x = mu + eps
    return f(x) * (x - mu)

def reparam_samples(df, mu, eps):
    return df(mu + eps)

def tail_probability(n, eps, trials, seed=0):
    means = np.random.default_rng(seed).random((trials, n)).mean(axis=1)
    return float(np.mean(np.abs(means - 0.5) > eps))
--- tests
import math
import numpy as np
normal = lambda m, s: (lambda x: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi)))
rng = np.random.default_rng(0)
wide = rng.normal(0, 2, 200000)
est = importance_estimate(lambda x: x, normal(3, 1), normal(0, 2), wide)
assert abs(est - 3) < 0.05, f"With a wide proposal, importance sampling recovers E[X] = 3; got {est:.3f}"
w_wide = normal(3, 1)(wide) / normal(0, 2)(wide)
narrow = rng.normal(0, 0.5, 200000)
w_narrow = normal(3, 1)(narrow) / normal(0, 0.5)(narrow)
ess_wide, ess_narrow = effective_sample_size(w_wide), effective_sample_size(w_narrow)
assert abs(effective_sample_size(np.ones(50)) - 50) < 1e-9 and abs(effective_sample_size([1, 0, 0, 0]) - 1) < 1e-9, "Equal weights keep every sample; one non-zero weight leaves one"
assert abs(ess_wide / 200000 - 0.183) < 0.02, f"The wide proposal keeps about 18% of its samples, 1/E[w²] in theory; got {ess_wide / 200000:.1%}"
assert ess_narrow < 100, f"A proposal with lighter tails than the target has infinite-variance weights: the ESS collapses to {ess_narrow:.0f} of 200,000"
assert abs(kl_discrete([0.5, 0.5], [0.9, 0.1]) - 0.5108) < 1e-4, "0.5·log(0.5/0.9) + 0.5·log(0.5/0.1)"
assert abs(kl_discrete([0.5, 0.5, 0.0], [0.5, 0.25, 0.25]) - 0.5 * math.log(2)) < 1e-12, "Outcomes P never produces contribute nothing"
assert kl_discrete([0.5, 0.5], [1.0, 0.0]) == float("inf"), "P puts mass where Q has none: not absolutely continuous, infinite KL"
assert kl_discrete([1.0, 0.0], [0.5, 0.5]) == math.log(2), "The reverse direction is finite"
eps = rng.normal(size=200000)
score = score_function_samples(lambda x: x ** 2, 1.5, eps)
rep = reparam_samples(lambda x: 2 * x, 1.5, eps)
assert abs(score.mean() - 3) < 0.06 and abs(rep.mean() - 3) < 0.02, f"Both are unbiased for d/dμ E[X²] = 2μ = 3; got {score.mean():.3f} and {rep.mean():.3f}"
assert abs(rep.var() - 4) < 0.1 and abs(score.var() - 51.56) < 2, f"Variances: 4 for reparameterisation, μ⁴ + 14μ² + 15 ≈ 51.6 for the score function; got {rep.var():.2f}, {score.var():.2f}"
probs = [tail_probability(n, 0.05, 4000) for n in (10, 100, 1000)]
assert abs(probs[0] - 0.584) < 0.03 and abs(probs[1] - 0.083) < 0.015 and probs[2] == 0.0, f"P(|mean − 0.5| > 0.05) falls from about 58% to 8% to 0: convergence in probability; got {probs}"
--- hint
For the score function, the per-sample estimate is `f(x) * (x - mu)` with `x = mu + eps`. For the tail probability, take `.mean(axis=1)` of the uniform draws to get one sample mean per row.
:::

:::quiz
Q: X_n = n·1[U < 1/n] for U uniform on [0, 1]. Which statement is true?
+ X_n → 0 almost surely, but E[X_n] = 1 for every n
- X_n → 1 almost surely, because E[X_n] = 1 for every n
- E[X_n] → 0, because X_n → 0 almost surely as n grows
E: No integrable variable dominates the sequence, so dominated convergence doesn't apply and the limit and expectation can't be swapped.

Q: When is KL(P ‖ Q) finite for discrete distributions?
+ Only if Q puts positive probability on every outcome that P does
- Only if P and Q have the same support size
- Always, because probabilities are at most 1
E: That's absolute continuity, P ≪ Q. If P has mass where Q has none, the log ratio is infinite there.

Q: You estimate an expectation under N(3, 1) by importance sampling from N(0, 0.5²). What goes wrong?
+ The proposal's tails are too light, so a few huge weights dominate
- Importance sampling only works when the proposal and the target are the same
- The estimate is biased because the proposal is Gaussian
E: The weights have infinite variance. For Gaussians the weight variance is finite only if the proposal's variance exceeds half the target's. Here 0.25 < 0.5, and the effective sample size collapses.

Q: Which gradient estimator needs f to be differentiable?
+ Reparameterisation, because it differentiates through f(g(θ, ε))
- The score-function estimator, because it differentiates log p
- Neither
E: The score function only needs the density to be differentiable in θ, which is why REINFORCE works with non-differentiable rewards.

Q: The central limit theorem describes which kind of convergence?
+ Convergence in distribution
- Almost-sure convergence
- Convergence in mean square
E: The standardised sample mean's CDF converges to the standard normal CDF. The sample mean itself converges almost surely (strong law).
:::
