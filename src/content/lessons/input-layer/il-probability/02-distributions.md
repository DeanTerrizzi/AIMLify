---
id: distributions
title: Random Variables and Distributions
summary: Bernoulli, binomial, Poisson, uniform, normal and their friends, and the distributions hiding inside every loss function.
minutes: 18
xp: 60
tags: probability, distributions, normal
---

A probability distribution describes how likely each value of a random variable is. Choosing the right distribution is modelling: it encodes what you believe about the noise in your data, and it decides which loss function you should minimise.

## Discrete distributions

| Distribution | Models | Probabilities | Mean | Variance |
|---|---|---|---|---|
| **Bernoulli**($p$) | One yes/no trial (a click, a fraud) | $P(1) = p$ | $p$ | $p(1-p)$ |
| **Binomial**($n, p$) | Successes in $n$ independent trials | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ |
| **Categorical** | One of $K$ classes | $P(k) = p_k$ | | |
| **Poisson**($\lambda$) | Counts of rare events in an interval | $e^{-\lambda}\lambda^k / k!$ | $\lambda$ | $\lambda$ |

A classifier's output *is* a distribution: sigmoid gives a Bernoulli, softmax gives a categorical. A language model outputs a categorical distribution over its whole vocabulary at every step.

## Continuous distributions

For continuous variables we use a **density** $p(x)$: probabilities are areas under it, $P(a \le X \le b) = \int_a^b p(x)\,dx$.

- **Uniform**$(a, b)$: every value in the interval equally likely. Used for random initialisation and simulation.
- **Normal** $\mathcal N(\mu, \sigma^2)$: the bell curve,

$$p(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right).$$

  About 68% of the mass lies within one standard deviation of the mean, 95% within two (more precisely 1.96), 99.7% within three.
- **Exponential**($\lambda$): waiting times between random events, like the gaps between requests to a server.
- **Student-t**: like the normal but with heavier tails, so outliers are more likely. A good model when your data has occasional big surprises.

:::widget distributions
:::

## Why the normal is everywhere

The **central limit theorem** says that averages of many independent effects tend to a normal distribution, whatever the individual effects look like. Measurement noise, heights and averaged test scores all come out bell-shaped. The next module explores it with a lab.

## Distributions and loss functions

Here is the connection that makes this lesson more than background. If you assume your targets are your prediction plus **normal noise**, then the most likely parameters are the ones that minimise **squared error**. If you assume a **Bernoulli** outcome, you should minimise **cross-entropy**. The loss function isn't arbitrary: it's your noise model in disguise. The next lesson derives this properly.

:::callout tip Simulate to understand
Can't remember a formula? Simulate it. `np.random.default_rng().binomial(10, 0.3, size=100_000).mean()` lands near $np = 3$. Simulation is a fast way to check your algebra in interviews and in real work.
:::

:::exercise
id: prob-simulate-binomial
title: Check the binomial formulas by simulation
--- prompt
Write `binomial_stats(n, p, trials, seed)` that simulates `trials` draws from a Binomial(n, p) distribution with NumPy's `default_rng(seed)`, and returns a tuple `(sample_mean, sample_variance)`. The tests compare your results with $np$ and $np(1-p)$.
--- starter
import numpy as np

def binomial_stats(n, p, trials=100_000, seed=0):
    return 0.0, 0.0
--- solution
import numpy as np

def binomial_stats(n, p, trials=100_000, seed=0):
    rng = np.random.default_rng(seed)
    draws = rng.binomial(n, p, size=trials)
    return float(draws.mean()), float(draws.var())
--- tests
m, v = binomial_stats(20, 0.3, trials=200_000, seed=1)
assert abs(m - 6.0) < 0.05, "The mean of Binomial(20, 0.3) is np = 6"
assert abs(v - 4.2) < 0.1, "The variance is np(1 − p) = 4.2"
m2, v2 = binomial_stats(1, 0.9, trials=200_000, seed=2)
assert abs(m2 - 0.9) < 0.01 and abs(v2 - 0.09) < 0.01, "Binomial(1, p) is a Bernoulli: mean p, variance p(1 − p)"
--- hint
`rng = np.random.default_rng(seed)`, then `rng.binomial(n, p, size=trials)`.
:::

:::quiz
Q: A user clicks an ad with probability 0.05. Out of 200 independent impressions, what is the expected number of clicks?
= 10
E: Binomial mean np = 200 × 0.05 = 10.

Q: Which distribution would you choose to model the number of server errors per minute, where errors are rare and independent?
- Normal
+ Poisson
- Uniform
- Bernoulli
E: Poisson models counts of rare, independent events in a fixed interval.

Q: Roughly what fraction of a normal distribution lies within two standard deviations of its mean?
+ About 95%
- About 68%
- About 50%
- About 99.7%
E: 68–95–99.7: one, two and three standard deviations.

Q: A model's softmax output over 10 classes is an example of which distribution?
- Poisson
+ Categorical
- Exponential
E: Softmax produces one probability per class, summing to 1: a categorical distribution.
:::
