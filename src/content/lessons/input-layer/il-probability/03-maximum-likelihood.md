---
id: maximum-likelihood
title: Maximum Likelihood Estimation
summary: Choose the parameters that make your data most probable, and discover that squared error and cross-entropy both fall out of it.
minutes: 18
xp: 70
tags: statistics, mle, loss functions
---

You flip a coin 100 times and see 62 heads. What's your best guess for the probability of heads? You'd say 0.62 without thinking. **Maximum likelihood estimation (MLE)** is the principle behind that instinct, and it explains where machine learning's loss functions come from.

## The likelihood

Given a model with parameters $\theta$ and independent observations $x_1, \dots, x_n$, the **likelihood** is the probability of the data, viewed as a function of $\theta$:

$$\mathcal L(\theta) = \prod_{i=1}^{n} p(x_i \mid \theta).$$

MLE picks the $\theta$ that makes the observed data most probable. Products of many small numbers underflow, and products are awkward to differentiate, so we maximise the **log-likelihood** instead (the log is increasing, so the maximiser doesn't change):

$$\ell(\theta) = \sum_{i=1}^{n} \log p(x_i \mid \theta).$$

## The coin, done properly

For $k$ heads in $n$ flips, $\ell(p) = k\log p + (n - k)\log(1 - p)$. Setting the derivative to zero:

$$\frac{k}{p} - \frac{n - k}{1 - p} = 0 \quad\Longrightarrow\quad \hat p = \frac{k}{n}.$$

The intuitive answer is the maximum-likelihood answer.

## Squared error is MLE with Gaussian noise

Suppose $y_i = f_\theta(x_i) + \varepsilon_i$ with noise $\varepsilon_i \sim \mathcal N(0, \sigma^2)$. Then

$$\log p(y_i \mid x_i, \theta) = -\frac{\big(y_i - f_\theta(x_i)\big)^2}{2\sigma^2} + \text{const}.$$

Maximising the sum is the same as **minimising the sum of squared errors**. Least squares isn't an arbitrary choice: it's the right loss when the noise is roughly normal.

## Cross-entropy is MLE for classification

For a binary label $y \in \{0, 1\}$ and predicted probability $\hat p = \sigma(f_\theta(x))$, the Bernoulli log-likelihood is $y\log\hat p + (1 - y)\log(1 - \hat p)$. Its negative, averaged over the data, is the **binary cross-entropy** loss:

$$L = -\frac{1}{n}\sum_i \Big[y_i\log\hat p_i + (1 - y_i)\log(1 - \hat p_i)\Big].$$

For $K$ classes it becomes $-\frac{1}{n}\sum_i \log \hat p_{i, y_i}$: the average negative log-probability the model gives the true class. Training a language model minimises exactly this, over trillions of next-token predictions.

:::callout key The big picture
Pick a probability model for your data, write down the negative log-likelihood, minimise it. Squared error, cross-entropy and Poisson loss all come out of this one recipe, and so do many techniques you'll meet later.
:::

## When MLE goes wrong

MLE trusts the data completely. With little data it overfits: flip a coin three times, see three heads, and MLE says $\hat p = 1$. Adding a **prior** belief and maximising the posterior instead (MAP estimation) pulls the estimate back towards something sensible. In the Latent Space track you'll see that L2 regularisation is exactly MAP estimation with a Gaussian prior on the weights.

:::exercise
id: mle-normal
title: Maximum likelihood for a normal distribution
--- prompt
For data assumed to come from $\mathcal N(\mu, \sigma^2)$, the maximum-likelihood estimates are the sample mean and the **biased** sample variance (dividing by $n$, not $n - 1$). Write `normal_mle(x)` returning `(mu_hat, sigma2_hat)`, and `normal_log_likelihood(x, mu, sigma2)` returning the total log-likelihood $\sum_i \log p(x_i)$.
--- starter
import numpy as np

def normal_mle(x):
    return 0.0, 1.0

def normal_log_likelihood(x, mu, sigma2):
    return 0.0
--- solution
import numpy as np

def normal_mle(x):
    x = np.asarray(x, dtype=float)
    mu = x.mean()
    return float(mu), float(np.mean((x - mu) ** 2))

def normal_log_likelihood(x, mu, sigma2):
    x = np.asarray(x, dtype=float)
    return float(np.sum(-0.5 * np.log(2 * np.pi * sigma2) - (x - mu) ** 2 / (2 * sigma2)))
--- tests
import numpy as np
rng = np.random.default_rng(5)
x = rng.normal(3.0, 2.0, 5000)
mu, s2 = normal_mle(x)
assert abs(mu - x.mean()) < 1e-12, "The MLE of the mean is the sample mean"
assert abs(s2 - x.var()) < 1e-9, "The MLE of the variance divides by n (np.var's default)"
best = normal_log_likelihood(x, mu, s2)
for dm, ds in [(0.1, 0), (-0.1, 0), (0, 0.3), (0, -0.3)]:
    assert normal_log_likelihood(x, mu + dm, s2 + ds) < best, "The MLE should beat nearby parameter values"
from math import log, pi
assert abs(normal_log_likelihood([0.0], 0.0, 1.0) + 0.5 * log(2 * pi)) < 1e-12, "log N(0 | 0, 1) = −½ log 2π"
assert abs(normal_log_likelihood([0.0, 0.0], 0.0, 1.0) + log(2 * pi)) < 1e-12, "Independent points: their log-densities add up"
--- hint
The log-density of one point is −½ log(2πσ²) − (x − μ)² / (2σ²). Sum it over the data.
:::

:::quiz
Q: You observe 7 successes in 20 independent trials. What is the maximum-likelihood estimate of the success probability?
= 7/20
E: For Bernoulli data the MLE is the observed frequency k/n = 0.35.

Q: Minimising mean squared error is equivalent to maximum likelihood under which noise assumption?
+ Gaussian noise with constant variance
- Uniform noise between two limits that don't change
- No assumption at all
E: The Gaussian log-density is a negative squared error plus a constant.

Q: Why do we maximise the log-likelihood instead of the likelihood?
+ Sums are easier to work with than products
- The log-likelihood has a different maximiser
- The log turns the likelihood's minimum into a maximum
E: The log is monotonic, so the best parameters are the same, and the numbers are far better behaved. A long product of small probabilities would underflow to zero.

Q: A classifier gives the true class probability 0.25 on one example. What is that example's cross-entropy loss (natural log)?
= ln(4)
E: The loss is −ln(0.25) = ln 4 ≈ 1.386.
:::
