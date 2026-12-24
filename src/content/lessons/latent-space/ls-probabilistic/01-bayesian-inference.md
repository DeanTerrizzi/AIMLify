---
id: bayesian-inference
title: Bayesian Inference and Uncertainty
summary: Treat parameters as uncertain quantities. Priors, likelihoods and posteriors, conjugate updates, MAP as regularisation, Bayesian linear regression, and practical uncertainty for deep networks.
minutes: 24
xp: 100
tags: bayesian, uncertainty, posterior, probabilistic ml
---

Maximum likelihood gives you one best guess for the parameters. Bayesian inference gives you a **distribution** over them: every setting that's consistent with the data, weighted by how plausible it is. That distribution answers questions a point estimate can't: *how sure is the model?*, *what should we try next?*, *how much would more data help?*

## Bayes' theorem for parameters

For parameters $\theta$ and data $D$:

$$\underbrace{p(\theta \mid D)}_{\text{posterior}} = \frac{\overbrace{p(D \mid \theta)}^{\text{likelihood}}\;\overbrace{p(\theta)}^{\text{prior}}}{\underbrace{p(D)}_{\text{evidence}}}.$$

The **prior** encodes what you believe before seeing data; the **likelihood** is the same function you maximise in MLE; the **evidence** $p(D) = \int p(D \mid \theta)p(\theta)\,d\theta$ normalises it all, and is usually the hard part to compute.

:::widget bayes
{"prevalence": 0.01, "sensitivity": 0.9, "specificity": 0.95}
:::

The diagnostic-test lab above is Bayesian inference in miniature: a strong prior (a rare disease) can outweigh a fairly accurate test.

## Conjugate priors: inference by bookkeeping

Some prior–likelihood pairs keep the posterior in the same family, so updating is just arithmetic. The classic is the **Beta–Binomial**: with a $\text{Beta}(\alpha, \beta)$ prior on a success rate and $k$ successes in $n$ trials, the posterior is $\text{Beta}(\alpha + k, \beta + n - k)$.

Say a new button's click-through rate has prior $\text{Beta}(2, 2)$ (weakly centred on 0.5), and 7 of 20 users click. The posterior is $\text{Beta}(9, 15)$ with mean $9/24 = 0.375$. The MLE is $7/20 = 0.35$; the prior has pulled the estimate slightly towards 0.5, which is exactly what you want with only 20 observations. Other conjugate pairs: Gamma–Poisson for counts and Normal–Normal for means with known variance.

## MAP estimation is regularisation

The **maximum a posteriori** (MAP) estimate maximises $\log p(D \mid \theta) + \log p(\theta)$, which is the log-likelihood plus a penalty:

- A Gaussian prior $\theta \sim \mathcal N(0, \tau^2 I)$ adds $-\lVert\theta\rVert^2/(2\tau^2)$: **L2 regularisation** (ridge, weight decay).
- A Laplace prior adds $-\lVert\theta\rVert_1/b$: **L1 regularisation** (lasso).

So every regularised model you've trained was implicitly Bayesian, but MAP still throws away the uncertainty. The full posterior keeps it.

## Bayesian linear regression

With prior $w \sim \mathcal N(0, \tau^2 I)$ and Gaussian noise of variance $\sigma^2$, the posterior over weights is Gaussian, in closed form:

$$\Sigma_N = \Big(\frac{1}{\tau^2} I + \frac{1}{\sigma^2} X^\top X\Big)^{-1}, \qquad \mu_N = \frac{1}{\sigma^2}\,\Sigma_N X^\top y.$$

The posterior mean is the ridge solution with $\lambda = \sigma^2/\tau^2$. The **posterior predictive** at a new input $x_*$ has mean $x_*^\top \mu_N$ and variance

$$x_*^\top \Sigma_N x_* + \sigma^2,$$

the first term being the model's uncertainty about the weights, the second the noise in the data.

## Two kinds of uncertainty

- **Epistemic** uncertainty comes from not knowing the parameters. It's large far from the training data and shrinks as data grows. The term $x_*^\top \Sigma_N x_*$ is epistemic.
- **Aleatoric** uncertainty is noise in the world itself, like $\sigma^2$. More data won't remove it.

The distinction drives decisions: high epistemic uncertainty says "collect data here" (active learning) or "don't trust this prediction" (out-of-distribution inputs); high aleatoric uncertainty says the target is just noisy.

## Uncertainty for deep networks

Exact posteriors over millions of weights are intractable, so practitioners approximate:

- **Deep ensembles**: train several networks from different random seeds and treat their disagreement as uncertainty. Simple, parallel and a famously strong baseline (Lakshminarayanan et al., 2017).
- **MC dropout**: keep dropout on at test time and average many stochastic forward passes (Gal and Ghahramani, 2016).
- **Laplace approximation**: fit a Gaussian around the trained weights using the curvature of the loss, often only for the last layer.

:::callout tip Where Bayesian methods pay off
Small data, expensive experiments (Bayesian optimisation, lesson 3), active learning, A/B tests with sequential decisions, and any setting where a calibrated "I don't know" is worth more than a confident guess.
:::

:::exercise
id: bayes-linear-regression
title: Bayesian linear regression
--- prompt
Write `blr_posterior(X, y, sigma2, tau2)` returning the posterior mean `mu` and covariance `Sigma` of the weights, using the formulas in the lesson; and `predictive(x_star, mu, Sigma, sigma2)` returning the predictive `(mean, variance)` at a single input vector `x_star`.
--- starter
import numpy as np

def blr_posterior(X, y, sigma2, tau2):
    X = np.asarray(X, dtype=float)
    return np.zeros(X.shape[1]), np.eye(X.shape[1])

def predictive(x_star, mu, Sigma, sigma2):
    return 0.0, sigma2
--- solution
import numpy as np

def blr_posterior(X, y, sigma2, tau2):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    d = X.shape[1]
    Sigma = np.linalg.inv(np.eye(d) / tau2 + X.T @ X / sigma2)
    mu = Sigma @ X.T @ y / sigma2
    return mu, Sigma

def predictive(x_star, mu, Sigma, sigma2):
    x = np.asarray(x_star, dtype=float)
    return float(x @ mu), float(x @ Sigma @ x + sigma2)
--- tests
import numpy as np
rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 30)
X = np.column_stack([np.ones(30), x])
y = 0.5 + 2.0 * x + 0.3 * rng.normal(size=30)
mu, Sigma = blr_posterior(X, y, sigma2=0.09, tau2=1.0)
ridge = np.linalg.solve(X.T @ X + 0.09 * np.eye(2), X.T @ y)
assert np.allclose(mu, ridge), "The posterior mean should equal ridge regression with lambda = sigma2 / tau2"
_, Sigma_small = blr_posterior(X[:5], y[:5], 0.09, 1.0)
assert np.trace(Sigma) < np.trace(Sigma_small), "More data should shrink the posterior covariance"
m_near, v_near = predictive([1, 0.0], mu, Sigma, 0.09)
m_far, v_far = predictive([1, 5.0], mu, Sigma, 0.09)
assert abs(m_near - 0.5) < 0.2, "The predictive mean near x = 0 should be close to the intercept 0.5"
assert v_far - 0.09 > 10 * (v_near - 0.09), "Epistemic uncertainty (variance minus noise) grows far from the training data"
assert v_near > 0.09, "Predictive variance always includes the noise variance"
mu_wide, _ = blr_posterior(X, y, sigma2=0.09, tau2=4.0)
assert np.allclose(mu_wide, np.linalg.solve(X.T @ X + 0.09 / 4 * np.eye(2), X.T @ y)), "A wider prior (larger tau2) means a smaller lambda: sigma2 / tau2"
--- hint
`Sigma = np.linalg.inv(np.eye(d) / tau2 + X.T @ X / sigma2)` and `mu = Sigma @ X.T @ y / sigma2`. The predictive variance is `x @ Sigma @ x + sigma2`.
:::

:::quiz
Q: With a Beta(1, 1) prior, you observe 3 successes and 1 failure. What is the posterior mean of the success rate?
= 2/3
E: The posterior is Beta(4, 2), whose mean is 4/(4 + 2).

Q: MAP estimation with a Gaussian prior on the weights is equivalent to…
+ L2 regularisation (ridge or weight decay)
- L1 regularisation
- Maximum likelihood with no penalty
E: The log of a Gaussian prior is a squared-norm penalty.

Q: Which uncertainty shrinks as you collect more data near a test input?
+ Epistemic uncertainty
- Aleatoric uncertainty
- Neither
E: Epistemic uncertainty is about the model's parameters; aleatoric uncertainty is noise in the data itself.

Q: Which is a simple, strong baseline for uncertainty estimates in deep learning?
+ Deep ensembles: train several networks from different seeds and measure their disagreement
- Using the softmax probability of a single network as-is
- Training one network for longer
E: Single-network softmax scores are often overconfident, especially out of distribution.
:::
