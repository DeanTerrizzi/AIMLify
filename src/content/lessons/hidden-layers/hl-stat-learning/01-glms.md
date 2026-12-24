---
id: glms
title: Generalised Linear Models
summary: One framework behind linear, logistic and Poisson regression. Link functions, the exponential family, fitting by IRLS, deviance, offsets and overdispersion.
minutes: 24
xp: 90
tags: statistical learning, glm, poisson regression, logistic regression, irls
added: 0.5.0
---

Linear regression assumes the target is a number that can be anything, with Gaussian noise of constant size. Plenty of targets aren't like that:

- **Counts**: claims per policy, bugs per release, visits per day. They can't be negative, and their spread grows with their mean.
- **Yes/no outcomes**: churned or not, clicked or not.
- **Positive, skewed amounts**: claim sizes, delivery times, time spent on a page.

**Generalised linear models (GLMs)** keep the part of linear regression that works, a linear combination of features, and change the rest to suit the target.

## The three parts of a GLM

1. **A distribution for the target** from the *exponential family*: Gaussian for real numbers, Bernoulli or binomial for yes/no, Poisson for counts, gamma for positive skewed amounts.
2. **A linear predictor**, exactly as before: $\eta = \mathbf{x}^\top \boldsymbol\beta$.
3. **A link function** $g$ connecting the two: $g(\mu) = \eta$, where $\mu = \mathbb{E}[y \mid \mathbf{x}]$.

The link maps the target's natural range onto the whole real line, where a linear predictor lives:

| Target | Distribution | Usual link | Mean |
|---|---|---|---|
| Real number | Gaussian | identity: $\mu = \eta$ | anything |
| Yes/no | Bernoulli | logit: $\log\frac{\mu}{1-\mu} = \eta$ | between 0 and 1 |
| Count | Poisson | log: $\log \mu = \eta$ | positive |
| Positive amount | gamma | log (or inverse) | positive |

So **linear regression and logistic regression are both GLMs**. You already know two members of the family.

:::callout key The exponential family
A distribution belongs to the exponential family if its density can be written as $p(y \mid \theta) = h(y)\exp\big(\theta\, y - A(\theta)\big)$ (with a scale parameter in some cases). Here $\theta$ is the *natural parameter* and $A$ the *log-partition function*. Its derivatives give the moments: $A'(\theta) = \mu$ and $A''(\theta) = \operatorname{Var}(y)$, up to the scale parameter. The link with $g(\mu) = \theta$ is called **canonical**: identity for Gaussian, logit for Bernoulli, log for Poisson. Canonical links make the maths especially tidy.
:::

## Poisson regression

For counts, model $\log \mu = \mathbf{x}^\top\boldsymbol\beta$, so $\mu = e^{\mathbf{x}^\top\boldsymbol\beta}$. Because of the log, effects **multiply**. If a feature's coefficient is $\beta_j$, raising that feature by one multiplies the expected count by $e^{\beta_j}$, the **rate ratio**. A coefficient of 0.3 means about 35% more events per extra unit, since $e^{0.3} \approx 1.35$.

**Exposure and offsets.** Counts often come from different amounts of exposure: one store was open 300 days and another 120, or one policy ran 2 years and another 6 months. Model the *rate* by adding $\log(\text{exposure})$ to the linear predictor with its coefficient fixed at 1:

$$\log \mu_i = \log t_i + \mathbf{x}_i^\top\boldsymbol\beta \quad\Longleftrightarrow\quad \frac{\mu_i}{t_i} = e^{\mathbf{x}_i^\top\boldsymbol\beta}.$$

That fixed term is called an **offset**.

## Fitting: Newton's method, also known as IRLS

GLMs are fitted by maximum likelihood. For Poisson regression the log-likelihood (dropping constants) is

$$\ell(\boldsymbol\beta) = \sum_i \big( y_i\, \mathbf{x}_i^\top\boldsymbol\beta - e^{\mathbf{x}_i^\top\boldsymbol\beta} \big),$$

with gradient $\nabla \ell = X^\top(\mathbf{y} - \boldsymbol\mu)$ and Hessian $-X^\top W X$, where $W = \operatorname{diag}(\mu_i)$. There's no closed-form solution, but Newton's method converges in a handful of steps:

$$\boldsymbol\beta \leftarrow \boldsymbol\beta + (X^\top W X)^{-1} X^\top (\mathbf{y} - \boldsymbol\mu).$$

Each step is a *weighted least-squares* problem, with weights that change as $\boldsymbol\mu$ changes. Hence the classic name, **iteratively reweighted least squares (IRLS)**. It's what `statsmodels` and R's `glm` run under the hood. At the solution, $X^\top(\mathbf{y} - \boldsymbol\mu) = \mathbf{0}$: the residuals are uncorrelated with every feature, just as in ordinary least squares.

:::reveal Going deeper: why each Newton step is weighted least squares
Rewrite the Newton step as $\boldsymbol\beta_{\text{new}} = (X^\top W X)^{-1} X^\top W \mathbf{z}$ with the *working response* $\mathbf{z} = X\boldsymbol\beta + W^{-1}(\mathbf{y} - \boldsymbol\mu)$. That is exactly the weighted least-squares solution for regressing $\mathbf{z}$ on $X$ with weights $W$. For a general GLM the weights are $w_i = 1 / \big(\operatorname{Var}(y_i)\, g'(\mu_i)^2\big)$; with a canonical link they simplify to the variance itself, $\mu_i$ for Poisson and $\mu_i(1-\mu_i)$ for logistic regression. The inverse of $X^\top W X$ at convergence also gives the standard errors of the coefficients.
:::

## Deviance: the GLM version of the residual sum of squares

The **deviance** compares your model with a *saturated* model that fits every point perfectly:

$$D = 2\,\big(\ell_{\text{saturated}} - \ell_{\text{model}}\big).$$

For the Gaussian it's the residual sum of squares (divided by $\sigma^2$). For Poisson it's $D = 2\sum_i \big[y_i \log(y_i/\mu_i) - (y_i - \mu_i)\big]$, taking $y \log y = 0$ when $y = 0$. Differences in deviance between nested models give **likelihood-ratio tests**: under the smaller model, the drop in deviance from adding $k$ parameters is roughly $\chi^2_k$.

## Overdispersion

The Poisson distribution has variance equal to its mean. Real counts are often more variable than that, because of unmeasured differences between units, or events that come in clusters. This is **overdispersion**. The coefficients are usually still sensible, but the standard errors come out too small, so effects look more certain than they are. Check by comparing the deviance (or Pearson's $\chi^2$) with the residual degrees of freedom: a ratio well above 1 is a warning. Remedies:

- **Quasi-Poisson**: keep the coefficients and inflate the standard errors by the estimated dispersion.
- **Negative binomial regression**: a count model with variance $\mu + \mu^2/k$.
- **Zero-inflated models**, when there are many more zeros than a Poisson allows, such as customers who never buy anything.

:::callout interview Why not just regress log(y) with least squares?
Three reasons. $\log 0$ is undefined, so you end up with hacks like $\log(1+y)$. It models $\mathbb{E}[\log y]$, which isn't $\log \mathbb{E}[y]$, so predictions back on the original scale are biased low. And it ignores how the variance depends on the mean. A Poisson or gamma GLM with a log link models $\log \mathbb{E}[y]$ directly, handles zeros and weights each point properly.
:::

:::exercise
id: stat-poisson
title: Poisson regression by IRLS
--- prompt
Write `fit_poisson(X, y, offset=None, iters=25)` to fit a Poisson regression with a log link by Newton's method (IRLS) and return the coefficient vector. `X` already holds a column of ones for the intercept, as its first column. `offset` is an optional array added to the linear predictor, so that `mu = exp(offset + X @ beta)`; pass `np.log(exposure)` to model rates.

Also write `poisson_deviance(y, mu)`, returning 2 Σ [y log(y/μ) − (y − μ)], with y log(y/μ) taken as 0 when y = 0.
--- starter
import numpy as np

def fit_poisson(X, y, offset=None, iters=25):
    # A common shortcut: least squares on log(1 + y). It isn't maximum likelihood.
    beta, *_ = np.linalg.lstsq(X, np.log1p(y), rcond=None)
    return beta


def poisson_deviance(y, mu):
    return float(np.sum((y - mu) ** 2))
--- solution
import numpy as np

def fit_poisson(X, y, offset=None, iters=25):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float)
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(y.mean() + 1e-9) - off.mean()
    for _ in range(iters):
        mu = np.exp(off + X @ beta)
        grad = X.T @ (y - mu)
        hess = X.T @ (X * mu[:, None])
        beta = beta + np.linalg.solve(hess, grad)
    return beta


def poisson_deviance(y, mu):
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    safe = np.where(y > 0, y, 1.0)
    term = np.where(y > 0, y * np.log(safe / mu), 0.0)
    return float(2 * np.sum(term - (y - mu)))
--- tests
import numpy as np
rng = np.random.default_rng(0)
n = 6000
X = np.column_stack([np.ones(n), rng.normal(size=n), rng.binomial(1, 0.4, size=n)])
true = np.array([0.5, 0.3, -0.7])
y = rng.poisson(np.exp(X @ true))
beta = fit_poisson(X, y)
mu = np.exp(X @ beta)
assert np.allclose(X.T @ (y - mu), 0, atol=1e-6), "At the maximum-likelihood fit X^T (y − μ) is zero: use Newton steps on the Poisson log-likelihood"
assert np.allclose(beta, true, atol=0.08), f"Expected coefficients near {true}, got {np.round(beta, 3)}"
exposure = rng.uniform(0.5, 3, size=n)
y2 = rng.poisson(exposure * np.exp(X @ true))
beta2 = fit_poisson(X, y2, offset=np.log(exposure))
assert np.allclose(beta2, true, atol=0.08), "With offset = log(exposure), the coefficients should describe the rate per unit of exposure"
expected = 2 * (0.5 + 0 + (5 * np.log(5 / 4) - 1))
assert abs(poisson_deviance(np.array([0, 2, 5]), np.array([0.5, 2, 4])) - expected) < 1e-9, "Deviance: 2 Σ [y log(y/μ) − (y − μ)], with the log term 0 when y = 0"
assert poisson_deviance(y, mu) < poisson_deviance(y, np.full(n, y.mean())), "The fitted model should have lower deviance than the intercept-only model"
assert abs(poisson_deviance([1.0], [2.0]) - 2 * (1 - np.log(2))) < 1e-9, "One count of 1 where 2 was expected: 2 × (1 × ln(1/2) + 1) = 0.614"
--- hint
Start from all-zero coefficients except the intercept, set to log(mean(y)). Then repeat: `mu = np.exp(off + X @ beta)`, gradient `X.T @ (y - mu)`, Hessian `X.T @ (X * mu[:, None])`, and `beta += np.linalg.solve(hess, grad)`. For the deviance, use `np.where` so that y = 0 never reaches the log.
:::

:::quiz
Q: In a Poisson regression with a log link, a feature's coefficient is 0.693. By what factor does the expected count multiply when that feature rises by 1?
= 2 ~ 1%
E: e^0.693 ≈ 2: each extra unit doubles the expected count.

Q: Which link function does logistic regression use?
+ The logit, log(p / (1 − p))
- The identity, which leaves the mean as it is
- The log
- The inverse, 1/μ
E: Logistic regression is the GLM with a Bernoulli target and the logit link.

Q: Your counts have mean 4 and variance 15. What goes wrong with a plain Poisson model?
+ Its standard errors come out too small
- Nothing: the Poisson model handles any variance
- The coefficients are always biased towards zero
- The model can't be fitted at all
E: This is overdispersion: the Poisson assumes that the variance equals the mean. The coefficients are usually fine, but the uncertainty is understated. Use quasi-Poisson standard errors or a negative binomial model.

Q: Stores are open for different numbers of days. Why add log(days open) as an offset in a model of sales counts?
+ So the model describes the rate per day
- To make the counts larger, which reduces their noise
- Because the log link requires an offset in every model
- To remove outliers, such as very busy days
E: log μ = log(days) + xᵀβ means μ / days = exp(xᵀβ).
:::
