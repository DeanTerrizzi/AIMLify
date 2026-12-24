---
id: model-selection-shrinkage
title: Model Selection and Shrinkage
summary: Why training error flatters complex models, and what to do about it. AIC, BIC, subset selection, ridge and lasso in depth, effective degrees of freedom and the one-standard-error rule.
minutes: 24
xp: 90
tags: statistical learning, model selection, aic, bic, ridge, lasso, degrees of freedom
added: 0.5.0
---

Every extra feature, polynomial term or tree split lowers the training error, whether or not it helps on new data. So training error is a biased judge of complex models. This lesson is about fairer judges, and about **shrinkage**: making models simpler without throwing features away.

## The optimism of training error

For a linear model fitted by least squares with $p$ parameters, the expected gap between error on fresh data and training error is about

$$\text{optimism} \approx \frac{2\,\sigma^2\,p}{n},$$

where $\sigma^2$ is the noise variance and $n$ the number of training points. Each parameter "buys" a little fit to noise. That suggests estimating test error by adding a penalty to the training error, and that is exactly what information criteria do.

## Information criteria

For a model with maximised log-likelihood $\hat\ell$ and $k$ estimated parameters:

$$\text{AIC} = -2\hat\ell + 2k, \qquad \text{BIC} = -2\hat\ell + k\ln n.$$

Lower is better. Both reward fit and charge for complexity, but they're built for different jobs:

- **AIC** estimates out-of-sample prediction error. It tends to pick models that predict well, even if they include a few useless terms.
- **BIC** charges $\ln n$ per parameter, which is more than AIC's 2 as soon as $n \ge 8$. It picks smaller models, and if the true model is among the candidates, BIC finds it as $n$ grows.
- **Mallows' $C_p$** is the least-squares version of AIC: training error plus $2\hat\sigma^2 p / n$.

They are cheap (one fit per model), but they rely on a likelihood and a parameter count. For anything else, such as boosted trees, neural networks or anything tuned by search, use cross-validation.

## Subset selection

With $p$ features you could try every subset: that's **best subset selection**, with $2^p$ models. It's infeasible past about 40 features. Greedy versions are cheaper:

- **Forward stepwise**: start empty and repeatedly add the feature that helps most.
- **Backward stepwise**: start full and repeatedly drop the feature that matters least.

They're easy to explain, but unstable: a small change in the data can change the chosen set completely. Worse, **p-values and confidence intervals computed after selection are invalid**. The features were picked *because* they looked significant, so their p-values are too small. It's the multiple-testing problem in disguise. If you need inference after selection, use a held-out sample or methods designed for it.

## Shrinkage: ridge and lasso, revisited

Instead of keeping or dropping features, shrink all the coefficients towards zero:

$$\hat{\boldsymbol\beta}_{\text{ridge}} = \arg\min_{\boldsymbol\beta}\ \|\mathbf{y} - X\boldsymbol\beta\|^2 + \lambda\|\boldsymbol\beta\|_2^2,$$

$$\hat{\boldsymbol\beta}_{\text{lasso}} = \arg\min_{\boldsymbol\beta}\ \tfrac12\|\mathbf{y} - X\boldsymbol\beta\|^2 + \lambda\|\boldsymbol\beta\|_1.$$

Practical rules that are easy to get wrong:

- **Standardise the features first.** The penalty depends on the size of each coefficient, which depends on the feature's units. Measure a feature in millimetres instead of metres and its coefficient shrinks 1,000-fold, so the penalty barely touches it.
- **Don't penalise the intercept.** Shifting every target by 100 shouldn't change the slopes. Centre $X$ and $\mathbf{y}$, fit without an intercept, and recover it from the means.
- **Ridge has a closed form**: $\hat{\boldsymbol\beta} = (X^\top X + \lambda I)^{-1}X^\top\mathbf{y}$ on the centred data. Adding $\lambda I$ also makes the matrix invertible when features are collinear, or when there are more features than rows.
- **The lasso sets coefficients exactly to zero.** Its constraint region, a diamond in 2-D, has corners on the axes, and the optimum often lands on one. Ridge's circle has no corners, so ridge shrinks everything but zeroes nothing.
- **Correlated features**: the lasso tends to pick one of a correlated group almost at random; ridge spreads the weight across all of them. The **elastic net** mixes both penalties to get sparsity *and* stable groups.

:::widget regularization
{"penalty": "l2"}
:::

## Effective degrees of freedom

How complex is a ridge fit? It still uses all $p$ coefficients, but shrunk ones are "worth" less than free ones. Write the centred $X$ with its singular value decomposition, with singular values $d_1, \dots, d_p$. Then

$$\text{df}(\lambda) = \operatorname{trace}\!\big(X(X^\top X + \lambda I)^{-1}X^\top\big) = \sum_{j=1}^{p} \frac{d_j^2}{d_j^2 + \lambda}.$$

At $\lambda = 0$ it equals $p$; as $\lambda \to \infty$ it falls towards 0. Directions in which the data varies a lot (large $d_j$) keep nearly a full degree of freedom; directions with little variation are shrunk hardest. The same *trace of the hat matrix* idea measures the complexity of smoothing splines, k-nearest neighbours and other linear smoothers, so you can plug it into AIC-style criteria.

:::callout key Ridge and lasso as Bayesian estimates
Ridge is the posterior mode (MAP estimate) under a Gaussian prior on each coefficient; the lasso is the posterior mode under a Laplace prior. A large $\lambda$ means a tight prior, a strong belief that coefficients are small. This view explains why the penalty works: it's prior knowledge that effects are modest, traded against the evidence in the data.
:::

## Choosing λ: cross-validation and the one-standard-error rule

Compute the cross-validated error over a grid of $\lambda$ values, on a log scale. The minimum is a noisy estimate: nearby values of $\lambda$ are statistically indistinguishable. The **one-standard-error rule** picks the *simplest* model, the largest $\lambda$, whose mean CV error is within one standard error of the minimum. You give up a sliver of estimated accuracy for a simpler, usually more stable model.

:::callout interview Ridge or lasso?
Lasso if you believe only a few features matter or you need a sparse, explainable model. Ridge if many features each contribute a little, or features are strongly correlated. Elastic net if you're unsure, or need sparsity with correlated groups. In every case, standardise the features, leave the intercept unpenalised and choose $\lambda$ by cross-validation.
:::

:::exercise
id: stat-ridge-df
title: Ridge, its degrees of freedom and the one-SE rule
--- prompt
Write three functions:

- `ridge_fit(X, y, lam)` returns `(intercept, coef)` for ridge regression with an **unpenalised** intercept. Centre the columns of `X` and centre `y`, solve (XᵀX + λI)β = Xᵀy on the centred data, and recover the intercept from the means.
- `ridge_df(X, lam)` returns the effective degrees of freedom, Σ d_j² / (d_j² + λ), where d_j are the singular values of the centred `X`.
- `one_se_rule(lams, cv_mean, cv_se)` returns the **largest** λ whose mean CV error is at most the minimum mean error plus the standard error at that minimum.
--- starter
import numpy as np

def ridge_fit(X, y, lam):
    # Penalises the intercept along with everything else
    A = np.column_stack([np.ones(len(X)), X])
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
    return w[0], w[1:]


def ridge_df(X, lam):
    return X.shape[1]


def one_se_rule(lams, cv_mean, cv_se):
    return lams[int(np.argmin(cv_mean))]
--- solution
import numpy as np

def ridge_fit(X, y, lam):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    coef = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc)
    return ym - xm @ coef, coef


def ridge_df(X, lam):
    X = np.asarray(X, dtype=float)
    d = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    return float(np.sum(d ** 2 / (d ** 2 + lam)))


def one_se_rule(lams, cv_mean, cv_se):
    lams = np.asarray(lams, dtype=float)
    cv_mean = np.asarray(cv_mean, dtype=float)
    best = int(np.argmin(cv_mean))
    ok = cv_mean <= cv_mean[best] + np.asarray(cv_se, dtype=float)[best]
    return float(lams[ok].max())
--- tests
import numpy as np
rng = np.random.default_rng(2)
X = rng.normal(size=(100, 5)) * [1, 2, 3, 4, 5] + 10
y = X @ np.array([1.0, -0.5, 0.2, 0.0, 0.1]) + 3 + rng.normal(size=100)
b0, b = ridge_fit(X, y, 0.0)
ols = np.linalg.lstsq(np.column_stack([np.ones(100), X]), y, rcond=None)[0]
assert np.allclose([b0, *b], ols, atol=1e-6), "With λ = 0, ridge should match ordinary least squares"
c0, c = ridge_fit(X, y + 100, 50.0)
d0, d = ridge_fit(X, y, 50.0)
assert np.allclose(c, d) and np.isclose(c0, d0 + 100), "Shifting y by 100 should only move the intercept: centre the data and don't penalise the intercept"
assert np.isclose(ridge_df(X, 0.0), 5), "With λ = 0 the degrees of freedom equal the number of features"
Xc = X - X.mean(axis=0)
for lam in (1.0, 100.0, 1e4):
    H = Xc @ np.linalg.solve(Xc.T @ Xc + lam * np.eye(5), Xc.T)
    assert np.isclose(ridge_df(X, lam), np.trace(H)), "Effective df is the trace of the ridge hat matrix: use the singular values of the centred X"
assert ridge_df(X, 1e4) < ridge_df(X, 1.0) < 5, "Degrees of freedom should shrink as λ grows"
lams = np.array([0.01, 0.1, 1, 10, 100])
mean = np.array([5.0, 4.0, 3.8, 4.1, 6.0])
se = np.array([0.4, 0.4, 0.4, 0.4, 0.4])
assert one_se_rule(lams, mean, se) == 10, "The one-standard-error rule picks the largest λ within one SE of the best mean"
r0, r1 = ridge_fit([[0.0], [1.0], [2.0]], [0.0, 1.0, 2.0], 2.0)
assert np.allclose([r0, *r1], [0.5, 0.5]), "Around the means, Σx² = 2 and Σxy = 2, so with λ = 2 the slope is 2 / (2 + 2) = 0.5"
--- hint
Centre with `X - X.mean(axis=0)` and `y - y.mean()`, solve with `np.linalg.solve`, and set the intercept to `y.mean() - X.mean(axis=0) @ coef`. For the singular values use `np.linalg.svd(Xc, compute_uv=False)`. For the rule, find the best index, build a boolean mask of λs within one SE, and take the largest.
:::

:::quiz
Q: A model has a maximised log-likelihood of −120 and 5 parameters. What is its AIC?
= 250
E: AIC = −2 log L + 2k = 240 + 10.

Q: With n = 1,000 observations, how much does BIC charge per parameter? (ln 1000 ≈ 6.91.)
= 6.91 ~ 1%
E: BIC's penalty is k ln n: about 6.91 per parameter here, against AIC's 2. BIC prefers smaller models.

Q: Ridge regression on 10 linearly independent features with λ = 0. What are the effective degrees of freedom?
= 10
E: Every singular value contributes d²/(d² + 0) = 1.

Q: Why standardise features before ridge or lasso?
+ The penalty depends on each coefficient's size, which depends on the feature's units
- It makes training faster
- Standardising removes outliers
- The lasso needs features between 0 and 1
E: Without standardising, a feature's penalty would change just because you changed its units.

Q: Forward stepwise selection picked 4 of 50 features, and all their p-values are below 0.01. What's wrong with reporting those p-values?
+ They ignore the search: features were chosen because they looked significant, so the p-values are too small
- Nothing: the p-values are valid
- Stepwise selection can't produce p-values
- The p-values are too large
E: Selecting and testing on the same data is multiple testing in disguise. Test on held-out data instead.
:::
