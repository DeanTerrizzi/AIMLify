---
id: splines-gams
title: Splines and Generalised Additive Models
summary: Flexible curves that stay well behaved. Piecewise polynomials, cubic and natural splines, smoothing splines, and GAMs, models that are flexible and still readable.
minutes: 24
xp: 90
tags: statistical learning, splines, smoothing, gam, interpretability
added: 0.5.0
---

Linear models are easy to fit and to explain, but real relationships bend. House prices rise with size and then level off; risk is high for the very young and the very old. You could add polynomial terms, but high-degree polynomials behave badly: each coefficient affects the curve *everywhere*, so fitting a bump in one place makes the curve wiggle somewhere else, and it swings wildly near the edges of the data. **Splines** fix this by building the curve from local pieces.

## Piecewise polynomials and knots

Split the range of $x$ at points called **knots**, $\xi_1 < \dots < \xi_K$, and fit a separate cubic on each piece. Unconstrained, the pieces won't meet. A **cubic spline** requires the curve, its slope and its curvature to match at every knot: it's continuous, with continuous first and second derivatives. The joins are invisible to the eye.

A neat way to build one is the **truncated-power basis**:

$$1,\; x,\; x^2,\; x^3,\; (x - \xi_1)_+^3,\; \dots,\; (x - \xi_K)_+^3$$

Here $(u)_+ = \max(0, u)$, and $\xi_1, \dots, \xi_K$ are the knots. Each term $(x - \xi_k)_+^3$ is zero to the left of its knot and switches on smoothly to the right of it, adding a new cubic "correction" with zero value, slope and curvature at the knot. Fit by ordinary least squares on these $K + 4$ columns: a spline is just **linear regression on clever features**. In practice libraries use the equivalent **B-spline** basis, whose functions are local bumps, because it's numerically much better behaved.

## Natural splines: calm at the edges

Cubic pieces near the boundaries have little data to pin them down, so they flail, and beyond the data they shoot off. A **natural cubic spline** adds the constraint that the curve is **linear beyond the boundary knots**. That frees up four degrees of freedom (a natural spline with $K$ knots has $K$ basis functions) and gives much saner behaviour at and past the edges. It's the sensible default for regression splines.

**Choosing knots**: put them at quantiles of $x$, so each piece gets similar amounts of data, and choose *how many*, the degrees of freedom, by cross-validation. Where knots go matters far less than how many there are.

:::widget splines
:::

## Smoothing splines: let a penalty choose

Instead of choosing knots, put a knot at every data point and control wiggliness with a **roughness penalty**:

$$\min_f\ \sum_{i=1}^n \big(y_i - f(x_i)\big)^2 + \lambda \int f''(t)^2\, dt.$$

The penalty charges for curvature. Remarkably, the solution is always a natural cubic spline with knots at the data points. $\lambda$ does the tuning:

- $\lambda \to 0$: the curve threads through every point.
- $\lambda \to \infty$: any curvature costs infinitely much, so $f'' = 0$ and you get the least-squares straight line.

In between, the **effective degrees of freedom**, the trace of the smoother matrix just as for ridge, give an interpretable dial. Choose $\lambda$ by cross-validation; for linear smoothers, leave-one-out CV even has a closed form.

**Local regression** (LOESS) is the other classic smoother: at each target point, fit a weighted straight line or quadratic to the nearby data. It's handy for exploratory plots.

## Generalised additive models (GAMs)

Splines handle one feature. A **GAM** handles many by adding up a smooth function of each:

$$g\big(\mathbb{E}[y \mid \mathbf{x}]\big) = \beta_0 + f_1(x_1) + f_2(x_2) + \dots + f_p(x_p).$$

Here $g$ is a link function as in a GLM (identity, logit, log), and each $f_j$ is a spline. GAMs are fitted by *backfitting* (cycle through the features, smoothing each feature's partial residuals) or, in modern software, as one big penalised regression.

Why GAMs matter:

- **Readable**: each $f_j$ is a curve you can plot and sanity-check. "Risk rises steeply after age 65" is visible at a glance.
- **Flexible**: no need to guess the shape of each effect.
- **Controllable**: you can force monotone or linear effects where domain knowledge demands it, and add selected pairwise interactions.

That's why GAMs remain a favourite in credit scoring, insurance pricing and medicine, where models must be explained and checked. **Explainable boosting machines** are GAMs fitted by gradient boosting on one feature at a time. They often come close to black-box accuracy on tabular data while staying readable.

The price is that interactions must be added deliberately: a pure GAM can't discover that an effect of $x_1$ depends on $x_2$.

:::callout interview Polynomial terms or splines?
Splines, almost always. A degree-10 polynomial is global, so one region's data moves the fit everywhere, and it explodes near the edges. A natural spline with the same degrees of freedom is local, stable at the boundaries and well conditioned. Choose the degrees of freedom or the smoothing penalty by cross-validation.
:::

:::exercise
id: stat-splines
title: A cubic spline from the truncated-power basis
--- prompt
Write `spline_basis(x, knots)`, returning the cubic truncated-power basis as an n × (K + 4) array with columns 1, x, x², x³, (x − ξ₁)³₊, …, (x − ξ_K)³₊.

Then write `fit_spline(x, y, knots)`, which fits the spline by least squares and returns a function `f` that evaluates the fitted curve at new points.
--- starter
import numpy as np

def spline_basis(x, knots):
    x = np.asarray(x, dtype=float)
    return np.column_stack([np.ones_like(x), x, x ** 2, x ** 3])


def fit_spline(x, y, knots):
    B = spline_basis(x, knots)
    coef, *_ = np.linalg.lstsq(B, y, rcond=None)
    return lambda t: spline_basis(t, knots) @ coef
--- solution
import numpy as np

def spline_basis(x, knots):
    x = np.asarray(x, dtype=float)
    cols = [np.ones_like(x), x, x ** 2, x ** 3]
    cols += [np.maximum(0.0, x - k) ** 3 for k in knots]
    return np.column_stack(cols)


def fit_spline(x, y, knots):
    B = spline_basis(x, knots)
    coef, *_ = np.linalg.lstsq(B, y, rcond=None)
    return lambda t: spline_basis(t, knots) @ coef
--- tests
import numpy as np
knots = [0.25, 0.5, 0.75]
B = spline_basis(np.array([0.0, 0.6, 1.0]), knots)
assert B.shape == (3, 7), "One column per knot, plus four for the cubic"
assert np.isclose(B[1, 4], 0.35 ** 3) and B[1, 6] == 0, "Each knot column is (x − ξ)³ to the right of its knot and 0 to the left"
rng = np.random.default_rng(3)
x = np.sort(rng.uniform(0, 1, 300))
truth = lambda t: np.sin(2 * np.pi * t) + 0.3 * np.cos(5 * np.pi * t)
y = truth(x) + rng.normal(0, 0.1, size=300)
f = fit_spline(x, y, np.linspace(0.1, 0.9, 9))
grid = np.linspace(0.02, 0.98, 200)
err = np.sqrt(np.mean((f(grid) - truth(grid)) ** 2))
assert err < 0.08, f"The spline should track the curve closely (error {err:.3f})"
h = 1e-5
for k in (0.3, 0.5, 0.7):
    a, b, c = f(np.array([k - 3 * h, k - 2 * h, k - h]))
    d, e, g = f(np.array([k + h, k + 2 * h, k + 3 * h]))
    left = (a - 2 * b + c) / h ** 2
    right = (d - 2 * e + g) / h ** 2
    assert abs(left - right) < 0.5 + 0.05 * abs(left), "The curvature should match on both sides of a knot"
assert np.allclose(B[1, :4], [1, 0.6, 0.36, 0.216]), "The first four columns are 1, x, x² and x³"
--- hint
Build a list of columns: `np.ones_like(x)`, `x`, `x ** 2`, `x ** 3`, then `np.maximum(0.0, x - k) ** 3` for each knot, and `np.column_stack` them.
:::

:::quiz
Q: A cubic regression spline with 5 interior knots is written in the truncated-power basis. How many basis functions are there, counting the constant?
= 9
E: Four for the cubic (1, x, x², x³) plus one per knot.

Q: What makes a natural cubic spline "natural"?
+ It is forced to be linear beyond the boundary knots
- Its knots are placed at the data points
- It uses natural logarithms
- It has no knots
E: Linear tails tame the wild behaviour of cubics near and beyond the edges of the data.

Q: In a smoothing spline, what does the fit become as λ → ∞?
+ The least-squares straight line
- A horizontal line at the mean of y
- A curve through every data point
- A cubic polynomial
E: Any curvature costs infinitely much, so f'' = 0 everywhere: a straight line, fitted by least squares.

Q: Why are GAMs popular in regulated settings such as credit scoring?
+ Each feature's effect is a curve you can plot and check on its own
- They are always more accurate than boosted trees
- They need no training data
- They can't overfit
E: The prediction is a sum of per-feature curves, so every effect can be seen and sanity-checked.
:::
