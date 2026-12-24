---
id: observational-methods
title: Estimating Effects from Observational Data
summary: When you can't randomise. Outcome regression, matching, propensity scores and inverse probability weighting, checking balance and overlap, doubly robust estimation, sensitivity analysis for unmeasured confounding, and emulating a target trial.
minutes: 30
xp: 110
tags: causal-inference, propensity-score, inverse-probability-weighting, doubly-robust, sensitivity-analysis
added: 0.5.0
---

Randomisation isn't always possible. You can't assign people to smoke, the decision may already have been made, or an experiment would take years. This lesson covers the standard toolkit for estimating effects from **observational data**, where treatment happened however it happened.

Every method here rests on the same assumptions as the potential outcomes lesson:

- you have measured a valid adjustment set $X$, one that satisfies the backdoor criterion;
- positivity holds;
- units don't interfere with each other.

The methods differ in *how* they use $X$. None of them can repair a missing confounder. A sophisticated estimator applied to the wrong adjustment set gives a precise wrong answer.

## Outcome regression

The most direct approach models the outcome: fit $\hat{m}_t(x) \approx E[Y \mid T = t, X = x]$, predict every unit's outcome under both treatments, and average the difference:

$$\hat{\tau} = \frac{1}{n} \sum_i \big(\hat{m}_1(x_i) - \hat{m}_0(x_i)\big)$$

This is standardisation with a model in place of group averages, and it is often called **g-computation**. It works if the outcome model is right. Its weakness is silent extrapolation: if no treated units look like some control units, the model still produces predictions for them, based on nothing. Flexible machine learning models reduce the risk of the wrong functional form. But their regularisation can bias the treatment comparison, a problem the causal machine learning lesson takes up.

## Matching

**Matching** pairs each treated unit with one or more control units that have similar covariates, and averages the outcome differences within pairs. That estimates the ATT. A **caliper** discards treated units with no control close enough. Matching is easy to explain ("we compared each patient with a similar patient who wasn't treated"), but exact matches become impossible as the number of covariates grows. In twenty dimensions, nobody is close to anybody.

## The propensity score

Rosenbaum and Rubin's key result (1983) shrinks the problem to one dimension. The **propensity score** is the probability of treatment given the covariates:

$$e(x) = P(T = 1 \mid X = x)$$

If treatment is unconfounded given $X$, it is also unconfounded given $e(X)$ alone. Units with the same propensity score are, on average, balanced on every covariate that went into it. So instead of matching on twenty covariates, you can match or stratify on a single number. The score is unknown in observational data, so it is estimated, typically with logistic regression or gradient boosting.

## Inverse probability weighting

**Inverse probability weighting (IPW)** gives each treated unit the weight $1/e(x)$ and each control unit the weight $1/(1 - e(x))$. A treated unit that was unlikely to be treated, with $e = 0.1$, stands in for the ten similar units of which only it was treated. The weighted sample forms a *pseudo-population* in which treatment no longer depends on $X$, as if it had been randomised. Then

$$\hat{\tau}_{\text{IPW}} = \frac{1}{n}\sum_i \frac{t_i\, y_i}{\hat{e}(x_i)} - \frac{1}{n}\sum_i \frac{(1 - t_i)\, y_i}{1 - \hat{e}(x_i)}$$

In practice, the **normalised** (Hájek) version is more stable: divide each group's weighted sum by the sum of its weights instead of by $n$. For the ATT, keep the treated units' weight at 1 and give the controls $e/(1 - e)$, so the controls are reweighted to resemble the treated.

## Overlap and extreme weights

Weights explode when propensity scores approach 0 or 1. A single treated unit with $e = 0.001$ gets a weight of 1,000 and can dominate the estimate. This is positivity failing in practice: some kinds of units almost never receive one of the treatments. Always plot the distribution of propensity scores in each group. The remedies all change the question slightly:

- **Trimming** drops units with scores outside a range such as $[0.05, 0.95]$, which changes the population the estimate describes.
- **Clipping** caps the weights, trading a little bias for a lot of variance.
- **Overlap weights**, proportional to $e(1 - e)$, focus the estimate on the units for whom either treatment was plausible.

A warning that surprises machine learning practitioners: a propensity model with an AUC of 0.99 is *bad news*, not a triumph. It means the treated and untreated barely overlap, so there is little basis for comparison.

## Checking balance

A randomised trial guarantees balance. Here you have to check it. For each covariate, compute the **standardised mean difference** between the groups:

$$\text{SMD} = \frac{\bar{x}_{\text{treated}} - \bar{x}_{\text{control}}}{\sqrt{(s^2_{\text{treated}} + s^2_{\text{control}})/2}}$$

Compute it before and after weighting or matching. A common rule of thumb asks for $|\text{SMD}| < 0.1$ on every covariate after adjustment. Balance on the measured covariates is necessary, but it says nothing about unmeasured ones.

## Doubly robust estimation

Outcome regression needs a correct outcome model, and IPW needs a correct propensity model. The **augmented IPW (AIPW)** estimator combines them. It starts from the outcome model's prediction and corrects it with the propensity-weighted residuals:

$$\hat{\tau}_{\text{AIPW}} = \frac{1}{n}\sum_i \big(\hat{m}_1(x_i) - \hat{m}_0(x_i) + c_i\big)$$

$$c_i = \frac{t_i\,(y_i - \hat{m}_1(x_i))}{\hat{e}(x_i)} - \frac{(1 - t_i)(y_i - \hat{m}_0(x_i))}{1 - \hat{e}(x_i)}$$

If the outcome model is right, the residuals average to zero and the correction vanishes. If the propensity model is right, the correction removes the outcome model's bias. So the estimator is consistent if **either** model is correct, which gives it its name: **doubly robust**. When both models are estimated well, it also achieves the smallest variance possible for this problem. With flexible models fitted on separate folds of the data, it becomes the "double machine learning" approach of the causal machine learning lesson. Targeted maximum likelihood estimation (TMLE) is a close relative with the same guarantees.

## How sure can you be? Sensitivity analysis

Data can't test unconfoundedness, so honest observational studies ask how wrong it would have to be to change the conclusion.

The **E-value** (VanderWeele and Ding, 2017) answers this for a risk ratio $RR > 1$:

$$E = RR + \sqrt{RR\,(RR - 1)}$$

It is the minimum strength of association, on the risk-ratio scale, that an unmeasured confounder would need with *both* the treatment and the outcome to explain away the estimate entirely. An observed risk ratio of 2 has an E-value of about 3.4: only a confounder that more than triples both the chance of treatment and the risk of the outcome could account for it. Similar tools exist for regression coefficients (omitted-variable bias plots) and matched studies (Rosenbaum bounds).

The idea is old. In 1959, Jerome Cornfield and colleagues argued that smoking causes lung cancer because any hidden factor explaining the association would have to be implausibly strongly linked to smoking. It was arguably the first sensitivity analysis.

## Emulate the trial you wish you could run

Many observational disasters came from a poorly defined comparison rather than a missing confounder. **Target trial emulation**, championed by Miguel Hernán and James Robins, starts by writing down the randomised trial you would run if you could:

- who is eligible;
- which treatment strategies are compared;
- when follow-up starts ("time zero");
- what the outcome is, and for how long it is followed.

Then you emulate each element with the observational data. This avoids self-inflicted biases such as **immortal time bias**. If patients count as "treated" only once they receive a drug, they must have survived until then, so the treated group looks healthier by construction.

The cautionary tale is hormone therapy after menopause. Large observational studies suggested it protected against heart disease. Then the Women's Health Initiative trial, in 2002, found an increased risk. Part of the gap was healthy-user bias: women who chose hormone therapy were healthier in many unmeasured ways. Part came from comparing women at different times since starting therapy. Later reanalyses that emulated the trial's design came much closer to its results.

:::exercise
id: ipw-aipw
title: Weighting and doubly robust estimation
--- prompt
Write three functions with NumPy. `y` holds outcomes, `t` 0/1 treatments and `e` propensity scores. `m1` and `m0` hold each unit's predicted outcome with and without treatment, from some outcome model.

- `ipw_ate(y, t, e)`: the normalised (Hájek) IPW estimate. In each group, take the weighted average outcome, with weights `1 / e` for the treated and `1 / (1 - e)` for the controls, and return the treated average minus the control average.
- `aipw_ate(y, t, e, m1, m0)`: the augmented IPW (doubly robust) estimate from the lesson.
- `smd(x, t, w=None)`: the standardised mean difference of covariate `x`. Use weighted group means when weights `w` are given (unweighted otherwise), and always divide by the *unweighted* pooled standard deviation `sqrt((var_treated + var_control) / 2)`, with `ddof=1`.

The tests simulate a treatment that is more likely for units with larger `x`, an outcome that curves with `x`, and a true effect of 2.
--- starter
import numpy as np


def ipw_ate(y, t, e):
    return y[t == 1].mean() - y[t == 0].mean()


def aipw_ate(y, t, e, m1, m0):
    return np.mean(m1 - m0)


def smd(x, t, w=None):
    return x[t == 1].mean() - x[t == 0].mean()
--- solution
import numpy as np


def ipw_ate(y, t, e):
    w1 = t / e
    w0 = (1 - t) / (1 - e)
    return np.sum(w1 * y) / np.sum(w1) - np.sum(w0 * y) / np.sum(w0)


def aipw_ate(y, t, e, m1, m0):
    return np.mean(m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e))


def smd(x, t, w=None):
    w = np.ones(len(x)) if w is None else np.asarray(w, dtype=float)
    mean1 = np.average(x[t == 1], weights=w[t == 1])
    mean0 = np.average(x[t == 0], weights=w[t == 0])
    pooled = np.sqrt((x[t == 1].var(ddof=1) + x[t == 0].var(ddof=1)) / 2)
    return (mean1 - mean0) / pooled
--- tests
import numpy as np

rng = np.random.default_rng(2)
n = 20000
x = rng.uniform(-2, 2, n)
e = 1 / (1 + np.exp(-(1.5 * x - 0.8)))
t = (rng.random(n) < e).astype(int)
y = 2.0 * t + 3 * x + x ** 2 + rng.normal(size=n)


def fit_arm(arm, quadratic):
    F = np.c_[np.ones(n), x, x ** 2] if quadratic else np.c_[np.ones(n), x]
    beta = np.linalg.lstsq(F[t == arm], y[t == arm], rcond=None)[0]
    return F @ beta


naive = y[t == 1].mean() - y[t == 0].mean()
assert naive > 5, "Sanity check: the naive difference is badly biased in this simulation"

est = ipw_ate(y, t, e)
assert abs(est - 2) < 0.3, f"With the true propensity scores, IPW should land near the true effect of 2; got {est:.3f} (the naive difference is {naive:.2f})"

right1, right0 = fit_arm(1, True), fit_arm(0, True)
wrong1, wrong0 = fit_arm(1, False), fit_arm(0, False)
constant = np.full(n, t.mean())

g_wrong = np.mean(wrong1 - wrong0)
assert abs(g_wrong - 2) > 0.25, "Sanity check: the straight-line outcome model is biased here"

aipw_e = aipw_ate(y, t, e, wrong1, wrong0)
assert abs(aipw_e - 2) < 0.2, f"With the right propensity scores, AIPW should fix the wrong outcome model ({g_wrong:.2f}); got {aipw_e:.3f}"
aipw_m = aipw_ate(y, t, constant, right1, right0)
assert abs(aipw_m - 2) < 0.1, f"With the right outcome model, AIPW should survive useless propensity scores; got {aipw_m:.3f}"
aipw_none = aipw_ate(y, t, constant, wrong1, wrong0)
assert abs(aipw_none - 2) > 0.25, "With both models wrong, even AIPW is biased: double robustness gives two chances, not a guarantee"

before = smd(x, t)
weights = t / e + (1 - t) / (1 - e)
after = smd(x, t, weights)
assert before > 1, f"Before weighting, x should be badly imbalanced (SMD {before:.2f})"
assert abs(after) < 0.1, f"After inverse probability weighting, the SMD should be below 0.1; got {after:.3f}"
small = smd(np.array([1.0, 2, 3, 2, 4, 6]), np.array([1, 1, 1, 0, 0, 0]))
assert abs(small + 2 / np.sqrt(2.5)) < 1e-12, "The means are 2 and 4 and the variances 1 and 4, so the SMD is -2 / sqrt(2.5)"
--- hint
`np.sum(w1 * y) / np.sum(w1)` with `w1 = t / e` is the weighted mean outcome of the treated, since controls get weight 0. For the SMD, `np.average(values, weights=...)` computes a weighted mean.
:::

:::quiz
Q: What is a propensity score?
+ The probability of receiving the treatment given the covariates
- The probability that the treatment works
- The predicted outcome under treatment
- The share of units that were treated
E: Units with the same propensity score are balanced, on average, on every covariate that went into it.

Q: A treated unit has a propensity score of 0.2. What is its inverse probability weight?
= 5
E: 1 / 0.2 = 5: it stands in for itself and four similar units that weren't treated.

Q: Your propensity model separates treated from untreated with an AUC of 0.99. What does that mean for the causal analysis?
+ The groups barely overlap, so weights will be extreme and comparisons rest on very few units
- The propensity model is excellent, so the estimate will be precise
- Unconfoundedness has been proven
- You should use the model to predict outcomes instead
E: For causal work, a propensity model's job is to balance covariates, not to predict treatment as well as possible.

Q: When is the AIPW estimator consistent?
+ When either the outcome model or the propensity model is correct
- Only when both models are correct
- Only when the treatment was randomised
- Always, whatever the models
E: That's double robustness. If both models are wrong, it can still be biased.

Q: An observational study reports a risk ratio of 3. What is its E-value?
= 5.45 ~ 0.01
E: E = 3 + √(3 × 2) ≈ 5.45. An unmeasured confounder would need risk ratios of at least 5.45 with both treatment and outcome to explain the estimate away.

Q: A study counts patients as "treated" from the day they first receive a drug, but starts everyone's follow-up at diagnosis. What bias does this create?
+ Immortal time bias: the treated must live long enough
- Selection bias: the drug was assigned at random to patients
- Collider bias: the analysis adjusts for who got the drug
- Regression to the mean: the sickest patients recover anyway
E: The treated have to survive until they receive the drug, so they look healthier. Emulating a target trial, with a clear time zero for everyone, prevents it.
:::
