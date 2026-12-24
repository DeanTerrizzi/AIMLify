---
id: causal-ml
title: Causal Machine Learning
summary: Where machine learning meets causal inference. Heterogeneous effects and meta-learners (S, T and X), causal forests, double machine learning with cross-fitting, uplift modelling for targeting, evaluating effect models without ground truth, policy learning, causal discovery and its limits, and what language models can and can't do here.
minutes: 30
xp: 120
tags: causal-inference, heterogeneous-effects, double-machine-learning, uplift-modelling, causal-discovery
added: 0.5.0
---

The earlier lessons each estimated one number: an average effect. Machine learning helps causal inference in two big ways:

- **Heterogeneous effects:** estimating how the effect varies from unit to unit, which is what targeting and personalisation need.
- **Flexible adjustment:** controlling for many confounders without guessing the right functional form.

Machine learning's habits can also wreck a causal estimate if applied naively. Models are tuned to predict well, and regularisation and overfitting bias the comparisons that matter. This lesson is about getting the benefits without the damage.

## Heterogeneous effects

The **conditional average treatment effect** $\tau(x) = E[Y(1) - Y(0) \mid X = x]$ asks how much the treatment helps units with features $x$:

- which customers a discount would actually win back;
- which patients benefit from a drug;
- which users an ad persuades.

Under unconfoundedness, $\tau(x) = \mu_1(x) - \mu_0(x)$, the difference between the expected outcomes with and without treatment. But no unit's individual effect is ever observed, so you can't train a model on it directly. **Meta-learners** turn the problem into ordinary supervised learning in different ways.

## Meta-learners

- The **S-learner** ("single") fits one model $f(x, t)$, with the treatment as just another feature, and estimates $\hat{\tau}(x) = f(x, 1) - f(x, 0)$. With regularised models such as trees or the lasso, it can largely ignore the treatment when its effect is small next to other features. That shrinks the estimated effects towards zero.
- The **T-learner** ("two") fits separate models $\hat{\mu}_1$ on the treated and $\hat{\mu}_0$ on the controls, and takes their difference. The two models make different errors, regularised differently on different data, and their difference can show heterogeneity that isn't there, especially when one group is small.
- The **X-learner** imputes individual effects, each using the *other* group's model. For a treated unit, the imputed effect is $y - \hat{\mu}_0(x)$, and for a control unit it is $\hat{\mu}_1(x) - y$. Then it fits a model to these imputed effects in each group and blends the two using the propensity score. It does well when one group is much larger than the other.
- **R-learners and DR-learners** fit the effect to residuals, or to the doubly robust pseudo-outcomes of the observational methods lesson. They come with the strongest theoretical guarantees.

## Causal forests

**Causal forests** (Wager and Athey, 2018) adapt random forests to estimate $\tau(x)$ directly. Instead of splitting where the *outcome* differs, each tree splits where the *treatment effect* differs. The key ingredient is **honesty**: one half of the data decides the splits, and the other half estimates the effect within each leaf. Since no unit both chooses a split and is measured by it, the estimates come with valid confidence intervals, which ordinary forests can't provide. Implementations include the `grf` package in R and Microsoft's EconML in Python.

## Double machine learning

Suppose the treatment $T$ has a constant effect $\theta$, but the confounders $X$ affect both the treatment and the outcome in complicated ways. This is the *partially linear model*:

$$Y = \theta\, T + g(X) + \varepsilon, \qquad T = m(X) + \nu$$

A linear regression of $Y$ on $T$ and $X$ fails if $g$ or $m$ is nonlinear: it leaves confounding behind. Plugging a lasso or a boosted model in directly fails too, for a subtler reason: regularisation may shrink or drop confounders, and the treatment coefficient absorbs the error.

**Double machine learning** (DML), from Chernozhukov and colleagues (2018), works in three steps:

1. Predict $Y$ from $X$ with any machine learning model, and keep the residuals $\tilde{y} = y - \hat{\ell}(x)$.
2. Predict $T$ from $X$ in the same way, and keep the residuals $\tilde{t} = t - \hat{m}(x)$.
3. Regress the outcome residuals on the treatment residuals:

$$\hat{\theta} = \frac{\sum_i \tilde{t}_i\, \tilde{y}_i}{\sum_i \tilde{t}_i^{\,2}}$$

Regressing residuals on residuals is the Frisch–Waugh–Lovell theorem from linear regression, with machine learning models in place of the linear ones. What DML adds is the guarantee that it works. Two ingredients are needed:

- **Neyman orthogonality.** The residual-on-residual equation is insensitive to small errors in the two prediction models, which enter only as a *product* of errors. Machine learning models converge slowly, but their errors multiply, so $\hat{\theta}$ still converges at the usual rate and comes with valid confidence intervals.
- **Cross-fitting.** Each unit's residuals must come from models that never saw that unit. Split the data into folds, fit the models on all folds but one, predict the held-out fold, and rotate. Without it, a flexible model memorises part of the noise, and the residuals are biased.

The same recipe covers yes-or-no treatments, using the AIPW formula of the observational methods lesson, and heterogeneous effects, with the DR-learner. It is implemented in libraries such as DoubleML and EconML.

## Uplift modelling

Marketing teams call heterogeneous effect estimation **uplift modelling**. Every customer falls, roughly, into one of four groups:

- **persuadables** buy only if contacted;
- **sure things** buy either way;
- **lost causes** never buy;
- **sleeping dogs** are *less* likely to buy if contacted. A reminder can prompt a subscriber to cancel.

A traditional response model ("who is likely to buy?") targets sure things and persuadables alike, wasting money on the first group. An uplift model ranks customers by the predicted *increase* in purchase probability, and targets persuadables while leaving sleeping dogs alone. It needs training data where contact was randomised, or at least unconfounded.

## Evaluating effect models

Individual effects are never observed, so there's no test set of true values to compute an error against. Practical alternatives:

- **Sorted group effects.** On randomised data, sort units into groups by predicted effect, say quintiles. Estimate each group's actual average effect by a difference in means. A useful model shows actual effects rising across the groups.
- **Uplift and Qini curves.** Target units in order of predicted effect and plot the cumulative incremental outcome against the share targeted, compared with random targeting.
- **Policy value.** Estimate the average outcome you would get by treating according to the model, using inverse probability weighting on randomised data.
- **Semi-synthetic benchmarks.** Real covariates with simulated outcomes, where the truth is known, used in academic competitions to compare methods.

**Policy learning** goes one step further and learns a treatment rule $\pi(x)$ directly: treat when the expected benefit exceeds the cost, with doubly robust estimates of each rule's value, and under constraints such as budgets or fairness requirements.

## Causal discovery

Can the graph itself be learned from data? Partly.

- **Constraint-based** methods such as the PC algorithm run conditional independence tests to delete edges. They then orient the arrows into colliders, the one junction with a distinctive independence pattern.
- **Score-based** methods such as GES search over graphs for the best penalised fit to the data.
- **Continuous optimisation** methods such as NOTEARS (2018) turn the search into a smooth optimisation problem, with a differentiable constraint that rules out cycles.

The fundamental limit is **Markov equivalence**. The chain $A \to B \to C$, the reverse chain $A \leftarrow B \leftarrow C$ and the fork $A \leftarrow B \to C$ all imply exactly the same independence ($A \perp C \mid B$), so observational data can't tell them apart. Without further assumptions, discovery returns a class of graphs, with some arrows left unoriented. Extra assumptions can break ties, such as non-Gaussian noise (LiNGAM) or experiments on some variables. Discovery also assumes there are no hidden confounders (or uses variants such as FCI that allow them), and that the independence tests are reliable, which is hard with limited data. Some methods' success on simulated benchmarks even turned out to depend on artefacts of how the data were scaled. Treat a discovered graph as a set of hypotheses to check, not a result.

## Language models and causality

Large language models are useful causal brainstorming partners. They can draft a candidate graph from variable descriptions, suggest confounders you missed and explain identification strategies. But they reproduce causal claims from their training text rather than discovering causes from data: "causal parrots", in one paper's phrase. They can be confidently wrong, and they can't check that an identification assumption holds. Use them to widen your list of possible confounders, never to certify a graph.

## Tools

- **EconML** (Microsoft): meta-learners, DML and causal forests.
- **DoWhy**: an identify, estimate and refute workflow. Its refutation tests include replacing the treatment with a random placebo and adding a random common cause.
- **CausalML** (Uber): uplift modelling.
- **grf** (R): generalised random forests, including causal forests.

:::exercise
id: meta-learners-dml
title: A T-learner and double machine learning
--- prompt
Write two functions using scikit-learn. Use `sklearn.base.clone(model)` to get a fresh, unfitted copy of a model every time you fit one.

- `t_learner(model, X, t, y, X_new)`: fit one copy of `model` on the treated rows (`t == 1`) and another on the control rows, and return their predictions' difference on `X_new`: the estimated effect for each new row.
- `dml_plr(X, t, y, model_y, model_t, folds=2, seed=0)`: double machine learning for the partially linear model, with cross-fitting. Split the rows with `KFold(folds, shuffle=True, random_state=seed)`. For each split, fit copies of `model_y` (predicting `y` from `X`) and `model_t` (predicting `t` from `X`) on the training rows, and store the residuals on the held-out rows. Return `sum(t_res * y_res) / sum(t_res ** 2)`.
--- starter
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold


def t_learner(model, X, t, y, X_new):
    # An S-learner: one model with the treatment as a feature.
    m = clone(model).fit(np.c_[X, t], y)
    with_t = m.predict(np.c_[X_new, np.ones(len(X_new))])
    without_t = m.predict(np.c_[X_new, np.zeros(len(X_new))])
    return with_t - without_t


def dml_plr(X, t, y, model_y, model_t, folds=2, seed=0):
    y_res = y - clone(model_y).fit(X, y).predict(X)
    return np.sum(t * y_res) / np.sum(t ** 2)
--- solution
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold


def t_learner(model, X, t, y, X_new):
    m1 = clone(model).fit(X[t == 1], y[t == 1])
    m0 = clone(model).fit(X[t == 0], y[t == 0])
    return m1.predict(X_new) - m0.predict(X_new)


def dml_plr(X, t, y, model_y, model_t, folds=2, seed=0):
    y_res = np.zeros(len(y))
    t_res = np.zeros(len(t))
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(X):
        y_res[test] = y[test] - clone(model_y).fit(X[train], y[train]).predict(X[test])
        t_res[test] = t[test] - clone(model_t).fit(X[train], t[train]).predict(X[test])
    return np.sum(t_res * y_res) / np.sum(t_res ** 2)
--- tests
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(5)
n = 4000
X = rng.normal(size=(n, 3))
t = (rng.random(n) < 1 / (1 + np.exp(-X[:, 1]))).astype(int)
y = 2 * X[:, 1] + X[:, 2] + (1 + 2 * X[:, 0]) * t + rng.normal(size=n)
X_new = rng.normal(size=(500, 3))
cate = np.asarray(t_learner(LinearRegression(), X, t, y, X_new), dtype=float)
truth = 1 + 2 * X_new[:, 0]
assert cate.shape == (500,), f"Expected one effect per new row, got shape {cate.shape}"
assert cate.std() > 0.5, "The effect should vary with the first feature: fit separate models for the treated and the controls"
assert np.corrcoef(cate, truth)[0, 1] > 0.95, "The T-learner's effects should track the true effect 1 + 2·x0"

rng = np.random.default_rng(10)
n = 3000
X = rng.uniform(-2, 2, size=(n, 3))
t = np.cos(2 * X[:, 0]) + X[:, 1] ** 2 / 2 + rng.normal(size=n)
y = 1.5 * t + 2 * np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + rng.normal(size=n)

ols = np.linalg.lstsq(np.c_[np.ones(n), t, X], y, rcond=None)[0][1]
assert abs(ols - 1.5) > 0.25, "Sanity check: a linear regression can't adjust for these nonlinear confounders"
theta = dml_plr(X, t, y, GradientBoostingRegressor(random_state=0), GradientBoostingRegressor(random_state=0))
assert abs(theta - 1.5) < 0.12, f"With flexible models and cross-fitting, DML should land near the true effect of 1.5; got {theta:.3f} (linear regression: {ols:.3f})"
linear = dml_plr(X, t, y, LinearRegression(), LinearRegression())
assert abs(linear - 1.5) > 0.25, "With linear models for the nuisance functions, DML inherits linear regression's bias: the models must be flexible enough"
--- hint
In the T-learner, fit `clone(model)` on `X[t == 1], y[t == 1]` and another clone on the controls. In DML, fill two arrays of residuals fold by fold: each held-out fold gets `y - model_y.predict` and `t - model_t.predict` from models fitted on the other folds.
:::

:::quiz
Q: Why can an S-learner built on gradient-boosted trees underestimate treatment effects?
+ The trees may rarely split on the treatment
- Gradient boosting can't use binary features like this one
- It fits two separate models and subtracts the results
- It requires propensity scores, which are rarely known
E: When other features predict the outcome better, the estimated effects shrink towards zero. Regularisation treats the treatment as just another feature. T-, X- and R-learners keep it in focus.

Q: What is cross-fitting for in double machine learning?
+ Each unit's residuals come from models that never saw it
- It speeds up training, because each model is fitted to only part of the full dataset
- It selects the best machine learning model
- It replaces the need for unconfoundedness
E: Flexible models memorise part of the noise in their training data, and cross-fitting keeps that memorised noise out of the residuals.

Q: In double machine learning for the partially linear model, what is regressed on what in the final step?
+ The outcome's residuals on the treatment's residuals
- The outcome on the treatment and the confounders together
- The treatment on the outcome, with the confounders held fixed
- The confounders on the residuals
E: The residuals are what's left after predicting each from the confounders. This is the Frisch–Waugh–Lovell theorem, with machine learning models for the two predictions.

Q: In uplift modelling, who are the "sleeping dogs"?
+ Customers who become less likely to buy when contacted
- Customers who buy whether or not they're contacted
- Customers who never respond
- Customers who respond only after several contacts
E: Leaving them alone is part of what an uplift model's targeting achieves.

Q: A campaign contacts a random 1,000 customers. 6% of them buy, against 4% of a random group that wasn't contacted. How many extra purchases did the campaign cause among the 1,000?
= 20
E: (0.06 − 0.04) × 1,000 = 20 incremental purchases. A response model would credit the campaign with all 60.

Q: Why can't observational data alone tell the chain A → B → C from the fork A ← B → C?
+ Both imply exactly the same independence
- The chain has more edges than the fork has
- Forks can't be tested with statistics at all
- Discovery algorithms only work on chains of variables
E: In both, A ⊥ C given B, so they're Markov equivalent. Only colliders leave a distinctive independence pattern. Other arrows need extra assumptions or experiments to orient.
:::
