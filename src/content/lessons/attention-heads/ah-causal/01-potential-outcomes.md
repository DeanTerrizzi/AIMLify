---
id: potential-outcomes
title: Potential Outcomes
summary: The language of causal inference. Potential outcomes and the fundamental problem, average effects for everyone and for the treated (ATE, ATT, CATE), why naive comparisons mislead, why randomisation works, the assumptions observational studies need, Simpson's paradox and standardisation.
minutes: 26
xp: 100
tags: causal-inference, potential-outcomes, treatment-effects, randomisation, simpsons-paradox
added: 0.5.0
---

Most of machine learning answers **prediction** questions: given what we see, what will happen? Many of the questions that matter are **causal**: what would happen if we *did* something?

- Would this customer stay if we offered a discount?
- Does a drug lower blood pressure, or do the people who take it differ in other ways?
- Did the new ranking model increase engagement, or would those users have engaged anyway?

Historical data answers the first kind of question and can badly mislead on the second. In hospital records, patients who receive more treatment die more often, because sicker patients get more treatment. A model trained on those records learns the association perfectly and the effect not at all. This module is about telling the two apart.

## Potential outcomes

The **potential outcomes** framework, associated with Jerzy Neyman and Donald Rubin, gives every unit (a person, a user, a shop) two outcomes for a yes-or-no treatment:

- $Y_i(1)$: the outcome unit $i$ *would* have if treated;
- $Y_i(0)$: the outcome it *would* have if not treated.

The effect of the treatment on unit $i$ is $Y_i(1) - Y_i(0)$. We observe only the outcome matching the treatment the unit actually got:

$$Y_i = T_i\, Y_i(1) + (1 - T_i)\, Y_i(0)$$

This leads to the **fundamental problem of causal inference**: for each unit, one potential outcome is always missing. You can't both give a patient the drug and not give it, and nobody can observe the unit's other outcome, the *counterfactual*. Causal inference is a missing-data problem in which half of every row is missing, and usually not at random.

| Person | $Y(0)$ | $Y(1)$ | Treated? | What we see |
|---|---|---|---|---|
| Ana | 60 | 70 | yes | 70 |
| Bo | 55 | 58 | no | 55 |
| Cy | 80 | 79 | yes | 79 |
| Di | 50 | 62 | no | 50 |

## Effects worth estimating

Since individual effects are out of reach, we target averages:

- the **average treatment effect**, $\text{ATE} = E[Y(1) - Y(0)]$, over everyone;
- the **average treatment effect on the treated**, $\text{ATT} = E[Y(1) - Y(0) \mid T = 1]$, over those who actually got the treatment, which answers "did the programme help the people who took it?";
- the **average treatment effect on the controls**, $\text{ATC} = E[Y(1) - Y(0) \mid T = 0]$, which answers "would it help to extend the programme to everyone else?";
- the **conditional average treatment effect**, $\tau(x) = E[Y(1) - Y(0) \mid X = x]$, for units with features $x$. It is the basis of personalisation, and the subject of the causal machine learning lesson.

These differ whenever effects vary and treatment isn't random. If a tutoring programme attracts the students who will gain most from it, the ATT exceeds the ATE.

## Why the naive comparison fails

The obvious estimate compares the average outcomes of the treated and the untreated. Adding and subtracting $E[Y(0) \mid T=1]$, what the treated would have experienced without treatment, splits it into two parts:

$$E[Y \mid T{=}1] - E[Y \mid T{=}0] = \text{ATT} + \text{selection bias}$$

$$\text{selection bias} = E[Y(0) \mid T{=}1] - E[Y(0) \mid T{=}0]$$

The **selection bias** measures how different the two groups would have been *without* any treatment. It can have either sign and any size. If loyalty discounts go to customers who were already loyal, the discount looks wonderful. If a treatment goes to the sickest patients, it can look harmful even when it helps, as the exercise below shows.

## Why randomisation works

If a coin decides who is treated, treatment is independent of the potential outcomes, written $(Y(0), Y(1)) \perp T$. The treated and untreated groups are then alike on average in every respect, measured or not, so $E[Y(0) \mid T = 1] = E[Y(0) \mid T = 0]$. The selection bias vanishes, the ATT equals the ATE, and the simple difference in means estimates the ATE without bias.

That's why randomised controlled trials, and their product version, A/B tests, are the gold standard. The rest of this module is about what to do when you can't randomise: the treatment is unethical, impossible or too expensive to assign, or it happened in the past.

## What observational studies must assume

Without randomisation, an effect can still be estimated, but only under assumptions:

- **SUTVA** (the stable unit treatment value assumption) has two parts. *No interference*: one unit's treatment doesn't affect another's outcome. Vaccines break it, since vaccinating your neighbours protects you, and so do marketplaces and social networks. *No hidden versions*: "the treatment" means one thing. "Exercise" could mean a daily walk or marathon training, with very different effects.
- **Unconfoundedness**, also called ignorability or exchangeability: $(Y(0), Y(1)) \perp T \mid X$. Once you account for the measured covariates $X$, treatment is as good as random. Data can never confirm this. It is a claim that you have measured every common cause of treatment and outcome, and it has to be argued from knowledge of the problem. The next lesson's causal graphs are the tool for that argument.
- **Positivity**, or overlap: $0 < P(T = 1 \mid X = x) < 1$ for every $x$. Every kind of unit must have had a chance of either treatment. If no patient over 80 ever got the drug, the data say nothing about its effect on them without extrapolating.

Under these assumptions, the effect is **identified**: it can be written in terms of quantities you can estimate from data. Compare treated and untreated units *within* each group of similar units, then average over the groups. For a discrete $X$, this is **standardisation**, also called the adjustment formula:

$$\text{ATE} = \sum_x P(X{=}x) \big(\mu_1(x) - \mu_0(x)\big)$$

where $\mu_t(x) = E[Y \mid T = t, X = x]$ is the average outcome of units with treatment $t$ in group $x$.

It is worth separating three words. The **estimand** is the quantity you want, such as the ATE. The **estimator** is the recipe you apply to data, such as standardisation. The **estimate** is the number the recipe produces. Most mistakes in causal work come from choosing the wrong estimand or assuming away the gap between estimand and estimator, not from arithmetic.

## Simpson's paradox

A famous 1986 study compared two treatments for kidney stones:

| | Treatment A | Treatment B |
|---|---|---|
| Small stones | 81 of 87 succeed (93%) | 234 of 270 (87%) |
| Large stones | 192 of 263 (73%) | 55 of 80 (69%) |
| All patients | 273 of 350 (78%) | 289 of 350 (83%) |

A wins for small stones *and* for large stones, yet loses overall. The reason is that doctors gave A, the more invasive option, mostly to the harder large-stone cases. Stone size affects both the choice of treatment and the chance of success: it is a **confounder**.

Standardising by stone size answers the causal question. Of the 700 patients, 357 had small stones and 343 large ones. Applying each treatment's success rate in each group to that mix gives about 83% for A and 78% for B. A is the better treatment.

But Simpson's paradox doesn't always mean "stratify". If the grouping variable were *caused* by the treatment, for example a side effect, stratifying on it would be wrong. The data alone can't tell you which table to believe. The causal structure decides, and the next lesson shows how to read it.

:::exercise
id: causal-ate
title: Effects, selection bias and standardisation
--- prompt
In a simulation, unlike real life, you can know both potential outcomes for everyone. The tests simulate patients whose severity `x` (0, 1 or 2) lowers their health score and makes treatment more likely. The treatment helps everyone, and the more severe cases most. Write five functions with NumPy (all inputs are arrays; `t` holds 0s and 1s):

- `observed_outcome(y0, y1, t)`: the outcome we would actually see.
- `effects(y0, y1, t)`: a dict with keys `'ate'`, `'att'` and `'atc'`, computed from the potential outcomes.
- `naive_difference(y, t)`: the mean outcome of the treated minus that of the untreated.
- `selection_bias(y0, t)`: $E[Y(0) \mid T = 1] - E[Y(0) \mid T = 0]$.
- `standardised_ate(y, t, x)`: for each value of `x`, the treated-minus-untreated difference in mean outcome, weighted by the share of all units with that value.
--- starter
import numpy as np


def observed_outcome(y0, y1, t):
    return np.where(t == 1, y1, y0)


def effects(y0, y1, t):
    ate = np.mean(y1 - y0)
    return {"ate": ate, "att": ate, "atc": ate}


def naive_difference(y, t):
    return y[t == 1].mean() - y[t == 0].mean()


def selection_bias(y0, t):
    return 0.0


def standardised_ate(y, t, x):
    return naive_difference(y, t)
--- solution
import numpy as np


def observed_outcome(y0, y1, t):
    return np.where(t == 1, y1, y0)


def effects(y0, y1, t):
    effect = y1 - y0
    return {"ate": effect.mean(), "att": effect[t == 1].mean(), "atc": effect[t == 0].mean()}


def naive_difference(y, t):
    return y[t == 1].mean() - y[t == 0].mean()


def selection_bias(y0, t):
    return y0[t == 1].mean() - y0[t == 0].mean()


def standardised_ate(y, t, x):
    total = 0.0
    for value in np.unique(x):
        group = x == value
        diff = y[group & (t == 1)].mean() - y[group & (t == 0)].mean()
        total += group.mean() * diff
    return total
--- tests
import numpy as np

rng = np.random.default_rng(0)
n = 20000
x = rng.integers(0, 3, n)
y0 = 80 - 15 * x + rng.normal(0, 5, n)
y1 = y0 + 4 + 3 * x
t = (rng.random(n) < np.array([0.2, 0.5, 0.8])[x]).astype(int)

y = np.asarray(observed_outcome(y0, y1, t), dtype=float)
assert np.allclose(y, np.where(t == 1, y1, y0)), "We see y1 for treated units and y0 for the rest"

e = effects(y0, y1, t)
assert np.isclose(e["ate"], np.mean(y1 - y0)), "The ATE averages y1 - y0 over everyone"
assert np.isclose(e["att"], np.mean((y1 - y0)[t == 1])), "The ATT averages y1 - y0 over the treated only"
assert np.isclose(e["atc"], np.mean((y1 - y0)[t == 0])), "The ATC averages y1 - y0 over the untreated only"
assert e["att"] > e["ate"] > e["atc"], "Severe cases gain most and are treated most, so ATT > ATE > ATC"

naive = naive_difference(y, t)
bias = selection_bias(y0, t)
assert np.isclose(naive, e["att"] + bias), "The naive difference should equal the ATT plus the selection bias exactly"
assert naive < 0 < e["ate"], f"The treatment helps (ATE {e['ate']:.2f}), yet the naive difference ({naive:.2f}) makes it look harmful"

std = standardised_ate(y, t, x)
assert abs(std - e["ate"]) < 0.3, f"Standardising by severity should recover the ATE of {e['ate']:.2f}; got {std:.2f}"

coin = (rng.random(n) < 0.5).astype(int)
randomised = naive_difference(np.where(coin == 1, y1, y0), coin)
assert abs(randomised - e["ate"]) < 0.3, "With treatment assigned by a coin, the naive difference estimates the ATE"
--- hint
Boolean masks do most of the work: `effect[t == 1].mean()` averages over the treated. For standardisation, loop over `np.unique(x)`: within each group, take the treated-minus-untreated difference, and weight it by `group.mean()`, the share of units in the group.
:::

:::quiz
Q: What is the fundamental problem of causal inference?
+ We never see both potential outcomes for one unit
- Causal effects are always zero on average, once there's enough data
- Randomised experiments are too expensive
- Potential outcomes can't be measured in the same units
E: The counterfactual outcome is missing by definition, which makes causal inference a missing-data problem.

Q: The treated group averages 50 and the untreated group 40. Without treatment, the treated would have averaged 45. What is the ATT?
= 5
E: ATT = E[Y(1) | T=1] − E[Y(0) | T=1] = 50 − 45 = 5. The other 5 of the naive difference of 10 is selection bias: 45 − 40.

Q: Why does random assignment remove selection bias?
+ It makes treatment independent of the potential outcomes
- It makes the treatment effect the same for every person in the trial
- It removes the measurement error from the outcome that's recorded
- It guarantees samples that are large enough to be representative
E: Randomisation balances everything, measured or not, on average. Effects can still vary between people.

Q: Which situation breaks SUTVA's no-interference assumption?
+ Vaccinating some people protects their unvaccinated neighbours
- Treatment is assigned by a coin, so that one group happens to end up larger than the other
- Some patients drop out of the study
- The outcome is measured a year later
E: One unit's treatment changes another's outcome, so each unit no longer has just two potential outcomes.

Q: No patient over 80 received the treatment. Which assumption fails for that age group?
+ Positivity (overlap)
- No interference
- Consistency
- Randomisation
E: With no treated units like them, any estimate for over-80s is pure extrapolation.

Q: In the kidney-stone data, why does treatment A lose overall despite winning for both stone sizes?
+ A was given mostly to large stones, the harder cases, so stone size confounds the overall comparison
- The sample sizes were too small
- The success rates were measured differently for each treatment
- Treatment B was assigned at random
E: Standardising by stone size gives about 83% for A and 78% for B.
:::
