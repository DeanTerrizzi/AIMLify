---
id: quasi-experiments
title: Natural Experiments and Quasi-Experimental Designs
summary: Finding randomness in the world. Difference-in-differences and its modern pitfalls, synthetic control, regression discontinuity, instrumental variables and the local average treatment effect, weak instruments, and how technology companies use these designs.
minutes: 30
xp: 110
tags: causal-inference, difference-in-differences, regression-discontinuity, instrumental-variables, synthetic-control
added: 0.5.0
---

The previous lesson assumed you could measure every confounder. Often you can't. **Quasi-experimental** designs take a different route: they look for situations where something close to random assignment happened by accident:

- a policy changed in one place but not its neighbour;
- an arbitrary cutoff decided who got a benefit;
- a lottery allocated places.

These **natural experiments** let you estimate effects even when unmeasured confounders exist, in exchange for a different, design-specific assumption. The 2021 Nobel Memorial Prize in economics went to David Card, Joshua Angrist and Guido Imbens for developing and popularising this way of thinking.

## Difference-in-differences

In 1992, New Jersey raised its minimum wage, and neighbouring eastern Pennsylvania didn't. David Card and Alan Krueger surveyed fast-food restaurants in both states before and after the change. Comparing New Jersey before and after would mix the policy's effect with everything else that changed over the period. Comparing the two states afterwards would mix it with permanent differences between them. **Difference-in-differences (DiD)** subtracts one comparison from the other. With $\bar{y}_{g1}$ and $\bar{y}_{g0}$ the mean outcomes of group $g$ after and before the change, for the treated ($T$) and control ($C$) groups:

$$\hat{\tau}_{\text{DiD}} = (\bar{y}_{T1} - \bar{y}_{T0}) - (\bar{y}_{C1} - \bar{y}_{C0})$$

The control group's change estimates what would have happened to the treated group without the policy. Card and Krueger found no fall in employment in New Jersey relative to Pennsylvania, contradicting the simplest textbook prediction and starting a debate that ran for decades.

The key assumption is **parallel trends**: without the treatment, the two groups' outcomes would have moved in parallel. They don't need the same *levels*, since permanent differences cancel. But anything that hits only the treated group at the same time as the treatment, such as a local recession, ends up inside the estimate.

The same estimate comes from a regression with an interaction:

$$y = \beta_0 + \beta_1\,\text{treated} + \beta_2\,\text{post} + \tau\,(\text{treated} \times \text{post}) + \varepsilon$$

Two practical points matter a lot:

- **Event studies.** With several periods of data, plot the difference between the groups period by period, before and after the treatment. Before the treatment, the differences should be flat. Flat pre-trends make parallel trends more plausible, but they can't prove what would have happened afterwards.
- **Staggered adoption.** When units adopt the treatment at different times, the standard regression with unit and time fixed effects (*two-way fixed effects*) can go badly wrong if effects change over time. It quietly uses already-treated units as controls for later adopters, and some of its implicit weights can even be negative. Research since about 2020 (Goodman-Bacon; Callaway and Sant'Anna; Sun and Abraham; de Chaisemartin and D'Haultfœuille) shows how this happens and provides estimators that compare each cohort only with units not yet treated. Use them.

## Synthetic control

Sometimes only one unit is treated: one state, one country, one city where a product launched. There may be no single good comparison, but a *combination* of untreated units can track the treated unit closely. **Synthetic control** (Abadie and colleagues) chooses non-negative weights for the untreated units, summing to one, so that the weighted average matches the treated unit's outcomes before the treatment. After the treatment, the gap between the real unit and its synthetic twin estimates the effect.

The classic application studied California's 1988 tobacco control programme, Proposition 99. A "synthetic California", built mainly from a handful of other states, matched California's cigarette sales closely for nearly two decades before the programme. Afterwards, the real California's sales fell well below its synthetic twin's.

There is only one treated unit, so standard errors don't apply. Inference uses **placebo tests** instead: run the same method pretending each control unit was treated, and check that the real gap is unusually large compared with the placebo gaps.

## Regression discontinuity

Many decisions follow a threshold on a score: a scholarship for test scores of 80 or more, extra tutoring below a cutoff, a credit limit change at a credit score boundary. Students scoring 79.9 and 80.1 are essentially the same, except that only one group gets the scholarship. **Regression discontinuity (RD)** compares outcomes just either side of the cutoff:

- In a **sharp** design, the cutoff decides treatment completely. The effect is the jump in the outcome at the cutoff, usually estimated with separate local linear regressions on each side, within a *bandwidth* chosen by data-driven methods. High-order polynomials over the whole range are a known way to get spurious jumps.
- In a **fuzzy** design, the cutoff only changes the *probability* of treatment, and the estimate divides the jump in the outcome by the jump in treatment, exactly like the instrumental variables below.

RD estimates are **local**: they describe units near the cutoff, and may not apply far from it. The main threat is **manipulation**. If people can nudge their score over the line (retaking a test, a teacher rounding up), those just above differ from those just below. A suspicious pile-up of units just above the cutoff in the histogram of scores is the warning sign, and formal density tests check for it.

## Instrumental variables

An **instrument** $Z$ is a variable that nudges the treatment without affecting the outcome any other way. It must be:

1. **relevant**: it changes the treatment;
2. **as good as random**: it is unrelated to the unmeasured confounders;
3. **excluded**: it affects the outcome *only* through the treatment.

Then the effect of the treatment is the instrument's effect on the outcome divided by its effect on the treatment. For a yes-or-no instrument, this is the **Wald estimator**:

$$\tau_{\text{IV}} = \frac{E[Y \mid Z{=}1] - E[Y \mid Z{=}0]}{E[T \mid Z{=}1] - E[T \mid Z{=}0]}$$

The numerator is the *reduced form* and the denominator the *first stage*. If an encouragement raises adoption by 40 percentage points and the outcome by 2 units, then adopting must be worth $2 / 0.4 = 5$ units. With several instruments or covariates, **two-stage least squares** generalises this: regress the treatment on the instruments, then regress the outcome on the predicted treatment.

The classic example is the Vietnam-era draft lottery. Birth dates were drawn at random to decide who was called up, which made the lottery number a natural instrument for military service. Angrist used it to estimate the effect of service on later earnings, which turned out to be negative. In technology products, **encouragement designs** play the same role. You can't force users to adopt a feature, but you can randomly show some of them a prompt. The random prompt is the instrument, actual adoption is the treatment, and the outcome is whatever the feature should improve.

### Whose effect is it? The LATE

When effects differ between people, what does IV estimate? Imbens and Angrist (1994) sorted units into four types by how the instrument moves them:

- **compliers** adopt if encouraged, and not otherwise;
- **always-takers** adopt either way;
- **never-takers** never adopt;
- **defiers** do the opposite of the encouragement.

Assuming there are no defiers (*monotonicity*), the Wald estimator equals the **local average treatment effect (LATE)**: the average effect *among compliers*. That may not be the effect you want. The users swayed by a prompt may benefit more or less than the users who would have found the feature anyway.

### Weak instruments and broken exclusion

If the first stage is tiny, the estimate divides by almost zero:

- it becomes extremely noisy;
- it is biased towards the ordinary, confounded regression;
- any small violation of the exclusion restriction is blown up enormously.

A traditional rule asks for a first-stage F-statistic above 10, and recent work recommends stricter thresholds. The exclusion restriction is an assumption, not something the data can check, and it is often the weakest link. If young men stayed in education to avoid the draft, the lottery affected their earnings through schooling as well as through service.

## Choosing a design

| Situation | Design |
|---|---|
| A change hits some groups and not others, with data before and after | Difference-in-differences (with modern estimators if adoption is staggered) |
| One treated unit and many possible comparisons | Synthetic control |
| Treatment decided by a threshold on a score | Regression discontinuity |
| Something random nudges treatment without touching the outcome | Instrumental variables |
| None of these, and you've measured the confounders | The previous lesson's adjustment methods |

:::exercise
id: did-iv
title: Difference-in-differences and the Wald estimator
--- prompt
Write three functions with NumPy (all arguments are arrays of the same length):

- `did(y, treated, post)`: the difference-in-differences estimate. `treated` and `post` are 0/1 arrays marking the treated group and the period after the change.
- `first_stage(t, z)`: the instrument's effect on the treatment, `mean(t | z = 1) - mean(t | z = 0)`.
- `wald_iv(y, t, z)`: the Wald estimate: the instrument's effect on the outcome divided by `first_stage(t, z)`.

The tests simulate restaurants before and after a policy change, and an encouragement design in which unmeasured motivation drives both adoption and the outcome.
--- starter
import numpy as np


def did(y, treated, post):
    return y[(treated == 1) & (post == 1)].mean() - y[(treated == 0) & (post == 1)].mean()


def first_stage(t, z):
    return t.mean()


def wald_iv(y, t, z):
    return y[t == 1].mean() - y[t == 0].mean()
--- solution
import numpy as np


def did(y, treated, post):
    def cell(g, p):
        return y[(treated == g) & (post == p)].mean()

    return (cell(1, 1) - cell(1, 0)) - (cell(0, 1) - cell(0, 0))


def first_stage(t, z):
    return t[z == 1].mean() - t[z == 0].mean()


def wald_iv(y, t, z):
    return (y[z == 1].mean() - y[z == 0].mean()) / first_stage(t, z)
--- tests
import numpy as np

rng = np.random.default_rng(4)
n = 4000
treated = rng.integers(0, 2, n)
post = rng.integers(0, 2, n)
y = 20 + 5 * treated + 2 * post + 3 * treated * post + rng.normal(0, 2, n)

est = did(y, treated, post)
assert abs(est - 3) < 0.4, f"The true effect is 3; got {est:.2f}. Subtract the control group's change from the treated group's change."
X = np.c_[np.ones(n), treated, post, treated * post]
coef = np.linalg.lstsq(X, y, rcond=None)[0]
assert np.isclose(est, coef[3]), "Your estimate should equal the interaction coefficient in the regression on treated, post and treated × post"

n = 50000
z = rng.integers(0, 2, n)
u = rng.normal(size=n)
t = (rng.random(n) < 0.15 + 0.4 * z + 0.2 * (u > 0)).astype(int)
y = 2.0 * t + 3.0 * u + rng.normal(size=n)

fs = first_stage(t, z)
assert abs(fs - 0.4) < 0.02, f"The encouragement raises adoption by about 0.4; got {fs:.3f}"
naive = y[t == 1].mean() - y[t == 0].mean()
iv = wald_iv(y, t, z)
assert naive > 2.5, "Sanity check: motivation inflates the naive comparison"
assert abs(iv - 2) < 0.25, f"The Wald estimate should recover the true effect of 2 despite the hidden confounder; got {iv:.2f} (naive: {naive:.2f})"

strong, weak = [], []
for _ in range(60):
    z = rng.integers(0, 2, 4000)
    u = rng.normal(size=4000)
    for push, out in [(0.4, strong), (0.03, weak)]:
        t = (rng.random(4000) < 0.15 + push * z + 0.2 * (u > 0)).astype(int)
        y = 2.0 * t + 3.0 * u + rng.normal(size=4000)
        out.append(wald_iv(y, t, z))
assert np.std(weak) > 5 * np.std(strong), "A weak instrument (first stage 0.03) should give far noisier estimates than a strong one (0.4)"
--- hint
Write a small helper that returns the mean outcome for one group in one period, `y[(treated == g) & (post == p)].mean()`, and combine four calls. For the Wald estimator, divide the difference in mean outcome between `z == 1` and `z == 0` by the first stage.
:::

:::quiz
Q: What does difference-in-differences assume?
+ Without the treatment, the treated and control groups' outcomes would have followed parallel trends
- The two groups have the same outcome levels before treatment
- Treatment was assigned at random
- There are no unmeasured variables at all
E: Permanent differences in level cancel out. Anything that changes the treated group's trend at the same time as the treatment doesn't.

Q: The treated group's average rises from 10 to 18, and the control group's from 12 to 16. What is the difference-in-differences estimate?
= 4
E: (18 − 10) − (16 − 12) = 8 − 4 = 4.

Q: In a regression discontinuity design, which units does the estimate describe?
+ Units near the cutoff
- Every unit in the data
- Only units far above the cutoff
- Only units that manipulated their score
E: The comparison works because units just either side of the cutoff are alike, so the effect is local to it.

Q: A histogram of test scores shows a sharp pile-up just above the scholarship cutoff. What does it suggest?
+ Scores were manipulated, so the two sides may not be comparable
- The scholarship has a large effect, which shows up in the number of students near the cutoff
- The bandwidth is too narrow
- The design is fuzzy rather than sharp
E: Regression discontinuity relies on units being unable to sort themselves precisely across the threshold.

Q: A random prompt raises a feature's adoption from 20% to 60% and the outcome by 2 units. What is the IV estimate of the feature's effect?
= 5
E: Reduced form ÷ first stage = 2 / 0.4 = 5.

Q: Which assumption says the instrument affects the outcome only through the treatment?
+ The exclusion restriction
- Relevance
- Monotonicity
- Parallel trends
E: It can't be tested with data, which is why IV estimates are only as credible as the argument for exclusion.

Q: With varying effects and no defiers, whose average effect does the Wald estimator measure?
+ The compliers'
- Everyone's
- The always-takers'
- The treated units'
E: Compliers are the units whose treatment is changed by the instrument. That's the local average treatment effect, which can differ from the ATE.
:::
