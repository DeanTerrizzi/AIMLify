---
id: survival-analysis
title: "Survival Analysis: Time Until Something Happens"
summary: Model how long until churn, failure or default, when many stories haven't ended yet. Censoring, survival and hazard functions, Kaplan–Meier, the log-rank test, Cox models and the concordance index.
minutes: 26
xp: 95
tags: statistical learning, survival analysis, censoring, kaplan-meier, cox model, churn
added: 0.5.0
---

Many questions are about **time until an event**: how long until a customer cancels, a machine fails, a loan defaults, a patient relapses or a job candidate accepts an offer. These look like ordinary regression targets, but there's a catch that changes everything: for many subjects, **the event hasn't happened yet**.

## Censoring

A customer who signed up three months ago and is still subscribed has a churn time of "more than three months". We don't know the true value, only a lower bound. That observation is **right-censored**. Censoring happens when:

- the study or the data ends before the event (*administrative* censoring), or
- the subject leaves view for some other reason: they moved country, or a machine was retired early.

Both obvious shortcuts are wrong:

- **Dropping censored subjects** throws away exactly the people who have lasted longest so far, so the event looks earlier and more common than it is.
- **Treating censoring times as event times** pretends everyone still subscribed just churned, with the same bias.

Survival analysis uses censored observations for exactly what they say: *the event didn't happen before this time*. The standard methods assume censoring is **non-informative**: that being censored tells you nothing extra about someone's risk. If sicker patients drop out of a study, that assumption fails.

## Survival and hazard

Let $T$ be the time to the event.

- The **survival function** $S(t) = P(T > t)$ is the probability of lasting beyond $t$. It starts at 1 and falls.
- The **hazard** $h(t)$ is the instantaneous event rate among those still at risk: roughly, the chance of the event in the next small interval, given survival so far, divided by the interval's length.
- They're linked by the **cumulative hazard** $H(t) = \int_0^t h(u)\,du$, through $S(t) = e^{-H(t)}$.

The shape of the hazard tells a story. A **constant** hazard (the exponential distribution) means no memory: the risk doesn't depend on how long you've lasted. A **falling** hazard is typical of early churn: customers who survive the first months tend to stay. A **rising** hazard is wear-out: old machines fail more. The **Weibull** distribution, with $h(t) \propto t^{k-1}$, covers all three with one shape parameter $k$.

## Kaplan–Meier: survival curves from censored data

The **Kaplan–Meier estimator** builds $S(t)$ step by step. At each time $t_i$ when at least one event happens, let $n_i$ be the number still **at risk** just before $t_i$ (not yet had the event, not yet censored) and $d_i$ the number of events. Then

$$\hat S(t) = \prod_{t_i \le t} \left(1 - \frac{d_i}{n_i}\right).$$

The curve only drops at event times. A censored subject never causes a drop; they simply leave the risk set, so later fractions are computed among people we can still see. By convention, at a tied time, events are counted before the censored subjects leave. Greenwood's formula gives standard errors for confidence bands.

**Median survival** is the first time $\hat S(t)$ falls to 0.5 or below. If the curve never gets there, because too many subjects are censored, the median simply isn't known yet. That's an honest answer, and better than a biased number.

:::widget survival
:::

## Comparing groups: the log-rank test

Did the new onboarding flow reduce churn? At every event time, compare the events seen in each group with the events you'd *expect* if both groups had the same hazard, given how many in each were at risk. Add up these observed-minus-expected differences, and scale by their variance. The resulting **log-rank** statistic is approximately $\chi^2_1$ when there's no difference. It's the standard test for "are these survival curves different?", and the survival analogue of comparing two means.

## Cox proportional hazards

To include many features, the **Cox model** writes the hazard as

$$h(t \mid \mathbf{x}) = h_0(t)\, e^{\mathbf{x}^\top\boldsymbol\beta}.$$

The baseline hazard $h_0(t)$ is left completely unspecified, and the features scale it up or down. $e^{\beta_j}$ is a **hazard ratio**: a hazard ratio of 2 means that at every moment, the event rate is twice as high per unit increase in $x_j$. The coefficients are fitted by maximising the *partial likelihood*, which compares, at each event time, the subject who had the event with everyone still at risk. $h_0$ cancels out, which is the model's great trick.

The key assumption is in the name: **proportional hazards**. The ratio between two subjects' hazards must stay constant over time. Check it (with plots of scaled residuals, or by letting effects vary with time) before trusting a hazard ratio. A treatment that helps early but not later breaks it.

**Parametric** models (exponential, Weibull, log-normal) specify the whole distribution, so they can extrapolate beyond the data and give full predicted survival curves. **Accelerated failure time** models put the features on the time scale instead: "this feature makes everything happen 30% sooner".

## Machine learning for survival

The ML toolbox has survival versions: **random survival forests**, gradient boosting with a Cox loss, and neural networks that output hazards or discrete-time survival curves. A simple and powerful trick is **discrete-time survival**: cut time into intervals (weeks, months), make one row per subject per interval at risk, and fit any binary classifier to "did the event happen in this interval?". Censoring is handled automatically, because censored subjects simply stop contributing rows.

## Evaluating survival models

Accuracy and AUC don't apply directly, because of censoring. The standard metrics:

- **Concordance index (C-index)**: over all *comparable* pairs (pairs where the subject with the shorter time actually had the event), the fraction in which the model gave that subject the higher risk score. 1 is perfect ranking, 0.5 is chance.
- **Time-dependent AUC** and the **Brier score** at chosen horizons, such as "churned within 90 days?", with weights that correct for censoring.

:::callout warning Classic pitfalls
**Immortal time bias**: if "customers who used feature X" includes only people who survived long enough to use it, the feature will look protective even if it does nothing. Define every group at time zero. **Defining time zero** itself matters: sign-up, first purchase or start of treatment can each give different answers. And watch for **informative censoring**, such as unhappy customers being moved to a different system that drops them from your data.
:::

:::exercise
id: stat-kaplan-meier
title: Kaplan–Meier, median survival and the C-index
--- prompt
For survival data, `times` holds each subject's observed time and `events` is 1 if the event happened then and 0 if the subject was censored. Write three functions:

- `kaplan_meier(times, events)` returns `(t, s)`: the distinct times at which at least one event happened, in increasing order, and the Kaplan–Meier estimate just after each. At a tied time, count the events before removing the censored subjects.
- `median_survival(times, events)` returns the first event time at which the estimate is 0.5 or below, or `None` if it never gets there.
- `c_index(times, events, risk)` returns the concordance index. A pair is comparable when the subject with the strictly shorter time had an event. It is concordant when that subject also has the higher risk score; a tie in risk counts as half.
--- starter
import numpy as np

def kaplan_meier(times, events):
    # Treats everyone as if the event happened at their time
    t = np.unique(times)
    s = np.array([np.mean(np.asarray(times) > u) for u in t])
    return t, s


def median_survival(times, events):
    return float(np.median(times))


def c_index(times, events, risk):
    return 0.5
--- solution
import numpy as np

def kaplan_meier(times, events):
    times = np.asarray(times, dtype=float)
    events = np.asarray(events).astype(bool)
    t_out, s_out = [], []
    s = 1.0
    for u in np.unique(times[events]):
        at_risk = np.sum(times >= u)
        d = np.sum((times == u) & events)
        s *= 1 - d / at_risk
        t_out.append(u)
        s_out.append(s)
    return np.array(t_out), np.array(s_out)


def median_survival(times, events):
    t, s = kaplan_meier(times, events)
    below = np.nonzero(s <= 0.5)[0]
    return float(t[below[0]]) if len(below) else None


def c_index(times, events, risk):
    times = np.asarray(times, dtype=float)
    events = np.asarray(events).astype(bool)
    risk = np.asarray(risk, dtype=float)
    num = den = 0.0
    for i in range(len(times)):
        if not events[i]:
            continue
        later = times > times[i]
        den += later.sum()
        num += (risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum()
    return num / den
--- tests
import numpy as np
times = np.array([1, 2, 2, 3, 4, 5])
events = np.array([1, 1, 0, 1, 0, 1])
t, s = kaplan_meier(times, events)
assert list(t) == [1, 2, 3, 5], "Report only the times at which an event happened"
assert np.allclose(s, [5 / 6, 4 / 6, 4 / 9, 0]), f"Expected [0.833, 0.667, 0.444, 0], got {np.round(s, 3)}: censored subjects stay in the risk set until they leave it"
assert median_survival(times, events) == 3, "The median is the first time the estimate falls to 0.5 or below"
assert median_survival([1, 2, 3, 4], [1, 0, 0, 0]) is None, "If the curve never reaches 0.5, the median isn't known yet: return None"
assert c_index([1, 2, 3], [1, 1, 1], [3, 2, 1]) == 1.0, "Higher risk for earlier events is perfect ranking: 1.0"
assert c_index([1, 2, 3], [1, 1, 1], [1, 2, 3]) == 0.0, "Exactly reversed ranking scores 0"
assert c_index([1, 2, 3], [1, 1, 1], [1, 1, 1]) == 0.5, "Tied risk scores count as half"
assert c_index([1, 2, 3], [0, 1, 1], [1, 3, 2]) == 1.0, "A pair only counts if the shorter time is an event: subject 1 was censored"
t2, s2 = kaplan_meier([1, 1, 2, 3], [1, 1, 1, 0])
assert list(t2) == [1, 2] and np.allclose(s2, [0.5, 0.25]), "Two of the four subjects have the event at time 1, so the curve drops to 1/2 in one step"
assert median_survival([1, 1, 2, 3], [1, 1, 1, 0]) == 1, "An estimate of exactly 0.5 counts"
--- hint
Loop over `np.unique(times[events])`. At each such time u, the risk set is `times >= u` and the events are `(times == u) & events`; multiply the running estimate by `1 - d / at_risk`. For the C-index, loop over subjects with an event and compare their risk with everyone whose time is strictly later.
:::

:::quiz
Q: Ten customers are at risk and 2 churn at month 3, with nothing happening before. What is the Kaplan–Meier estimate just after month 3?
= 0.8
E: 1 − 2/10 = 0.8.

Q: Continuing: two more customers are censored before month 5, leaving 6 at risk, and 3 of them churn at month 5. What is the estimate just after month 5?
= 0.4
E: 0.8 × (1 − 3/6) = 0.4. The censored customers never caused a drop; they just left the risk set.

Q: In a Cox model, a feature has hazard ratio e^β = 2. What does that mean?
+ The event rate is twice as high at every moment
- Half as many subjects survive to the end of the study
- The median survival time is exactly halved for everyone
- The event happens exactly twice as early
E: That's for each increase of one unit in the feature. Proportional hazards: the ratio of instantaneous rates is constant over time. What that does to survival times depends on the baseline hazard.

Q: A churn model has a concordance index of 0.5. What does that tell you?
+ It ranks customers no better than chance
- Half the customers churn before the study ends
- It is perfectly calibrated, neither high nor low
- It predicts the median churn time exactly right
E: C = 1 is perfect ranking and 0.5 is a coin flip.

Q: Why not simply drop the customers who haven't churned yet?
+ They've stayed longest, so churn would look faster
- They have missing features, which can be filled in once they've churned
- It would make the dataset too small
- Dropping them is fine with enough data
E: Censored customers carry real information: they lasted at least until they were last seen.
:::
