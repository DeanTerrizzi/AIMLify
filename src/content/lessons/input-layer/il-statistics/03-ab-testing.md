---
id: ab-testing
title: A/B Testing Done Right
summary: Randomised experiments for products and models. Sample sizes, peeking, guardrail metrics and the mistakes that produce fake wins.
minutes: 18
xp: 70
tags: experiments, a/b testing, statistics
---

Offline metrics tell you whether a model predicts well. Only an **online experiment** tells you whether it makes the product better. A/B testing is how recommendation systems, search rankers and pricing models prove their worth, and it's a core interview topic for ML engineers and data scientists alike.

## The setup

Randomly split users into a **control** group (A, the current system) and a **treatment** group (B, the new model). Randomisation is the magic: it balances every other factor, known and unknown, so a difference in outcomes can be attributed to the change.

For a conversion rate, the two-proportion z-test compares $\hat p_A$ and $\hat p_B$:

$$z = \frac{\hat p_B - \hat p_A}{\sqrt{\hat p(1 - \hat p)\left(\frac{1}{n_A} + \frac{1}{n_B}\right)}},$$

where $\hat p$ is the pooled conversion rate.

## How many users do you need?

Decide the **minimum detectable effect** (the smallest lift worth shipping) before starting. A standard approximation for the number of users per group, at 5% significance and 80% power:

$$n \approx \frac{16\, p(1 - p)}{\delta^2},$$

where $p$ is the baseline rate and $\delta$ the absolute difference you want to detect. Detecting a lift from 5.0% to 5.5% ($\delta = 0.005$) needs about $16 \times 0.05 \times 0.95 / 0.005^2 \approx 30{,}400$ users per group. Small effects on small baselines need a lot of traffic, which is why big companies can run experiments that small ones can't.

## The peeking problem

Checking the p-value every day and stopping as soon as it dips below 0.05 inflates false positives dramatically. The p-value wanders randomly under the null, so given enough looks it will cross 0.05 at some point. Try it: set the true lift to 0% and watch.

:::widget ab-test
{"base": 0.05, "lift": 0, "perDay": 400, "days": 21}
:::

Fixes: commit to a sample size in advance, or use **sequential testing** methods designed for continuous monitoring.

## Guardrails and pitfalls

- **Guardrail metrics.** Track what must not break (latency, error rate, revenue, unsubscribes) alongside the goal metric.
- **Novelty effects.** Users click on anything new at first. Run long enough to see the steady state, often at least one or two full weekly cycles.
- **Sample ratio mismatch.** If you assigned tens of thousands of users 50/50 but see 52/48, the assignment is broken. Stop and debug before trusting any result.
- **Interference.** In marketplaces and social products, treated users affect control users (shared supply, shared feeds). Randomise by region or by time instead.
- **Metric choice.** A recommender that maximises clicks can promote clickbait. Optimise for something closer to long-term value, like retention or satisfaction.

:::callout interview Interview insight
A favourite question: "The experiment shows +2% clicks but −1% revenue. What do you do?" There's no formula. Discuss which metric reflects the long-term goal, whether the effects are significant, whether some segments win while others lose, and what follow-up experiment would resolve it.
:::

:::exercise
id: ab-sample-size
title: Sample size and a two-proportion test
--- prompt
Write `sample_size(p, delta)` returning the approximate users per group, $\lceil 16p(1-p)/\delta^2 \rceil$, and `two_prop_p(conv_a, n_a, conv_b, n_b)` returning the two-sided p-value of the pooled two-proportion z-test.
--- starter
from math import ceil, sqrt, erf

def sample_size(p, delta):
    return 0

def two_prop_p(conv_a, n_a, conv_b, n_b):
    return 1.0
--- solution
from math import ceil, sqrt, erf

def sample_size(p, delta):
    return ceil(16 * p * (1 - p) / delta ** 2)

def two_prop_p(conv_a, n_a, conv_b, n_b):
    pa, pb = conv_a / n_a, conv_b / n_b
    pool = (conv_a + conv_b) / (n_a + n_b)
    se = sqrt(pool * (1 - pool) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se
    phi = 0.5 * (1 + erf(abs(z) / sqrt(2)))
    return 2 * (1 - phi)
--- tests
assert sample_size(0.05, 0.005) == 30400, "5% baseline, 0.5-point lift: 16 × 0.05 × 0.95 / 0.005² = 30,400"
assert sample_size(0.5, 0.1) == 400, "16 × 0.25 / 0.01 = 400"
p = two_prop_p(500, 10000, 580, 10000)
assert 0.01 < p < 0.02, "5.0% vs 5.8% on 10,000 users each has p ≈ 0.012"
assert abs(two_prop_p(100, 1000, 100, 1000) - 1.0) < 1e-12, "Identical rates give p = 1"
assert abs(two_prop_p(580, 10000, 500, 10000) - p) < 1e-12, "The test is two-sided, so swapping the variants gives the same p-value"
assert abs(two_prop_p(30, 60, 45, 75) - 0.2453) < 1e-3, "30 of 60 against 45 of 75: z = 1.16 and p = 0.245"
--- hint
Pool the rates for the standard error: `pool = (conv_a + conv_b) / (n_a + n_b)`.
:::

:::quiz
Q: Why is random assignment essential in an A/B test?
+ It balances all the other factors between groups
- It makes the test finish faster, as groups fill evenly
- It guarantees a significant result if the change works
E: Without randomisation, any difference could be due to who ended up in each group.

Q: Using n ≈ 16p(1 − p)/δ², roughly how many users per group are needed to detect a change from 10% to 12%?
= 3600
E: 16 × 0.1 × 0.9 / 0.02² = 1.44 / 0.0004 = 3,600.

Q: You planned a 50/50 split but the groups have 52,000 and 48,000 users. What should you do?
- Analyse as usual; small imbalances don't matter
+ Investigate: a sample ratio mismatch suggests the assignment or logging is broken
- Delete users from the larger group until they match
E: A 52/48 split on 100,000 users is far too large to be chance. Something is biasing the groups.

Q: Why is checking the p-value every day and stopping at the first p < 0.05 a problem?
+ Each extra look is a new chance of a false positive
- p-values cannot be computed before the end of the test
- It makes the test less powerful
E: Repeated looks give a wandering p-value many chances to dip below 0.05, so noise looks like a win far more often than 5% of the time.
:::
