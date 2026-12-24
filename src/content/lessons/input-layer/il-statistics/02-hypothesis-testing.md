---
id: hypothesis-testing
title: Hypothesis Tests and p-values
summary: Null hypotheses, test statistics, p-values, significance and power, and the multiple-testing trap that fools whole fields.
minutes: 18
xp: 70
tags: statistics, hypothesis testing, p-values
---

Is the new model really better? Did the redesign really lift sign-ups? Hypothesis testing is the standard way to decide whether an observed difference is bigger than chance alone would produce.

## The recipe

1. State a **null hypothesis** $H_0$: no effect (the two models are equally accurate).
2. Choose a **test statistic** that measures the effect, scaled by its noise, like $z = \frac{\text{observed difference}}{\text{standard error}}$.
3. Compute the **p-value**: the probability of a result at least as extreme as yours *if $H_0$ were true*.
4. If $p$ is below a threshold $\alpha$ (by convention 0.05), call the result **statistically significant** and reject $H_0$.

For a z-statistic, the two-sided p-value is $p = 2\big(1 - \Phi(|z|)\big)$, where $\Phi$ is the standard normal CDF. $|z| = 1.96$ gives $p = 0.05$.

## What a p-value is not

A p-value is **not** the probability that the null hypothesis is true, and $1 - p$ is not the probability that your idea works. It only says how surprising the data would be if nothing were going on. A tiny effect measured on huge data can be highly significant and completely unimportant: always report the **effect size** with a confidence interval, not just the p-value.

## Two kinds of error

| | $H_0$ true (no effect) | $H_0$ false (real effect) |
|---|---|---|
| Reject $H_0$ | **Type I error** (false positive), rate $\alpha$ | Correct |
| Don't reject | Correct | **Type II error** (false negative), rate $\beta$ |

**Power** is $1 - \beta$: the chance of detecting a real effect. It grows with the effect size and the sample size, and it falls as the noise grows. Underpowered experiments miss real effects, and the ones they do find tend to exaggerate them.

## Comparing two models on the same test set

When both models are scored on the *same* examples, compare them pair by pair, which is far more powerful than comparing two separate accuracies. **McNemar's test** looks only at the examples where the models disagree: if model A is right and B wrong on $b$ examples, and the reverse on $c$, then under $H_0$ the disagreements should split evenly, and

$$z = \frac{b - c}{\sqrt{b + c}}$$

is approximately standard normal.

## The multiple-testing trap

Test 20 independent ideas that don't work at $\alpha = 0.05$ and you expect one "significant" result anyway. The chance of at least one false positive is $1 - 0.95^{20} \approx 64\%$. This is how leaderboards get overfit, how dashboards produce spurious "insights", and how random hyperparameter searches "find" improvements.

Defences:

- Decide on **one primary metric** before you look.
- Correct for many tests. **Bonferroni** uses $\alpha / m$ for $m$ tests; it's simple and conservative.
- Confirm surprising wins on **fresh data**.

:::callout interview Interview insight
"We ran 50 A/B tests and 3 were significant. Should we ship them?" Expected false positives at α = 0.05 are 2.5, so those three wins are entirely consistent with noise. Say that, then propose re-running the winners on fresh traffic.
:::

:::exercise
id: stats-mcnemar
title: Is model B really better? McNemar's test
--- prompt
Write `mcnemar_p(correct_a, correct_b)`: two boolean arrays saying whether models A and B got each test example right. Count $b$ (A right, B wrong) and $c$ (A wrong, B right), compute $z = (b - c)/\sqrt{b + c}$ and return the **two-sided** p-value $2(1 - \Phi(|z|))$. Use `scipy.stats.norm.cdf` or `math.erf`. If $b + c = 0$, return 1.0.
--- starter
import numpy as np

def mcnemar_p(correct_a, correct_b):
    return 0.0
--- solution
import numpy as np
from math import erf, sqrt

def mcnemar_p(correct_a, correct_b):
    a = np.asarray(correct_a, dtype=bool)
    b_ = np.asarray(correct_b, dtype=bool)
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    if b + c == 0:
        return 1.0
    z = (b - c) / sqrt(b + c)
    phi = 0.5 * (1 + erf(abs(z) / sqrt(2)))
    return 2 * (1 - phi)
--- tests
import numpy as np
a = np.array([1] * 50 + [0] * 10 + [1] * 30 + [0] * 10, dtype=bool)
b = np.array([1] * 50 + [1] * 10 + [0] * 30 + [0] * 10, dtype=bool)
p = mcnemar_p(a, b)
assert abs(p - 0.001565) < 1e-4, "b = 30 and c = 10 give z ≈ 3.16 and p ≈ 0.0016"
assert mcnemar_p(a, a) == 1.0, "Identical predictions have no disagreements, so p = 1"
x = np.array([1, 0] * 20, dtype=bool)
y = np.array([0, 1] * 20, dtype=bool)
assert abs(mcnemar_p(x, y) - 1.0) < 1e-12, "Equal numbers of wins each way give z = 0 and p = 1"
assert abs(mcnemar_p(b, a) - p) < 1e-12, "The test is two-sided, so swapping the models gives the same p-value"
--- hint
`b = np.sum(a & ~b_)`, `c = np.sum(~a & b_)`. Φ(z) = 0.5(1 + erf(z/√2)).
:::

:::quiz
Q: A test statistic is z = 2.5. Is the result significant at α = 0.05 (two-sided)?
+ Yes, because |z| > 1.96
- No, because z must exceed 3
- It depends on the sample size, which we don't know
E: The two-sided 5% critical value is 1.96, so |z| = 2.5 gives p ≈ 0.012.

Q: What does a p-value of 0.03 mean?
- There is a 3% chance the null hypothesis is true
- There is a 97% chance the effect is real
+ If there were no effect, data this extreme would appear about 3% of the time
E: A p-value is computed assuming the null is true; it is not the probability of the null.

Q: You test 10 independent useless ideas at α = 0.05. What is the probability that at least one looks significant? (decimal or expression)
= 1-0.95^10
E: 1 − 0.95¹⁰ ≈ 0.40: a 40% chance of a false discovery.

Q: Which changes increase the power of an experiment? (Select all that apply.)
+ A larger sample size
+ A larger true effect
- More noise in the measurements
+ A paired design, such as comparing two models on the same examples
E: Noise reduces power; pairing removes shared noise and increases it.
:::
