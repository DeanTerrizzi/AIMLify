---
id: estimation-uncertainty
title: Estimation, Uncertainty and the Bootstrap
summary: Sampling error, the law of large numbers, the central limit theorem, confidence intervals, and the bootstrap for when formulas run out.
minutes: 20
xp: 70
tags: statistics, confidence intervals, bootstrap, clt
---

Your new model scores 87.4% accuracy on 500 test examples; the old one scored 86.2%. Is the new model better, or did it get luckier with the test set? Every number you compute from a sample has **uncertainty**, and an engineer who can quantify it makes better decisions than one who can't.

## The law of large numbers

The average of many independent draws converges to the true mean. Flip a coin enough times and the fraction of heads settles near 0.5. But it settles slowly: the typical error shrinks like $1/\sqrt{n}$, so a hundred times more data buys only ten times more precision.

:::widget coin-flips
:::

## Standard error

If a quantity has standard deviation $\sigma$, the average of $n$ independent samples has standard deviation

$$\text{SE} = \frac{\sigma}{\sqrt{n}},$$

called the **standard error**. For an accuracy $\hat p$ measured on $n$ test examples, each example is a Bernoulli trial, so

$$\text{SE}(\hat p) = \sqrt{\frac{\hat p(1 - \hat p)}{n}}.$$

With $\hat p = 0.87$ and $n = 500$, that's about 0.015, or 1.5 percentage points. The 1.2-point gap between the two models above is well within the noise.

## The central limit theorem

Averages of many independent draws are approximately **normally distributed**, almost regardless of the original distribution. That's why the normal shows up everywhere, and it gives us confidence intervals:

$$\hat\mu \pm 1.96 \times \text{SE}$$

is an approximate **95% confidence interval**: if you repeated the whole experiment many times, about 95% of the intervals built this way would contain the true value.

:::widget clt
:::

## The bootstrap

Formulas for standard errors exist for means and proportions, but what about the median, an F1 score or the gap in AUC between two models? The **bootstrap** estimates uncertainty by simulation:

1. Resample your data **with replacement**, keeping the same size $n$.
2. Recompute the statistic on the resample.
3. Repeat 1,000 to 10,000 times.
4. The middle 95% of the resampled statistics is a 95% **percentile interval**.

It works because your sample is your best picture of the population, so resampling from it imitates drawing new datasets. It's the most useful statistical tool in day-to-day ML evaluation: wrap any metric in a bootstrap and you get an error bar.

:::callout warning Don't bootstrap the wrong unit
Resample the independent units. If one user contributes 50 test examples, resampling individual examples pretends you have more independent evidence than you do. Resample **users**, and take all of each user's examples with them.
:::

:::exercise
id: stats-bootstrap-ci
title: A bootstrap confidence interval
--- prompt
Write `bootstrap_ci(x, stat, n_boot=2000, alpha=0.05, seed=0)` that returns a tuple `(low, high)`: the percentile bootstrap confidence interval for `stat(x)`. Resample `x` with replacement `n_boot` times using `np.random.default_rng(seed)`, compute `stat` on each resample, and return the `alpha/2` and `1 − alpha/2` quantiles.
--- starter
import numpy as np

def bootstrap_ci(x, stat, n_boot=2000, alpha=0.05, seed=0):
    x = np.asarray(x)
    v = stat(x)
    return v, v
--- solution
import numpy as np

def bootstrap_ci(x, stat, n_boot=2000, alpha=0.05, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    n = len(x)
    stats = np.array([stat(x[rng.integers(0, n, n)]) for _ in range(n_boot)])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))
--- tests
import numpy as np
rng = np.random.default_rng(42)
x = rng.normal(10.0, 2.0, 400)
lo, hi = bootstrap_ci(x, np.mean, seed=1)
se = x.std(ddof=1) / np.sqrt(len(x))
assert lo < x.mean() < hi, "The interval should contain the sample mean"
assert abs((hi - lo) - 2 * 1.96 * se) < 0.12, "For the mean, the bootstrap width should be close to 2 × 1.96 × SE"
correct = (rng.random(500) < 0.87).astype(float)
lo2, hi2 = bootstrap_ci(correct, np.mean, seed=2)
assert 0.02 < hi2 - lo2 < 0.08, "An accuracy near 0.87 on 500 examples has an interval about ±0.03 wide"
lo3, hi3 = bootstrap_ci(x, np.median, seed=3)
assert lo3 < np.median(x) < hi3, "It works for any statistic, such as the median"
lo4, hi4 = bootstrap_ci(x, np.mean, n_boot=4000, alpha=0.2, seed=4)
assert abs(lo4 - (x.mean() - 1.2816 * se)) < 0.015 and abs(hi4 - (x.mean() + 1.2816 * se)) < 0.015, "With alpha=0.2, leave out 10% on each side: about 1.28 standard errors either way"
--- hint
Draw indices with `rng.integers(0, n, n)`, compute the statistic on `x[idx]`, collect the results, and use `np.quantile`.
:::

:::quiz
Q: To halve the standard error of an estimated mean, how many times more data do you need?
= 4
E: SE = σ/√n, so halving it needs √n to double, which means four times the data.

Q: A model scores 90% accuracy on 400 test examples. What is the standard error of that accuracy? (decimal)
= 0.015
E: √(0.9 × 0.1 / 400) = √0.000225 = 0.015, i.e. 1.5 percentage points.

Q: What does the bootstrap do?
+ Resamples the data to estimate uncertainty
- Adds noise to the labels to prevent overfitting
- Increases the size of the training set with copies
E: It draws with replacement, and works for almost any statistic. Resampling imitates drawing new datasets, so the spread of the recomputed statistic estimates its uncertainty.

Q: Each user contributes many test examples. What should a bootstrap resample?
- Individual examples, whoever they come from
+ Users, with all their examples
- Features
E: Examples from the same user are correlated, so the independent unit is the user.
:::
