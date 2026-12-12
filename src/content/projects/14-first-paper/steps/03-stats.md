---
id: stats
title: Pair everything
file: lab/stats.py
kind: code
xp: 60
minutes: 30
---
--- prompt
Every comparison in your study will be **paired**. A seed gives every configuration the same data, the same initial weights and the same order of minibatches. So the difference between two configurations on one seed is free of all that shared luck, which is usually most of the variation between runs. The evidence for a hypothesis is then a list of per-seed differences.

How many seeds does a study need? To detect a true difference $\delta$ with probability *power*, in a two-sided test at level $\alpha$, a paired comparison needs about

$$n = \left(\frac{(z_{1-\alpha/2} + z_{\text{power}})\,\sigma}{\delta}\right)^2$$

seeds, where $\sigma$ is the standard deviation of the per-seed **differences** and $z_p$ is `NormalDist().inv_cdf(p)`. Write four functions in `lab/stats.py`:

1. **`mean_ci(x, level=0.95)`** returns `(mean, low, high)`: the mean of `x` and a $t$ confidence interval for it. With $n$ values whose standard deviation is $s$ (with `ddof=1`), the interval is $\bar x \pm t\,s/\sqrt n$, where $t$ is the $(1+\text{level})/2$ quantile of Student's $t$ distribution with $n-1$ degrees of freedom, from `stats.t.ppf`. Return three Python floats, and raise `ValueError` for fewer than 2 values.
2. **`seeds_needed(sd, delta, alpha=0.05, power=0.8)`**: the formula's $n$ with $\sigma$ = `sd`, rounded up, and never fewer than 2.
3. **`detectable(sd, n, alpha=0.05, power=0.8)`**: the formula solved for $\delta$, which is the smallest true difference that $n$ seeds detect with that power: $(z_{1-\alpha/2} + z_{\text{power}})\,\sigma/\sqrt n$.
4. **`win_rate(x)`**: the fraction of seeds whose difference is positive, counting a difference of exactly zero as half a win.

The lesson Statistics for Experiments That Convince gave this formula for two independent groups, with an extra factor of 2. For paired differences that factor disappears, and $\sigma$ is the spread of the differences, usually far smaller than the spread of either configuration's own scores. Pairing makes a study cheaper twice over.

Why $t$ and not the normal distribution's 1.96? With few seeds, $s$ is itself uncertain, and $t$ widens the interval to allow for it. With 6 seeds, an interval built with 1.96 covers the truth only about 90% of the time when it claims 95%.
--- starter
"""Statistics for paired comparisons over seeds: intervals, how many seeds a study needs, and how often one side wins.

Every function takes per-seed differences: the metric under one condition minus the metric under the other, for
the same seed. Pairing by seed removes the variation that both conditions share (the same data, the same initial
weights, the same minibatch order), which is usually most of it.
"""
import math
from statistics import NormalDist

import numpy as np
from scipy import stats


def mean_ci(x, level=0.95):
    """(mean, low, high): the mean of x and a t confidence interval for it at this level.

    With n values, standard deviation s (ddof=1) and t = the (1 + level) / 2 quantile of Student's t distribution
    with n - 1 degrees of freedom (scipy.stats.t.ppf), the interval is mean -/+ t * s / sqrt(n). All three are
    Python floats. Raises ValueError for fewer than 2 values."""
    # TODO
    raise NotImplementedError('mean_ci')


def seeds_needed(sd, delta, alpha=0.05, power=0.8):
    """The number of seeds a paired comparison needs to detect a true difference of delta, with this power, by a
    two-sided test at level alpha: ((z(1 - alpha / 2) + z(power)) * sd / delta) ** 2, rounded up, and at least 2.
    z is the standard normal quantile, NormalDist().inv_cdf."""
    # TODO
    raise NotImplementedError('seeds_needed')


def detectable(sd, n, alpha=0.05, power=0.8):
    """The smallest true difference that n seeds detect with this power: (z(1 - alpha / 2) + z(power)) * sd / sqrt(n)."""
    # TODO
    raise NotImplementedError('detectable')


def win_rate(x):
    """The fraction of seeds whose difference is positive, counting a difference of exactly 0 as half a win."""
    # TODO
    raise NotImplementedError('win_rate')
--- hint
`stats.t.ppf((1 + level) / 2, n - 1)` gives $t$, and `x.std(ddof=1)` gives $s$ once `x = np.asarray(x, dtype=float)`. Wrap the results in `float(...)`.
--- hint
With `z = NormalDist().inv_cdf`, the number of seeds is `math.ceil(((z(1 - alpha / 2) + z(power)) * sd / delta) ** 2)`, then `max(2, ...)`. For `win_rate`, `(x > 0) + 0.5 * (x == 0)` scores each seed 1, 0.5 or 0.
--- tests
import math

import numpy as np
import pytest

from lab import detectable, mean_ci, seeds_needed, win_rate


def test_mean_ci_by_hand():
    mean, low, high = mean_ci([1, 2, 3, 4, 5])
    half = 2.776445 * math.sqrt(2.5 / 5)
    assert mean == 3.0 and (low, high) == pytest.approx((3 - half, 3 + half), abs=1e-5)
    assert all(type(v) is float for v in (mean, low, high)), 'return Python floats'
    _, low99, high99 = mean_ci([1, 2, 3, 4, 5], 0.99)
    assert low99 < low and high99 > high, 'a higher level gives a wider interval'
    with pytest.raises(ValueError):
        mean_ci([1.0])


def test_mean_ci_covers_the_truth_as_often_as_it_claims():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(2000):
        _, low, high = mean_ci(rng.normal(1.0, 2.0, 6))
        hits += low < 1.0 < high
    assert 0.93 < hits / 2000 < 0.97, f'covered the true mean {hits / 2000:.1%} of the time: with 6 seeds, use t'


def test_seeds_needed():
    assert seeds_needed(1, 1) == 8, '(1.96 + 0.84) squared is 7.85, rounded up'
    assert seeds_needed(2, 1) == 32 and seeds_needed(1, 2) == 2
    assert seeds_needed(1, 1, alpha=0.0125) == 12, 'a stricter test needs more seeds'
    assert seeds_needed(1, 1, power=0.9) == 11, 'so does more power'
    assert seeds_needed(0.01, 1) == 2, 'never fewer than 2'


def test_detectable_is_seeds_needed_backwards():
    assert detectable(1, 16) == pytest.approx(0.70040, abs=1e-4)
    for sd, delta in ((1.5, 1.0), (2.4, 1.0), (0.3, 0.5)):
        n = seeds_needed(sd, delta)
        assert detectable(sd, n) <= delta < detectable(sd, n - 1)


def test_win_rate():
    assert win_rate([1.0, -1.0, 0.0, 2.0]) == 0.625
    assert win_rate(np.zeros(5)) == 0.5 and win_rate([-1, -2]) == 0.0
    assert type(win_rate([1.0])) is float
