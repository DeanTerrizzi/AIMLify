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
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError('An interval needs at least 2 values')
    mean = float(x.mean())
    half = float(stats.t.ppf((1 + level) / 2, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return mean, mean - half, mean + half


def seeds_needed(sd, delta, alpha=0.05, power=0.8):
    """The number of seeds a paired comparison needs to detect a true difference of delta, with this power, by a
    two-sided test at level alpha: ((z(1 - alpha / 2) + z(power)) * sd / delta) ** 2, rounded up, and at least 2.
    z is the standard normal quantile, NormalDist().inv_cdf."""
    z = NormalDist().inv_cdf
    return max(2, math.ceil(((z(1 - alpha / 2) + z(power)) * sd / delta) ** 2))


def detectable(sd, n, alpha=0.05, power=0.8):
    """The smallest true difference that n seeds detect with this power: (z(1 - alpha / 2) + z(power)) * sd / sqrt(n)."""
    z = NormalDist().inv_cdf
    return (z(1 - alpha / 2) + z(power)) * sd / math.sqrt(n)


def win_rate(x):
    """The fraction of seeds whose difference is positive, counting a difference of exactly 0 as half a win."""
    x = np.asarray(x, dtype=float)
    return float(((x > 0) + 0.5 * (x == 0)).mean())
