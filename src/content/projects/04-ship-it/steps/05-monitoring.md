---
id: monitoring
title: Watch it in production
file: service/monitoring.py
xp: 80
minutes: 60
---
--- prompt
A model is trained on the past and serves the present. When the present changes (a price rise, a new market, a bug upstream), accuracy quietly decays. You often can't measure accuracy directly, because labels arrive weeks later: a customer churns at the end of their billing cycle. So production teams watch two things they *can* see immediately: **the inputs** and **the service's health**.

**Data drift with the population stability index (PSI).** Split a feature into bins, then compare the share of traffic in each bin now ($a_i$) with the share in the training data ($e_i$):

$$\mathrm{PSI} = \sum_i (a_i - e_i)\,\ln\frac{a_i}{e_i}$$

It's 0 when nothing changed. The usual rule of thumb is **below 0.1 stable, 0.1 to 0.25 worth a look, 0.25 or more an alert.** Clip shares to at least `eps` before the formula, because a bin that was empty in training would otherwise divide by zero. And a brand-new country *should* show up as a big jump.

Write:
1. `numeric_proportions(values, edges)`: the share of values in each of the `len(edges) + 1` bins (use `np.searchsorted(edges, v, side='right')`), plus **one last bin for missing values** (`None`). A sudden rise in missing values is drift too: it's how upstream bugs show up.
2. `category_proportions(values, categories)`: the share of each known category, plus a last bin for anything else.
3. `psi(expected, actual, eps=1e-4)`.
4. `reference_profile(records, bins=10)`: for each `NUMERIC` field, `{'kind': 'numeric', 'edges': …, 'expected': …}` with edges from the given `quantile_edges` (computed on the values present); for each `CATEGORICAL` field, `{'kind': 'categorical', 'categories': sorted list, 'expected': …}`. Store edges as a plain list, because the profile is saved as JSON.
5. `DriftMonitor.check(records)` returns `{field: {'psi': rounded to 4 places, 'status': 'ok' | 'warn' | 'alert'}}`, using `WARN` and `ALERT` as the thresholds. `DriftMonitor.alerts(report)` lists the fields in alert, most drifted first.
6. **`LatencyTracker(window)`** keeps only the most recent `window` request times (a `deque` with `maxlen` does that). `percentiles()` returns `{'p50', 'p95', 'p99'}` in milliseconds using `np.percentile`, or zeros when empty. Watch tail latency (p95, p99), not the average: the slowest 1% of requests is what users notice and complain about.

--- starter
"""Watch the model in production: data drift with the population stability index, and latency percentiles."""
from collections import deque

import numpy as np

from .features import CATEGORICAL, NUMERIC


def quantile_edges(values, bins=10):
    """Interior bin edges at the quantiles of `values`, so each reference bin holds about the same share."""
    return np.unique(np.quantile(np.asarray(values, dtype=float), np.linspace(0, 1, bins + 1)[1:-1]))


def numeric_proportions(values, edges):
    """Share of values in each bin defined by `edges` (len(edges) + 1 bins), plus a last bin for missing values."""
    # TODO
    raise NotImplementedError('numeric_proportions')


def category_proportions(values, categories):
    """Share of each known category, plus a last bin for anything else."""
    # TODO
    raise NotImplementedError('category_proportions')


def psi(expected, actual, eps=1e-4):
    """Population stability index: sum of (actual - expected) * ln(actual / expected), with tiny shares clipped."""
    # TODO
    raise NotImplementedError('psi')


def reference_profile(records, bins=10):
    """What 'normal' looks like: bin edges and shares for numeric fields, category shares for the rest."""
    # TODO
    raise NotImplementedError('reference_profile')


class DriftMonitor:
    WARN, ALERT = 0.1, 0.25

    def __init__(self, profile):
        self.profile = profile

    def check(self, records):
        """{field: {'psi', 'status'}} comparing `records` with the reference; status is ok, warn or alert."""
        # TODO
        raise NotImplementedError('check')

    @staticmethod
    def alerts(report):
        """The fields in alert, most drifted first."""
        # TODO
        raise NotImplementedError('alerts')


class LatencyTracker:
    def __init__(self, window=1000):
        # TODO: keep only the most recent `window` samples
        raise NotImplementedError('LatencyTracker')

    def record(self, ms):
        # TODO
        raise NotImplementedError('record')

    def percentiles(self):
        """p50, p95 and p99 of the most recent `window` latencies, in milliseconds."""
        # TODO
        raise NotImplementedError('percentiles')

--- hint
`numeric_proportions`: `counts = np.zeros(len(edges) + 2)`. For each value, add one at index `-1` if it's `None`, otherwise at `int(np.searchsorted(edges, v, side='right'))`. Divide by `max(1, len(values))` and return `.tolist()`.

--- hint
`psi` is two clips and a sum: `e = np.clip(np.asarray(expected, dtype=float), eps, None)`, the same for `a`, then `float(np.sum((a - e) * np.log(a / e)))`.

--- hint
In `check`, rebuild the proportions with the *stored* edges or categories (convert the edges back with `np.asarray`), compare them with `spec['expected']`, and map the score to a status. For `alerts`, sort `report.items()` by `-psi` and keep the fields whose status is `'alert'`. `LatencyTracker` stores `self.samples = deque(maxlen=window)`.

--- tests
import math

import numpy as np

from data_gen import generate_customers
from service.features import CATEGORICAL, NUMERIC
from service.monitoring import DriftMonitor, LatencyTracker, category_proportions, numeric_proportions, psi, quantile_edges, reference_profile


def customers(n, week, seed=1):
    return [{k: v for k, v in r.items() if k != 'churned'} for r in generate_customers(n, seed=seed, week=week)]


def test_psi():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert math.isclose(psi([0.5, 0.5], [0.9, 0.1]), 0.4 * math.log(1.8) + 0.4 * math.log(5), rel_tol=1e-9)
    assert math.isfinite(psi([1.0, 0.0], [0.5, 0.5])), 'empty bins must be clipped, not divided by'


def test_numeric_and_category_proportions():
    values = list(range(100))
    edges = quantile_edges(values, 10)
    shares = numeric_proportions(values, edges)
    assert len(shares) == len(edges) + 2 and np.allclose(shares[:-1], 0.1) and shares[-1] == 0.0
    with_missing = numeric_proportions([1, None, 50, None], edges)
    assert with_missing[-1] == 0.5 and math.isclose(sum(with_missing), 1.0)
    assert category_proportions(['a', 'b', 'a', 'z'], ['a', 'b']) == [0.5, 0.25, 0.25]


def test_reference_profile():
    profile = reference_profile(customers(1000, week=0, seed=0))
    assert set(profile) == set(NUMERIC + CATEGORICAL)
    assert profile['monthly_fee']['kind'] == 'numeric' and isinstance(profile['monthly_fee']['edges'], list)
    assert profile['plan'] == {'kind': 'categorical', 'categories': ['basic', 'plus', 'pro'], 'expected': profile['plan']['expected']}
    assert all(math.isclose(sum(p['expected']), 1.0) for p in profile.values())


def test_a_calm_week_raises_nothing_and_a_price_rise_alerts():
    monitor = DriftMonitor(reference_profile(customers(2000, week=0, seed=0)))
    calm = monitor.check(customers(800, week=1))
    assert all(r['status'] == 'ok' for r in calm.values()), calm
    priced = monitor.check(customers(800, week=3))
    assert priced['monthly_fee']['status'] == 'alert' and DriftMonitor.alerts(priced) == ['monthly_fee']
    new_market = monitor.check(customers(800, week=4))
    assert 'country' in DriftMonitor.alerts(new_market)


def test_alerts_are_sorted_by_drift():
    report = {'a': {'psi': 0.3, 'status': 'alert'}, 'b': {'psi': 0.9, 'status': 'alert'}, 'c': {'psi': 0.05, 'status': 'ok'}}
    assert DriftMonitor.alerts(report) == ['b', 'a']


def test_latency_percentiles_use_a_rolling_window():
    tracker = LatencyTracker(window=100)
    for ms in range(1, 201):
        tracker.record(ms)
    p = tracker.percentiles()
    recent = np.arange(101, 201)
    assert math.isclose(p['p50'], np.percentile(recent, 50)) and math.isclose(p['p95'], np.percentile(recent, 95)) and math.isclose(p['p99'], np.percentile(recent, 99))
    assert LatencyTracker().percentiles() == {'p50': 0.0, 'p95': 0.0, 'p99': 0.0}
