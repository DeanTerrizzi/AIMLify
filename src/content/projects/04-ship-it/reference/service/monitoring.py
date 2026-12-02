"""Watch the model in production: data drift with the population stability index, and latency percentiles."""
from collections import deque

import numpy as np

from .features import CATEGORICAL, NUMERIC


def quantile_edges(values, bins=10):
    """Interior bin edges at the quantiles of `values`, so each reference bin holds about the same share."""
    return np.unique(np.quantile(np.asarray(values, dtype=float), np.linspace(0, 1, bins + 1)[1:-1]))


def numeric_proportions(values, edges):
    """Share of values in each bin defined by `edges` (len(edges) + 1 bins), plus a last bin for missing values."""
    counts = np.zeros(len(edges) + 2)
    for v in values:
        counts[-1 if v is None else int(np.searchsorted(edges, v, side='right'))] += 1
    return (counts / max(1, len(values))).tolist()


def category_proportions(values, categories):
    """Share of each known category, plus a last bin for anything else."""
    counts = np.zeros(len(categories) + 1)
    index = {c: i for i, c in enumerate(categories)}
    for v in values:
        counts[index.get(v, len(categories))] += 1
    return (counts / max(1, len(values))).tolist()


def psi(expected, actual, eps=1e-4):
    """Population stability index: sum of (actual - expected) * ln(actual / expected), with tiny shares clipped."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def reference_profile(records, bins=10):
    """What 'normal' looks like: bin edges and shares for numeric fields, category shares for the rest."""
    profile = {}
    for f in NUMERIC:
        values = [r.get(f) for r in records]
        edges = quantile_edges([v for v in values if v is not None], bins)
        profile[f] = {'kind': 'numeric', 'edges': edges.tolist(), 'expected': numeric_proportions(values, edges)}
    for f in CATEGORICAL:
        categories = sorted({r.get(f) for r in records if r.get(f) is not None})
        profile[f] = {'kind': 'categorical', 'categories': categories, 'expected': category_proportions([r.get(f) for r in records], categories)}
    return profile


class DriftMonitor:
    WARN, ALERT = 0.1, 0.25

    def __init__(self, profile):
        self.profile = profile

    def check(self, records):
        """{field: {'psi', 'status'}} comparing `records` with the reference; status is ok, warn or alert."""
        report = {}
        for field, spec in self.profile.items():
            values = [r.get(field) for r in records]
            if spec['kind'] == 'numeric':
                actual = numeric_proportions(values, np.asarray(spec['edges']))
            else:
                actual = category_proportions(values, spec['categories'])
            score = psi(spec['expected'], actual)
            status = 'alert' if score >= self.ALERT else 'warn' if score >= self.WARN else 'ok'
            report[field] = {'psi': round(score, 4), 'status': status}
        return report

    @staticmethod
    def alerts(report):
        """The fields in alert, most drifted first."""
        return [f for f, r in sorted(report.items(), key=lambda kv: -kv[1]['psi']) if r['status'] == 'alert']


class LatencyTracker:
    def __init__(self, window=1000):
        self.samples = deque(maxlen=window)

    def record(self, ms):
        self.samples.append(float(ms))

    def percentiles(self):
        """p50, p95 and p99 of the most recent `window` latencies, in milliseconds."""
        if not self.samples:
            return {'p50': 0.0, 'p95': 0.0, 'p99': 0.0}
        data = np.asarray(self.samples)
        return {f'p{q}': float(np.percentile(data, q)) for q in (50, 95, 99)}
