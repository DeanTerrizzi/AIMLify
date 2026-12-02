---
id: simulate
title: Six weeks in production
file: simulate.py
kind: run
run: simulate.py
xp: 90
minutes: 45
timeout: 900
---
--- prompt
Time to go live, in simulation. `simulate.py` trains your model on 4,000 customers, saves the artifact to `results/model.json`, builds a reference profile, then serves **six weeks of traffic** from a generator that behaves like the real world:

- **weeks 1–2**: business as usual;
- **week 3**: a price rise lifts fees by about 25%;
- **week 4**: a new market, Mexico, opens;
- **week 5**: an upstream bug drops `last_login_days` from almost half the records, and a buggy client sends malformed requests;
- **week 6**: usage dips, and churn climbs.

Everything is written except **`run_week(predictor, monitor, latency, records, batch_size)`**, the loop a real service runs all day:

1. Send the records to `handle_predict` in batches of `batch_size`, timing each request with `time.perf_counter()` and recording the milliseconds in `latency`.
2. Count the requests and the **failed** ones (any status other than 200). For successful requests, keep the batch's records as *served* and collect each prediction's `will_churn`.
3. Run `monitor.check` on the **served** records only. Rejected garbage isn't the traffic your model saw, so it shouldn't count as drift.
4. Return `{'requests', 'failed', 'p95_ms', 'flagged_rate', 'drift', 'alerts'}`. `p95_ms` comes from `latency.percentiles()`, `flagged_rate` is the share of served records predicted to churn (0.0 if none), and `alerts` is `DriftMonitor.alerts(drift)`.

Then press **Run simulate.py** (under a minute) and read `results/monitoring.md`. Did each problem raise the alert it should have, in the right week? Which change actually hurt the model, and which only *looked* alarming? A huge drift score doesn't always mean worse predictions. Answering those questions well is exactly what an ML engineer is paid for, and what your write-up should do.

--- starter
"""Six weeks in production: train and package the model, then serve real-looking traffic through the
service while watching for data drift, errors and slow requests.

    python simulate.py      # under a minute; writes results/
"""
import json
import math
import os
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from data_gen import generate_customers, malformed_requests
from service import DriftMonitor, LatencyTracker, Predictor, handle_predict, reference_profile, save_artifact, train_model

QUICK = os.environ.get('AIML_QUICK') == '1'  # a smaller run for automated checks
WEEKS = 6
BATCH = 50
PER_WEEK = 400 if QUICK else 800
TRAIN_SIZE = 2000 if QUICK else 4000


def strip_labels(records):
    return [{k: v for k, v in r.items() if k != 'churned'} for r in records]


def run_week(predictor, monitor, latency, records, batch_size=BATCH):
    """Serve one week of traffic: send `records` to handle_predict in batches, timing every request.
    Returns {'requests', 'failed', 'p95_ms', 'flagged_rate', 'drift', 'alerts'} where failed counts non-200
    responses, flagged_rate is the share of served records predicted to churn, and drift (and its alerts)
    compares the records that were served successfully with the training data."""
    # TODO
    raise NotImplementedError('run_week')


def write_report(artifact, weeks, path):
    m = artifact['metrics']
    lines = [
        '# Six weeks in production',
        '',
        f"Model `{artifact['version']}`: validation AUC {m['auc']:.3f}; threshold {artifact['threshold']:.3f} "
        f"catches {m['recall']:.0%} of churners at {m['precision']:.0%} precision.",
        '',
        '| week | requests | failed | p95 latency | flagged | actual churn | AUC on the week | drift alerts |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for w in weeks:
        lines.append(
            f"| {w['week']} | {w['requests']} | {w['failed']} | {w['p95_ms']:.1f} ms | {w['flagged_rate']:.0%} | "
            f"{w['actual_churn']:.0%} | {w['week_auc']:.3f} | {', '.join(w['alerts']) or 'none'} |"
        )
    lines += ['', '## Drift by field (population stability index)', '', '| field | ' + ' | '.join(f"week {w['week']}" for w in weeks) + ' |', '|---|' + '---|' * len(weeks)]
    for field in weeks[0]['drift']:
        lines.append(f'| {field} | ' + ' | '.join(f"{w['drift'][field]['psi']:.3f}" for w in weeks) + ' |')
    lines += ['', 'PSI under 0.1 is stable, 0.1 to 0.25 is worth a look, and 0.25 or more is an alert.']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def plot(weeks, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6))
    xs = [w['week'] for w in weeks]
    for field in weeks[0]['drift']:
        ax.plot(xs, [w['drift'][field]['psi'] for w in weeks], marker='o', label=field)
    ax.axhline(DriftMonitor.WARN, color='orange', linestyle=':', label='warn')
    ax.axhline(DriftMonitor.ALERT, color='red', linestyle='--', label='alert')
    ax.set_yscale('symlog', linthresh=0.05)
    ax.set_xlabel('week in production')
    ax.set_ylabel('PSI vs training data')
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    os.makedirs('results', exist_ok=True)
    start = time.time()
    training = generate_customers(TRAIN_SIZE, seed=0, week=0)
    artifact = train_model(training)
    save_artifact(artifact, 'results/model.json')
    profile = reference_profile(strip_labels(training))
    with open('results/reference_profile.json', 'w') as f:
        json.dump(profile, f)
    predictor, monitor, latency = Predictor(artifact), DriftMonitor(profile), LatencyTracker()
    weeks = []
    for week in range(1, WEEKS + 1):
        customers = generate_customers(PER_WEEK, seed=1, week=week)
        summary = run_week(predictor, monitor, latency, strip_labels(customers))
        if week == 5:  # a buggy client sends broken requests, one record each
            for record in malformed_requests(8, seed=week):
                status, _ = handle_predict(predictor, {'records': [record]})
                summary['requests'] += 1
                summary['failed'] += status != 200
        # Labels arrive later in real life; the simulation knows them, so measure how the model held up.
        probabilities = [p['churn_probability'] for p in predictor.predict(strip_labels(customers))]
        labels = [c['churned'] for c in customers]
        summary.update(week=week, actual_churn=float(np.mean(labels)), week_auc=float(roc_auc_score(labels, probabilities)))
        weeks.append(summary)
        print(f"week {week}: {summary['requests']} requests, {summary['failed']} failed, p95 {summary['p95_ms']:.1f} ms, alerts: {', '.join(summary['alerts']) or 'none'}")
    write_report(artifact, weeks, 'results/monitoring.md')
    plot(weeks, 'results/drift.png')
    first_alert = next((w['week'] for w in weeks if w['alerts']), None)
    metrics = {
        'model_version': artifact['version'],
        'auc': artifact['metrics']['auc'],
        'threshold': artifact['threshold'],
        'precision': artifact['metrics']['precision'],
        'recall': artifact['metrics']['recall'],
        'first_alert_week': first_alert,
        'quick': QUICK,
        'weeks': [{k: v for k, v in w.items() if k != 'drift'} for w in weeks],
        'seconds': round(time.time() - start, 1),
    }
    with open('results/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nValidation AUC {metrics['auc']:.3f}; first drift alert in week {first_alert}. Wrote results/monitoring.md, results/drift.png and results/model.json")


if __name__ == '__main__':
    main()

--- hint
Loop with `for start in range(0, len(records), batch_size)`, take `batch = records[start:start + batch_size]`, and wrap the call: `t0 = time.perf_counter()`, `status, body = handle_predict(predictor, {'records': batch})`, then `latency.record((time.perf_counter() - t0) * 1000)`.

--- hint
On a 200 response, `served.extend(batch)` and `flagged.extend(p['will_churn'] for p in body['predictions'])`; otherwise add one to `failed`. After the loop, `drift = monitor.check(served)` and `flagged_rate = float(np.mean(flagged)) if flagged else 0.0`.

--- tests
import json
import os

import pytest

from data_gen import generate_customers
from service import DriftMonitor, LatencyTracker, Predictor, reference_profile, train_model
from simulate import run_week, strip_labels

RESULTS = 'results/metrics.json'


class SpyMonitor(DriftMonitor):
    def check(self, records):
        self.seen = len(records)
        return super().check(records)


def test_run_week_counts_requests_failures_and_served_records():
    training = generate_customers(1000, seed=0)
    predictor = Predictor(train_model(training))
    monitor = SpyMonitor(reference_profile(strip_labels(training)))
    records = strip_labels(generate_customers(120, seed=2, week=1))
    records[60]['plan'] = 'gold'
    latency = LatencyTracker()
    summary = run_week(predictor, monitor, latency, records, batch_size=50)
    assert summary['requests'] == 3 and summary['failed'] == 1, 'the second batch contains a bad record, so its request fails'
    assert len(latency.samples) == 3 and summary['p95_ms'] > 0
    assert monitor.seen == 70, 'drift must be measured on the 70 records that were actually served'
    assert 0.0 <= summary['flagged_rate'] <= 1.0 and set(summary['drift']) == set(monitor.profile) and isinstance(summary['alerts'], list)


def _metrics():
    if not os.path.exists(RESULTS):
        pytest.fail('No results yet: press "Run simulate.py", then run the tests again.')
    with open(RESULTS) as f:
        return json.load(f)


def test_the_model_is_good_enough():
    m = _metrics()
    assert m['auc'] >= (0.7 if m['quick'] else 0.78) and m['recall'] >= 0.7


def test_each_incident_raised_the_right_alert():
    weeks = {w['week']: w for w in _metrics()['weeks']}
    assert weeks[1]['alerts'] == [] and weeks[2]['alerts'] == [], 'normal weeks must not raise alerts'
    assert 'monthly_fee' in weeks[3]['alerts'], 'the price rise in week 3'
    assert 'country' in weeks[4]['alerts'], 'the new market in week 4'
    assert 'last_login_days' in weeks[5]['alerts'], 'the upstream bug in week 5'
    assert 'sessions_per_week' in weeks[6]['alerts'], 'the usage dip in week 6'
    assert weeks[5]['failed'] == 8 and all(weeks[w]['failed'] == 0 for w in (1, 2, 3, 4, 6))
    assert _metrics()['first_alert_week'] == 3


def test_the_report_and_artifact_were_written():
    with open('results/monitoring.md', encoding='utf-8') as f:
        report = f.read()
    assert '| week |' in report and 'Drift by field' in report
    with open('results/drift.png', 'rb') as f:
        assert f.read(4) == b'\x89PNG'
    with open('results/model.json') as f:
        assert len(json.load(f)['version']) == 12
