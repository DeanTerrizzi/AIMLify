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
    failed, flagged, served = 0, [], []
    requests = 0
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        t0 = time.perf_counter()
        status, body = handle_predict(predictor, {'records': batch})
        latency.record((time.perf_counter() - t0) * 1000)
        requests += 1
        if status == 200:
            served.extend(batch)
            flagged.extend(p['will_churn'] for p in body['predictions'])
        else:
            failed += 1
    drift = monitor.check(served)
    return {
        'requests': requests,
        'failed': failed,
        'p95_ms': latency.percentiles()['p95'],
        'flagged_rate': float(np.mean(flagged)) if flagged else 0.0,
        'drift': drift,
        'alerts': DriftMonitor.alerts(drift),
    }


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
