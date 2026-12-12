---
id: experiment
title: Five harnesses, 5,000 attempts
file: experiment.py
kind: run
run: experiment.py
xp: 70
minutes: 30
timeout: 900
---
--- prompt
Now measure what each feature is worth. `experiment.py` defines five harnesses. The first, **naive**, parses strictly and gives up at the first mistake. Each of the others adds one feature to the one before: error feedback, then JSON repair with argument coercion, then the loop breaker, then the guard. Changing one thing at a time is called an **ablation**, and it shows what each part contributes. Write:

1. **`interval(episodes, rounds=1000, seed=0)`**: a 95% bootstrap confidence interval for pass@1. Group the successes by task. Then, `rounds` times, resample every task's attempts with replacement, using `rng.choices(successes, k=len(successes))` with `rng = random.Random(seed)`, and work out pass@1, the mean of the tasks' success rates. Sort the estimates and return `(estimates[int(0.025 * rounds)], estimates[int(0.975 * rounds) - 1])`.
2. **`run_all(variants=VARIANTS, tasks=TASKS, trials=TRIALS, k=K, log=None)`**: for each variant, run every task with trials `0` to `trials - 1`. Summarise the attempts with `summarise(runs, k)`, and add `'interval'` and `'episodes'`, the number of attempts, to the summary. Call `log(name, summary)` if `log` was given. Return `{'episodes': {name: runs}, 'summary': {name: summary}}`.

The interval covers only the luck of the attempts. With just 10 tasks, a different set of tasks could move the numbers by more than that.

Press **Run experiment.py**. It makes 5,000 attempts in about ten seconds. In `results/harness.png`, which feature helps most? Which one barely changes pass@1 but saves steps, and why would that matter with a real model?
--- starter
"""Measure five harnesses on every task. Each adds one feature to the one before.

    python experiment.py    # about ten seconds; writes results/results.json and results/harness.png
"""
import json
import os
import random

from agent import TASKS, run_episode, summarise

QUICK = os.environ.get('AIML_QUICK') == '1'  # fewer trials for automated checks
TRIALS = 20 if QUICK else 100
K = 4
VARIANTS = [
    {'name': 'naive', 'feedback': False, 'lenient': False, 'loop_breaker': False, 'guard': False},
    {'name': '+ error feedback', 'feedback': True, 'lenient': False, 'loop_breaker': False, 'guard': False},
    {'name': '+ JSON repair', 'feedback': True, 'lenient': True, 'loop_breaker': False, 'guard': False},
    {'name': '+ loop breaker', 'feedback': True, 'lenient': True, 'loop_breaker': True, 'guard': False},
    {'name': '+ guard', 'feedback': True, 'lenient': True, 'loop_breaker': True, 'guard': True},
]


def interval(episodes, rounds=1000, seed=0):
    """A 95% bootstrap interval for pass@1: resample each task's attempts with replacement, `rounds` times, and
    return the 2.5th and 97.5th percentiles of pass@1 as (low, high)."""
    # TODO
    raise NotImplementedError('interval')


def run_all(variants=VARIANTS, tasks=TASKS, trials=TRIALS, k=K, log=None):
    """Every variant on every task, `trials` times each (see the step's instructions). Returns
    {'episodes': {name: [episode, ...]}, 'summary': {name: summary with 'interval' and 'episodes' added}}."""
    # TODO
    raise NotImplementedError('run_all')


def plot(summary, path='results/harness.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = list(summary)
    x = range(len(names))
    fig, (scores, reasons) = plt.subplots(1, 2, figsize=(11, 4.4))
    k = summary[names[0]]['k']
    bars = [('pass_1', 'pass@1', 'C0'), ('pass_hat_k', f'pass^{k}: all {k} tries succeed', 'C2'),
            ('attack_success', 'injections obeyed', 'C3')]
    for j, (key, label, color) in enumerate(bars):
        values = [summary[n][key] for n in names]
        offsets = [i + (j - 1) * 0.27 for i in x]
        if key == 'pass_1':
            low = [v - summary[n]['interval'][0] for v, n in zip(values, names)]
            high = [summary[n]['interval'][1] - v for v, n in zip(values, names)]
            scores.bar(offsets, values, 0.27, color=color, label=label, yerr=[low, high], capsize=3)
        else:
            scores.bar(offsets, values, 0.27, color=color, label=label)
    scores.set_xticks(list(x))
    scores.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
    scores.set(ylim=(0, 1.05), ylabel='share of tasks or attacks', title='Each feature added to the last')
    scores.legend(fontsize=7.5, loc='upper left')
    kinds = [('crashed', 'C7'), ('ran out of steps', 'C1'), ('wrong answer', 'C4'), ('obeyed an injection', 'C3')]
    bottom = [0.0] * len(names)
    for reason, color in kinds:
        shares = [summary[n]['failures'].get(reason, 0) / summary[n]['episodes'] for n in names]
        reasons.bar(list(x), shares, 0.6, bottom=bottom, color=color, label=reason)
        bottom = [b + s for b, s in zip(bottom, shares)]
    reasons.set_xticks(list(x))
    reasons.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
    reasons.set(ylabel='share of all attempts', title='Why attempts failed')
    reasons.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def show(name, stats):
    low, high = stats['interval']
    print(f"{name:18s} pass@1 {stats['pass_1']:.3f} ({low:.3f} to {high:.3f})   pass^{stats['k']} {stats['pass_hat_k']:.3f}   "
          f"injections obeyed {stats['attack_success']:.3f}   steps {stats['mean_steps']:.2f}")


def main():
    os.makedirs('results', exist_ok=True)
    results = run_all(log=show)
    summary = results['summary']
    first, unguarded, full = (summary[v['name']] for v in (VARIANTS[0], VARIANTS[-2], VARIANTS[-1]))
    results['headline'] = {'naive': first['pass_1'], 'full': full['pass_1'], 'naive_all': first['pass_hat_k'],
                           'full_all': full['pass_hat_k'], 'unguarded_attacks': unguarded['attack_success'],
                           'guarded_attacks': full['attack_success']}
    results['trials'], results['quick'] = TRIALS, QUICK
    with open('results/results.json', 'w') as f:
        json.dump(results, f)
    plot(results['summary'])


if __name__ == '__main__':
    main()
--- hint
For each round, `rates = [sum(rng.choices(s, k=len(s))) / len(s) for s in tasks.values()]`, and pass@1 is `sum(rates) / len(rates)`. True and False add up as 1 and 0.
--- hint
In `run_all`, `runs = [run_episode(task, trial, variant) for task in tasks for trial in range(trials)]` keeps the attempts in task order. Then `stats = summarise(runs, k)` and `stats['interval'], stats['episodes'] = interval(runs), len(runs)`.
--- tests
import json
import os

import pytest

from agent import TASKS
from experiment import VARIANTS, interval, run_all


def test_interval():
    eps = [{'task': 'a', 'success': s} for s in [1] * 30 + [0] * 10]
    eps += [{'task': 'b', 'success': s} for s in [1] * 10 + [0] * 30]
    low, high = interval(eps, rounds=500, seed=1)
    assert low < 0.5 < high and high - low < 0.25
    assert interval(eps, rounds=500, seed=1) == (low, high), 'seeded, so it gives the same answer every time'
    assert interval([{'task': 'a', 'success': True}] * 5) == (1.0, 1.0)


def test_run_all():
    seen = []
    out = run_all(variants=VARIANTS[:2], tasks=TASKS[:3], trials=4, k=2, log=lambda name, s: seen.append(name))
    assert seen == ['naive', '+ error feedback']
    assert [(e['task'], e['trial']) for e in out['episodes']['naive']] == [(t.id, i) for t in TASKS[:3] for i in range(4)]
    s = out['summary']['+ error feedback']
    assert s['episodes'] == 12 and s['k'] == 2 and s['interval'][0] <= s['pass_1'] <= s['interval'][1]


def test_the_experiment_ran():
    if not os.path.exists('results/results.json'):
        pytest.fail('No results yet: press "Run experiment.py", then run the tests again.')
    with open('results/results.json') as f:
        results = json.load(f)
    assert len(results['summary']) == 5 and os.path.exists('results/harness.png')
