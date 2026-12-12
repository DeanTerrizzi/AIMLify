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
    tasks = {}
    for e in episodes:
        tasks.setdefault(e['task'], []).append(e['success'])
    rng = random.Random(seed)
    estimates = []
    for _ in range(rounds):
        rates = [sum(rng.choices(s, k=len(s))) / len(s) for s in tasks.values()]
        estimates.append(sum(rates) / len(rates))
    estimates.sort()
    return estimates[int(0.025 * rounds)], estimates[int(0.975 * rounds) - 1]


def run_all(variants=VARIANTS, tasks=TASKS, trials=TRIALS, k=K, log=None):
    """Every variant on every task, `trials` times each (see the step's instructions). Returns
    {'episodes': {name: [episode, ...]}, 'summary': {name: summary with 'interval' and 'episodes' added}}."""
    episodes, summary = {}, {}
    for variant in variants:
        runs = [run_episode(task, trial, variant) for task in tasks for trial in range(trials)]
        stats = summarise(runs, k)
        stats['interval'], stats['episodes'] = interval(runs), len(runs)
        episodes[variant['name']], summary[variant['name']] = runs, stats
        if log:
            log(variant['name'], stats)
    return {'episodes': episodes, 'summary': summary}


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
