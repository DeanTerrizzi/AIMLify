---
id: analyse
title: Spend the budget
file: analyse.py
kind: run
run: analyse.py
xp: 80
minutes: 40
---
--- prompt
Now test what the scaling-law papers claimed:

1. With plenty of data, loss falls as a **power law in model size** (Kaplan and others, 2020).
2. With a big enough model, it falls as a **power law in data**.
3. **One formula**, $E + A/N^\alpha + B/D^\beta$, fits every run (Hoffmann and others, 2022).
4. Fitted to **small runs**, the formula **predicts much bigger ones**. This is what makes scaling laws worth having: you can choose a big run's size before paying for it.
5. The formula's **compute-optimal** model size matches the runs that actually did best for each budget.

The report and the plot are written. Write:

1. **`frontier(runs, min_runs=3)`**: group the runs by compute $C = N \times D$. For every budget shared by at least `min_runs` runs, keep the run with the lowest loss, and return those runs in order of increasing $C$. They're the best ways found to spend each budget.
2. **`verdict(runs)`**, which returns:
   - `law`: `fit_law` on every run, and `median_error` and `max_error`, the median and largest relative error $\lvert \text{predicted} / L - 1 \rvert$;
   - `size_exponent` and `size_r2`: `fit_power_law` of $L - E$ against $N$, using the law's $E$, for the runs with the **largest** $D$. Also `data_exponent` and `data_r2`: the same against $D$ for the runs with the largest $N$. If $L - E$ is ever 0 or below, use $10^{-12}$ instead;
   - `small_law`: `fit_law` on only the runs with $N$ at most a quarter of the largest $N$ **and** $D$ at most a quarter of the largest $D$. Then `extrapolation_error`, its median relative error on the runs with $N$ at least half the largest **and** $D$ at least half the largest, and `extrapolated_runs`, how many runs those are;
   - `frontier`, as a list of `[N, D]` pairs; `frontier_exponent`, the exponent from `fit_power_law` of the frontier's $N$ against its $C$; and `predicted_exponent`, the law's `optimal_exponent`;
   - five booleans: `power_law_in_size` (`size_r2` is at least 0.98), `power_law_in_data` (`data_r2` is at least 0.95), `law_fits_all_runs` (`median_error` is at most 0.10), `law_extrapolates` (`extrapolation_error` is at most 0.20) and `frontier_matches_law` (the two exponents are within 0.10 of each other).

Press **Run analyse.py**, then look at `results/law.png` and `results/report.md`. Kaplan and others concluded that model size should grow much faster than data, about $C^{0.73}$. Hoffmann and others matched each run's learning-rate schedule to its length and found about $C^{0.5}$: grow both equally. Their 70-billion-parameter Chinchilla, trained on over four times as much data, beat a model four times its size. Which does your world prefer?
--- starter
"""Fit the scaling law, test it, and use it to spend a compute budget.

    python analyse.py   # reads results/runs.json; writes results/verdict.json, results/report.md and results/law.png
"""
import json

import numpy as np

from scaling import fit_law, fit_power_law, optimal_exponent, optimal_size, predict


def frontier(runs, min_runs=3):
    """The compute-optimal runs: for every compute budget C = N * D shared by at least `min_runs` runs, the run with
    the lowest loss, in order of increasing C."""
    # TODO
    raise NotImplementedError('frontier')


def verdict(runs):
    """The numbers and checks for the report (see the step's instructions)."""
    # TODO
    raise NotImplementedError('verdict')


def report(runs, v):
    yes = lambda ok: 'yes' if ok else '**no**'
    pct = lambda x: f'{100 * x:.1f}%'
    law = v['law']
    lines = [
        f"Fitted to all {len(runs)} runs: L = {law['E']:.3f} + {law['A']:.2f} / N^{law['alpha']:.2f} + {law['B']:.2f} / D^{law['beta']:.2f}.",
        '',
        '| Budget C = N × D | Best model size | Best data size | Lowest loss | The law\'s choice of N |',
        '|---|---|---|---|---|',
    ]
    for n, d in v['frontier']:
        r = next(x for x in runs if x['N'] == n and x['D'] == d)
        lines.append(f"| {n * d:,} | {n} | {d} | {r['loss']:.4f} | {optimal_size(law, n * d)[0]:.0f} |")
    lines += [
        '',
        f"With a budget C, the best model size grows like C^{v['frontier_exponent']:.2f} in these runs, and like C^{v['predicted_exponent']:.2f} according "
        f"to the law. Kaplan and others (2020) found about C^0.73 for language models; Hoffmann and others (2022) found about C^0.5.",
        '',
        '| Claim | Holds? |',
        '|---|---|',
        f"| With plenty of data, loss falls as a power law in model size (exponent {v['size_exponent']:.2f}, R² {v['size_r2']:.3f}) | {yes(v['power_law_in_size'])} |",
        f"| With a big model, loss falls as a power law in data (exponent {v['data_exponent']:.2f}, R² {v['data_r2']:.3f}) | {yes(v['power_law_in_data'])} |",
        f"| One law fits every run (median error {pct(v['median_error'])}, worst {pct(v['max_error'])}) | {yes(v['law_fits_all_runs'])} |",
        f"| Fitted to small runs, it predicts the {v['extrapolated_runs']} largest (median error {pct(v['extrapolation_error'])}) | {yes(v['law_extrapolates'])} |",
        f"| The law's compute-optimal model size matches the best runs (exponent {v['predicted_exponent']:.2f} against {v['frontier_exponent']:.2f}) | {yes(v['frontier_matches_law'])} |",
    ]
    return '\n'.join(lines) + '\n'


def plot(runs, v, path='results/law.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    law = v['law']
    N = np.array([r['N'] for r in runs], dtype=float)
    D = np.array([r['D'] for r in runs], dtype=float)
    L = np.array([r['loss'] for r in runs])
    fig, (comp, parity) = plt.subplots(1, 2, figsize=(9.5, 4))
    points = comp.scatter(N * D, L, c=np.log2(N), cmap='viridis', s=18)
    front = np.array([[n * d, next(r['loss'] for r in runs if r['N'] == n and r['D'] == d)] for n, d in v['frontier']])
    comp.plot(front[:, 0], front[:, 1], '-', color='C3', lw=2, label='best run for each budget')
    budgets = np.geomspace((N * D).min(), (N * D).max(), 60)
    best = [predict(law, *optimal_size(law, c)) for c in budgets]
    comp.plot(budgets, best, ':', color='k', label="the law's best loss")
    comp.set(xscale='log', yscale='log', xlabel='compute C = N × D', ylabel='test loss', title='Spending a budget')
    fig.colorbar(points, ax=comp, label='log2 of model size N')
    comp.legend(fontsize=8)
    lo, hi = L.min() * 0.8, L.max() * 1.2
    parity.plot([lo, hi], [lo, hi], ':', color='grey')
    parity.scatter(L, predict(law, N, D), s=14, label='fitted to all runs')
    corner = (N >= N.max() / 2) & (D >= D.max() / 2)
    parity.scatter(L[corner], predict(v['small_law'], N[corner], D[corner]), marker='x', s=40, color='C3', label='fitted to small runs only')
    parity.set(xscale='log', yscale='log', xlabel='actual loss', ylabel='predicted loss', title='How good is the law?', xlim=(lo, hi), ylim=(lo, hi))
    parity.legend(fontsize=8)
    ticks = [t for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8) if lo <= t <= hi]
    comp.set_yticks(ticks)
    parity.set_xticks(ticks)
    parity.set_yticks(ticks)
    for axis in (comp.yaxis, parity.xaxis, parity.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        axis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    with open('results/runs.json') as f:
        runs = json.load(f)['runs']
    v = verdict(runs)
    with open('results/verdict.json', 'w') as f:
        json.dump(v, f, indent=1)
    text = report(runs, v)
    with open('results/report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    plot(runs, v)
    print(text)


if __name__ == '__main__':
    main()
--- hint
Make arrays first: `N = np.array([r['N'] for r in runs], dtype=float)`, and the same for `D` and `L`. Then masks pick out runs, for example `D == D.max()` or `(N <= N.max() / 4) & (D <= D.max() / 4)`.
--- hint
For the frontier exponent use `fit_power_law([r['N'] * r['D'] for r in front], [r['N'] for r in front])[0]`. If the best size doubles every time the budget quadruples, the exponent is 0.5.
--- tests
import json
import os

import numpy as np
import pytest

from analyse import frontier, verdict
from scaling import predict

LAW = {'E': 0.02, 'A': 2.0, 'B': 3.0, 'alpha': 0.5, 'beta': 0.5}
SIZES, DATA = [8, 16, 32, 64, 128], [64, 128, 256, 512, 1024]


def runs(law=LAW, bump=None):
    out = []
    for n in SIZES:
        for d in DATA:
            loss = float(predict(law, n, d))
            if bump:
                loss *= bump(n, d)
            out.append({'N': n, 'D': d, 'loss': loss, 'ridges': [0.01]})
    return out


def test_frontier():
    rs = [{'N': 1, 'D': 8, 'loss': 0.5}, {'N': 2, 'D': 4, 'loss': 0.4}, {'N': 4, 'D': 2, 'loss': 0.6},
          {'N': 2, 'D': 8, 'loss': 0.3}, {'N': 4, 'D': 4, 'loss': 0.2}]
    assert frontier(rs) == [rs[1]], 'only the budget 8 has at least 3 runs, and its best run has N = 2'
    assert frontier(rs, min_runs=2) == [rs[1], rs[4]], 'in order of increasing budget'


def test_a_perfect_law_passes():
    v = verdict(runs())
    assert abs(v['law']['alpha'] - 0.5) < 1e-9 and abs(v['law']['beta'] - 0.5) < 1e-9 and v['median_error'] < 1e-9
    assert v['size_r2'] > 0.99 and v['data_r2'] > 0.98 and abs(v['predicted_exponent'] - 0.5) < 1e-9
    assert v['extrapolated_runs'] == 4 and v['extrapolation_error'] < 1e-6, 'runs with N >= 64 and D >= 512, predicted from N <= 32 and D <= 256'
    assert [list(p) for p in v['frontier']] == [[32, 64], [32, 128], [64, 128], [64, 256], [128, 256]], 'budgets from 2,048 (the first with 3 runs) to 32,768'
    for check in ('power_law_in_size', 'power_law_in_data', 'law_fits_all_runs', 'law_extrapolates', 'frontier_matches_law'):
        assert v[check], check
    json.dumps(v)


def test_the_checks_can_fail():
    wobble = lambda n, d: np.exp(0.6 * np.sin(1.7 * np.log2(n) * np.log2(d)))
    v = verdict(runs(bump=wobble))
    assert not v['law_fits_all_runs'] and not v['law_extrapolates']
    assert not (v['power_law_in_size'] and v['power_law_in_data'])


def test_the_report_was_written():
    if not os.path.exists('results/verdict.json'):
        pytest.fail('No verdict yet: run experiment.py, then press "Run analyse.py", then run the tests again.')
    with open('results/report.md', encoding='utf-8') as f:
        text = f.read()
    assert '| Claim |' in text and os.path.exists('results/law.png')
