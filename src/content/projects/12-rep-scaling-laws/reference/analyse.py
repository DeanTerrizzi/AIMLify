"""Fit the scaling law, test it, and use it to spend a compute budget.

    python analyse.py   # reads results/runs.json; writes results/verdict.json, results/report.md and results/law.png
"""
import json

import numpy as np

from scaling import fit_law, fit_power_law, optimal_exponent, optimal_size, predict


def frontier(runs, min_runs=3):
    """The compute-optimal runs: for every compute budget C = N * D shared by at least `min_runs` runs, the run with
    the lowest loss, in order of increasing C."""
    by_compute = {}
    for r in runs:
        by_compute.setdefault(r['N'] * r['D'], []).append(r)
    return [min(rs, key=lambda r: r['loss']) for c, rs in sorted(by_compute.items()) if len(rs) >= min_runs]


def verdict(runs):
    """The numbers and checks for the report (see the step's instructions)."""
    N = np.array([r['N'] for r in runs], dtype=float)
    D = np.array([r['D'] for r in runs], dtype=float)
    L = np.array([r['loss'] for r in runs])
    law = fit_law(N, D, L)
    rel = np.abs(predict(law, N, D) / L - 1)
    floor = lambda x: np.maximum(x - law['E'], 1e-12)
    top_d, top_n = D == D.max(), N == N.max()
    size_exp, _, size_r2 = fit_power_law(N[top_d], floor(L[top_d]))
    data_exp, _, data_r2 = fit_power_law(D[top_n], floor(L[top_n]))
    box = (N <= N.max() / 4) & (D <= D.max() / 4)
    corner = (N >= N.max() / 2) & (D >= D.max() / 2)
    small = fit_law(N[box], D[box], L[box])
    extrapolation = float(np.median(np.abs(predict(small, N[corner], D[corner]) / L[corner] - 1)))
    front = frontier(runs)
    frontier_exp = fit_power_law([r['N'] * r['D'] for r in front], [r['N'] for r in front])[0]
    predicted_exp = optimal_exponent(law)
    return {
        'law': law,
        'median_error': float(np.median(rel)),
        'max_error': float(rel.max()),
        'size_exponent': size_exp,
        'size_r2': size_r2,
        'data_exponent': data_exp,
        'data_r2': data_r2,
        'small_law': small,
        'extrapolation_error': extrapolation,
        'extrapolated_runs': int(corner.sum()),
        'frontier': [[r['N'], r['D']] for r in front],
        'frontier_exponent': frontier_exp,
        'predicted_exponent': predicted_exp,
        'power_law_in_size': size_r2 >= 0.98,
        'power_law_in_data': data_r2 >= 0.95,
        'law_fits_all_runs': float(np.median(rel)) <= 0.10,
        'law_extrapolates': extrapolation <= 0.20,
        'frontier_matches_law': abs(frontier_exp - predicted_exp) <= 0.10,
    }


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
