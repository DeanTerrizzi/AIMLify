"""Sweep the number of random features through the interpolation threshold, over several seeds.

    python sweep.py     # about ten seconds; writes results/sweep.json and results/double_descent.png
"""
import json
import os

import numpy as np

from ddescent import D, RandomFeatures, make_data, min_norm_fit, mse, ridge_fit, smallest_singular_value

QUICK = os.environ.get('AIML_QUICK') == '1'  # fewer seeds for automated checks
N_TRAIN = 100
N_TEST = 2000
NOISE = 0.3
RIDGE = 1e-2
SEEDS = 3 if QUICK else 5
PS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 98, 100, 102, 105, 110, 120, 140, 170, 200, 300, 400, 600, 800, 1200]
KEYS = ('train', 'test', 'ridge_test', 'norm', 'smin')


def run_one(seed, ps=PS, n_train=N_TRAIN, n_test=N_TEST, noise=NOISE, lam=RIDGE):
    """Every model size for one seed: {'train', 'test', 'ridge_test', 'norm', 'smin'}, each a list with one value per p."""
    X, y = make_data(n_train, noise, seed)
    X_test, y_test = make_data(n_test, noise, 1000 + seed)
    features = RandomFeatures(D, max(ps), seed)
    out = {k: [] for k in KEYS}
    for p in ps:
        Z, Z_test = features.transform(X, p), features.transform(X_test, p)
        w = min_norm_fit(Z, y)
        out['train'].append(mse(y, Z @ w))
        out['test'].append(mse(y_test, Z_test @ w))
        out['ridge_test'].append(mse(y_test, Z_test @ ridge_fit(Z, y, lam)))
        out['norm'].append(float(np.linalg.norm(w)))
        out['smin'].append(smallest_singular_value(Z))
    return out


def summarise(runs):
    """The median across seeds of every list in KEYS."""
    return {k: np.median([run[k] for run in runs], axis=0).tolist() for k in KEYS}


def plot(summary, path='results/double_descent.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ps = np.array(summary['ps'])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ps, summary['test'], 'o-', ms=3, label='minimum-norm fit')
    ax1.plot(ps, summary['ridge_test'], 's-', ms=3, label=f'ridge, lambda = {summary["ridge"]:g}')
    ax1.plot(ps, np.maximum(summary['train'], 1e-3), '--', color='grey', label='training error (drawn at 0.001 once it reaches zero)')
    ax1.axvline(summary['n_train'], color='black', lw=0.8, ls=':')
    ax1.set(xscale='log', yscale='log', xlabel='number of random features p', ylabel='mean squared error', title='Test error against model size')
    ax1.legend(fontsize=8)
    ax2.plot(ps, summary['norm'], 'o-', ms=3, label='norm of w')
    ax2.plot(ps, summary['smin'], 's-', ms=3, label='smallest singular value of Z')
    ax2.axvline(summary['n_train'], color='black', lw=0.8, ls=':')
    ax2.set(xscale='log', yscale='log', xlabel='number of random features p', title='Why the peak happens')
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs('results', exist_ok=True)
    runs = [run_one(seed) for seed in range(SEEDS)]
    summary = summarise(runs)
    summary.update({'ps': PS, 'n_train': N_TRAIN, 'noise': NOISE, 'ridge': RIDGE, 'seeds': SEEDS, 'quick': QUICK})
    with open('results/sweep.json', 'w') as f:
        json.dump(summary, f, indent=1)
    plot(summary)
    peak = int(np.argmax(summary['test']))
    print(f'Peak test error {summary["test"][peak]:.2f} at p = {PS[peak]} (n = {N_TRAIN})')


if __name__ == '__main__':
    main()
