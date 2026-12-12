---
id: sweep
title: Sweep through the threshold
file: sweep.py
kind: run
run: sweep.py
xp: 80
minutes: 40
timeout: 600
---
--- prompt
Now the experiment. `sweep.py` trains on $n = 100$ noisy points and tests on 2,000 fresh ones, for 26 model sizes from 5 to 1,200 features, packed closely around $p = n$, and repeats everything for five seeds. The plotting and saving are written for you.

Write **`run_one(seed, ps, n_train, n_test, noise, lam)`**. It runs every model size for one seed and returns a dictionary of lists, each with one value per entry of `ps`:

- `train` and `test`: the mean squared errors of the **minimum-norm** fit on the training and test data;
- `ridge_test`: the test error of a **ridge** fit with `lam`;
- `norm`: the norm $\|w\|$ of the minimum-norm fit;
- `smin`: the smallest singular value of the training feature matrix.

Use `make_data(n_train, noise, seed)` for the training data and `make_data(n_test, noise, 1000 + seed)` for the test data, so the two never share points. Draw one `RandomFeatures(D, max(ps), seed)` per seed, and use its first `p` features for each size.

Then write **`summarise(runs)`**. Given the list of per-seed dictionaries, it returns a dictionary with the **median** across seeds for each key in `KEYS`, as plain lists of floats so they can be saved as JSON. Near the threshold the test error is heavy-tailed: one unlucky seed can be a hundred times worse than the others, and a mean would be dominated by it.

Press **Run sweep.py** (about ten seconds) and open `results/double_descent.png`. Does it match the prediction you wrote down?
--- starter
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
    # TODO
    raise NotImplementedError('run_one')


def summarise(runs):
    """The median across seeds of every list in KEYS."""
    # TODO
    raise NotImplementedError('summarise')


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
--- hint
Inside `run_one`, make the data and the features once, then loop `for p in ps:`. Compute `Z = features.transform(X, p)` and `Z_test = features.transform(X_test, p)`, fit `w = min_norm_fit(Z, y)`, and append one number to each of the five lists.
--- hint
For `summarise`, `np.median([run[key] for run in runs], axis=0)` gives the median at every model size, and `.tolist()` turns it into a plain list.
--- tests
import json
import os

import numpy as np
import pytest

from ddescent import D, RandomFeatures, make_data, min_norm_fit, mse, ridge_fit
from sweep import run_one, summarise


def test_run_one_returns_a_value_per_size():
    ps = [10, 40, 60, 120]
    out = run_one(0, ps=ps, n_train=40, n_test=200)
    assert all(len(out[k]) == len(ps) for k in ('train', 'test', 'ridge_test', 'norm', 'smin'))
    assert out['train'][0] > 1e-3, 'with fewer features than points, the training error stays above zero'
    assert out['train'][2] < 1e-12 and out['train'][3] < 1e-12, 'once p >= n, the minimum-norm fit interpolates the training data'
    assert out['norm'][1] > out['norm'][0] and out['norm'][1] > out['norm'][3], 'the norm of w is largest at the threshold'


def test_run_one_follows_the_recipe():
    X, y = make_data(40, 0.3, 2)
    X_test, y_test = make_data(100, 0.3, 1002)
    features = RandomFeatures(D, 80, 2)
    Z, Z_test = features.transform(X, 30), features.transform(X_test, 30)
    out = run_one(2, ps=[30, 80], n_train=40, n_test=100, noise=0.3, lam=0.01)
    assert abs(out['test'][0] - mse(y_test, Z_test @ min_norm_fit(Z, y))) < 1e-9, 'test data comes from make_data(n_test, noise, 1000 + seed)'
    assert abs(out['ridge_test'][0] - mse(y_test, Z_test @ ridge_fit(Z, y, 0.01))) < 1e-9, 'the ridge fit uses lam'
    assert out == run_one(2, ps=[30, 80], n_train=40, n_test=100, noise=0.3, lam=0.01), 'the same seed must give the same results'


def test_summarise_takes_medians():
    runs = [
        {'train': [1.0], 'test': [1.0], 'ridge_test': [0.5], 'norm': [1.0], 'smin': [0.1]},
        {'train': [2.0], 'test': [100.0], 'ridge_test': [0.6], 'norm': [3.0], 'smin': [0.2]},
        {'train': [3.0], 'test': [2.0], 'ridge_test': [0.7], 'norm': [2.0], 'smin': [0.3]},
    ]
    s = summarise(runs)
    assert np.allclose(s['test'], [2.0]) and np.allclose(s['norm'], [2.0]) and np.allclose(s['ridge_test'], [0.6]), 'one wild seed must not drag the summary'
    json.dumps(s)


def _summary():
    if not os.path.exists('results/sweep.json'):
        pytest.fail('No results yet: press "Run sweep.py", then run the tests again.')
    with open('results/sweep.json') as f:
        return json.load(f)


def test_the_sweep_peaks_at_the_threshold():
    s = _summary()
    peak = s['ps'][int(np.argmax(s['test']))]
    assert 80 <= peak <= 125, f'the minimum-norm test error should peak near p = n = 100, not at p = {peak}'
    assert max(s['test']) > 5 * min(s['test']), 'the peak should stand far above the rest of the curve'
    assert os.path.exists('results/double_descent.png')
