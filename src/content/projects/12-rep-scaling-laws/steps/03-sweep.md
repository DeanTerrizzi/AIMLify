---
id: sweep
title: Train 49 models
file: experiment.py
kind: run
run: experiment.py
xp: 70
minutes: 30
timeout: 900
---
--- prompt
A scaling law needs data: a grid of runs. You'll train every model size from 8 to 512 features on every data size from 64 to 4,096 examples, 49 combinations. Each one is trained on two independent samples of data and the two losses are averaged, which smooths out the luck of the draw.

Write **`run_grid(world, sizes=SIZES, data_sizes=DATA_SIZES, seeds=SEEDS, log=None)`**:

- draw one validation set, `X_val, y_val = world.sample(VAL_SIZE, seed=99)`, and one training set per seed `s` with `world.sample(max(data_sizes), seed=10 + s)`;
- for every `N` in `sizes`, then every `D` in `data_sizes`: for each training set, train on its first `D` rows and first `N` columns with `train(X[:D, :N], y[:D], X_val[:, :N], y_val)`, and measure `world.test_loss(beta)`;
- record `{'N', 'D', 'loss', 'ridges'}`, where `loss` is the mean test loss over the seeds and `ridges` lists the penalty each seed chose. Call `log(run)` if `log` was given, and return the list of runs.

Taking the first `D` rows of one big sample means each data size contains the smaller ones. That's like reading further into the same dataset, and it makes the curves smoother than fresh samples would.

Press **Run experiment.py**. It takes about twenty seconds. In `results/curves.png`, on log-log axes, which lines are straight, and where do they bend?
--- starter
"""Train a model of every size on every amount of data.

    python experiment.py    # about twenty seconds; writes results/runs.json and results/curves.png
"""
import json
import os

import numpy as np

from scaling import World, train

QUICK = os.environ.get('AIML_QUICK') == '1'  # a smaller grid for automated checks
SIZES = [8, 16, 32, 64, 128] if QUICK else [8, 16, 32, 64, 128, 256, 512]
DATA_SIZES = [64, 128, 256, 512, 1024] if QUICK else [64, 128, 256, 512, 1024, 2048, 4096]
SEEDS = (0,) if QUICK else (0, 1)
VAL_SIZE = 1000


def run_grid(world, sizes=SIZES, data_sizes=DATA_SIZES, seeds=SEEDS, log=None):
    """Train one model for every model size N, data size D and data seed (see the step's instructions).
    Returns [{'N', 'D', 'loss', 'ridges'}, ...], N by N and then D by D."""
    # TODO
    raise NotImplementedError('run_grid')


def plot(runs, path='results/curves.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    sizes = sorted({r['N'] for r in runs})
    data_sizes = sorted({r['D'] for r in runs})
    loss = {(r['N'], r['D']): r['loss'] for r in runs}
    fig, (by_n, by_d) = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    for i, D in enumerate(data_sizes):
        by_n.plot(sizes, [loss[(N, D)] for N in sizes], '-o', ms=3, color=plt.cm.viridis(i / max(1, len(data_sizes) - 1)), label=f'D = {D}')
    for i, N in enumerate(sizes):
        by_d.plot(data_sizes, [loss[(N, D)] for D in data_sizes], '-o', ms=3, color=plt.cm.plasma(i / max(1, len(sizes) - 1)), label=f'N = {N}')
    by_n.set(xscale='log', yscale='log', xlabel='model size N (features)', ylabel='test loss', title='Bigger models, each line one data size')
    by_d.set(xscale='log', xlabel='data size D (examples)', title='More data, each line one model size')
    plain = FuncFormatter(lambda v, _: f'{v:g}')
    by_n.yaxis.set_major_formatter(plain)
    by_n.yaxis.set_minor_formatter(plain)
    by_n.legend(fontsize=7)
    by_d.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def show(run):
    print(f"N = {run['N']:4d}   D = {run['D']:5d}   test loss {run['loss']:.4f}")


def main():
    os.makedirs('results', exist_ok=True)
    world = World()
    runs = run_grid(world, log=show)
    out = {'runs': runs, 'decay': world.decay, 'noise': world.noise, 'seeds': len(SEEDS), 'quick': QUICK}
    with open('results/runs.json', 'w') as f:
        json.dump(out, f, indent=1)
    plot(runs)


if __name__ == '__main__':
    main()
--- hint
Draw the data once, before the loops: `datasets = [world.sample(max(data_sizes), seed=10 + s) for s in seeds]`. Drawing it again inside the loops would be slow, and the data sizes would no longer be nested.
--- hint
Inside the two loops, `for X, y in datasets:` collect `world.test_loss(beta)` and the chosen penalty from each, then append `{'N': N, 'D': D, 'loss': float(np.mean(losses)), 'ridges': ridges}`.
--- tests
import json
import os

import numpy as np
import pytest

from experiment import run_grid
from scaling import World, train

WORLD = World(features=64)


@pytest.fixture(scope='module')
def runs():
    return run_grid(WORLD, sizes=[4, 16], data_sizes=[32, 128], seeds=(0, 1))


def test_one_run_per_size_and_data_size(runs):
    assert [(r['N'], r['D']) for r in runs] == [(4, 32), (4, 128), (16, 32), (16, 128)]
    assert all(len(r['ridges']) == 2 for r in runs), 'one penalty per data seed'


def test_the_loss_is_the_mean_over_seeds(runs):
    X_val, y_val = WORLD.sample(1000, seed=99)
    losses = []
    for s in (0, 1):
        X, y = WORLD.sample(128, seed=10 + s)
        beta, _ = train(X[:32, :16], y[:32], X_val[:, :16], y_val)
        losses.append(WORLD.test_loss(beta))
    run = next(r for r in runs if r['N'] == 16 and r['D'] == 32)
    assert abs(run['loss'] - np.mean(losses)) < 1e-12, "train on the first D rows and N columns of each seed's sample, then average"


def test_more_helps(runs):
    loss = {(r['N'], r['D']): r['loss'] for r in runs}
    assert loss[(16, 128)] < loss[(4, 128)] and loss[(16, 128)] < loss[(16, 32)]


def test_the_experiment_ran():
    if not os.path.exists('results/runs.json'):
        pytest.fail('No results yet: press "Run experiment.py", then run the tests again.')
    with open('results/runs.json') as f:
        runs = json.load(f)['runs']
    assert len(runs) >= 25 and len({r['N'] for r in runs}) >= 5
    assert os.path.exists('results/curves.png')
