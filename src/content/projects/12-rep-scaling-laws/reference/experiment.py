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
    X_val, y_val = world.sample(VAL_SIZE, seed=99)
    datasets = [world.sample(max(data_sizes), seed=10 + s) for s in seeds]
    runs = []
    for N in sizes:
        for D in data_sizes:
            losses, ridges = [], []
            for X, y in datasets:
                beta, ridge = train(X[:D, :N], y[:D], X_val[:, :N], y_val)
                losses.append(world.test_loss(beta))
                ridges.append(ridge)
            run = {'N': N, 'D': D, 'loss': float(np.mean(losses)), 'ridges': ridges}
            runs.append(run)
            if log:
                log(run)
    return runs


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
