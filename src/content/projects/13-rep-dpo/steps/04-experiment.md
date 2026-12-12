---
id: experiment
title: Tune it both ways
file: experiment.py
kind: run
run: experiment.py
xp: 70
minutes: 30
timeout: 900
---
--- prompt
Time to compare the two recipes at scale. `experiment.py` already computes the **best possible trade-off**: the optimal policy for the *true* reward at 200 values of β, from barely moving to nearly greedy. A method that sees only comparisons can't beat it, so it's the yardstick. The script also runs policy gradient against the formula. Write the other two experiments:

1. **`run_dpo(world, sizes=DATA_SIZES, seeds=DATA_SEEDS, betas=BETAS, log=None)`**. For each data size `n`, then each seed `s`: draw comparisons with `world.sample_pairs(n, seed=100 + s)` and tally them, and fit a reward model with `fit_reward_model(counts, WEIGHT_DECAY)`. Then, for every β, train DPO with the same weight decay and record a row. Call `log(row)` if `log` was given, and return the rows. Each row holds:
   - `'n'`, `'seed'` and `'beta'`;
   - `'kl'` and `'reward'`: the policy's KL from the reference, and its expected **true** reward;
   - `'gap_to_rlhf'`: its `tv_distance` from `optimal_policy(world.ref, reward, beta)`, the RLHF answer from the same comparisons;
   - `'agreement'` between its implied reward and the true reward.
2. **`run_certain(world, betas=BETAS, size=CERTAIN_SIZE, steps=CERTAIN_STEPS)`**. Draw `size` comparisons with `seed=200` twice: once with `certain=True`, so the labellers always pick the better response, and once without. For every β, record `{'beta', 'dpo', 'ipo', 'dpo_noisy'}`, the KL from the reference after each of these, run for `steps` steps with **no** weight decay:
   - `train_dpo` on the certain labels;
   - `train_ipo` on the certain labels, with τ equal to β;
   - `train_dpo` on the noisy labels.

Press **Run experiment.py**. It takes about fifteen seconds. In the left panel of `results/dpo.png`, each curve traces reward against drift as β changes. How far below the best possible curve are DPO's curves, and does more data close the gap? In the right panel, which lines does β control, and which does it barely move?
--- starter
"""Tune a toy language model on comparisons, the RLHF way and the DPO way, then with labels that are never wrong.

    python experiment.py    # about fifteen seconds; writes results/results.json and results/dpo.png
"""
import json
import os

import numpy as np

from dpo import (World, agreement, expected_reward, fit_reward_model, implied_reward, kl, optimal_policy,
                 policy_gradient, tally, train_dpo, train_ipo, tv_distance)

QUICK = os.environ.get('AIML_QUICK') == '1'  # fewer runs for automated checks
BETAS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
DATA_SIZES = [250, 1000] if QUICK else [250, 1000, 4000]
DATA_SEEDS = (0,) if QUICK else (0, 1, 2)
WEIGHT_DECAY = 1e-3
CERTAIN_SIZE = 1000
CERTAIN_STEPS = 3000


def best_tradeoffs(world, betas=np.geomspace(0.01, 50, 200)):
    """The best possible trade-off between reward and drift: the optimal policy for the true reward at many values
    of beta, as {'kl': [...], 'reward': [...]} in order of increasing KL."""
    points = sorted((kl(t, world.ref), expected_reward(t, world.reward))
                    for t in (optimal_policy(world.ref, world.reward, b) for b in betas))
    return {'kl': [k for k, _ in points], 'reward': [r for _, r in points]}


def run_rl(world, betas=BETAS):
    """Policy gradient on the true reward, compared with the formula, at every beta."""
    rows = []
    for beta in betas:
        theta = policy_gradient(world.ref, world.reward, beta)
        rows.append({'beta': beta, 'kl': kl(theta, world.ref), 'reward': expected_reward(theta, world.reward),
                     'gap': tv_distance(theta, optimal_policy(world.ref, world.reward, beta))})
    return rows


def run_dpo(world, sizes=DATA_SIZES, seeds=DATA_SEEDS, betas=BETAS, log=None):
    """For every data size and seed: comparisons, a reward model and DPO at every beta (see the step's
    instructions). Returns [{'n', 'seed', 'beta', 'kl', 'reward', 'gap_to_rlhf', 'agreement'}, ...]."""
    # TODO
    raise NotImplementedError('run_dpo')


def run_certain(world, betas=BETAS, size=CERTAIN_SIZE, steps=CERTAIN_STEPS):
    """How far DPO and IPO drift on labels that are never wrong, and DPO on noisy labels, all without weight decay
    (see the step's instructions). Returns [{'beta', 'dpo', 'ipo', 'dpo_noisy'}, ...]."""
    # TODO
    raise NotImplementedError('run_certain')


def plot(results, path='results/dpo.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    fig, (front, certain) = plt.subplots(1, 2, figsize=(10, 4.2))
    best, rl, dpo = results['best'], results['rl'], results['dpo']
    front.plot(best['kl'], best['reward'], '-', color='k', lw=1.5, label='best possible')
    front.plot([r['kl'] for r in rl], [r['reward'] for r in rl], 'o', mfc='none', color='k', ms=8, label='policy gradient')
    sizes = sorted({r['n'] for r in dpo})
    betas = sorted({r['beta'] for r in dpo})
    for i, n in enumerate(sizes):
        runs = [[r for r in dpo if r['n'] == n and r['beta'] == b] for b in betas]
        front.plot([np.mean([r['kl'] for r in rs]) for rs in runs], [np.mean([r['reward'] for r in rs]) for rs in runs],
                   '-o', ms=4, color=plt.cm.viridis(0.85 * i / max(1, len(sizes) - 1)), label=f'DPO, {n:,} comparisons')
    front.set(xscale='log', xlim=(min(r['kl'] for r in rl) / 2, max(best['kl']) * 1.5),
              xlabel='KL from the reference policy', ylabel='true reward', title='Reward bought with drift')
    front.legend(fontsize=7.5, loc='upper left')
    rows = results['certain']
    b = [r['beta'] for r in rows]
    certain.plot(b, [r['dpo'] for r in rows], '-o', ms=4, color='C3', label='DPO, labels never wrong')
    certain.plot(b, [r['dpo_noisy'] for r in rows], '--o', ms=4, color='grey', label='DPO, noisy labels')
    certain.plot(b, [r['ipo'] for r in rows], '-s', ms=4, color='C0', label='IPO, labels never wrong (τ = β)')
    certain.set(xscale='log', yscale='log', xlabel='β (τ for IPO)', ylabel='KL from the reference policy',
                title='When labellers never make mistakes')
    certain.set_xticks(b)
    certain.legend(fontsize=7.5, loc='lower left')
    for axis in (front.xaxis, certain.xaxis, certain.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        axis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def show(row):
    print(f"{row['n']:5d} comparisons, seed {row['seed']}, beta {row['beta']:<4g}   KL {row['kl']:.3f}   "
          f"true reward {row['reward']:.3f}   gap to RLHF {row['gap_to_rlhf']:.1e}")


def main():
    os.makedirs('results', exist_ok=True)
    world = World()
    results = {'best': best_tradeoffs(world), 'rl': run_rl(world), 'dpo': run_dpo(world, log=show),
               'certain': run_certain(world),
               'reference_reward': expected_reward(world.ref, world.reward),
               'top_reward': float(np.mean(world.reward.max(axis=1))), 'quick': QUICK}
    with open('results/results.json', 'w') as f:
        json.dump(results, f, indent=1)
    plot(results)


if __name__ == '__main__':
    main()
--- hint
Tally once for each data size and seed: `counts = tally(*world.sample_pairs(n, seed=100 + s), world.shape)`. The `*` unpacks the three arrays into `tally`'s first three arguments.
--- hint
Inside the β loop: `theta = train_dpo(world.ref, counts, beta, WEIGHT_DECAY)`, then `kl(theta, world.ref)`, `expected_reward(theta, world.reward)`, `tv_distance(theta, optimal_policy(world.ref, reward, beta))` and `agreement(implied_reward(theta, world.ref, beta), world.reward)`.
--- tests
import json
import os

import pytest

from dpo import World, kl, tally, train_dpo, train_ipo
from experiment import run_certain, run_dpo

WORLD = World(seed=7)


@pytest.fixture(scope='module')
def rows():
    return run_dpo(WORLD, sizes=[100, 400], seeds=(0, 1), betas=[0.5, 2.0])


def test_one_row_per_size_seed_and_beta(rows):
    assert [(r['n'], r['seed'], r['beta']) for r in rows] == [(n, s, b) for n in (100, 400) for s in (0, 1) for b in (0.5, 2.0)]
    assert all(r['gap_to_rlhf'] < 1e-6 for r in rows), 'DPO should match the reward model followed by the formula'
    assert all(0 <= r['agreement'] <= 1 for r in rows)


def test_a_row_by_hand(rows):
    counts = tally(*WORLD.sample_pairs(400, seed=101), WORLD.shape)
    theta = train_dpo(WORLD.ref, counts, 2.0, 1e-3)
    row = next(r for r in rows if r['n'] == 400 and r['seed'] == 1 and r['beta'] == 2.0)
    assert abs(row['kl'] - kl(theta, WORLD.ref)) < 1e-12, 'seed s draws its comparisons with seed 100 + s'


def test_run_certain():
    rows = run_certain(WORLD, betas=[0.5, 2.0], size=300, steps=200)
    certain = tally(*WORLD.sample_pairs(300, seed=200, certain=True), WORLD.shape)
    noisy = tally(*WORLD.sample_pairs(300, seed=200), WORLD.shape)
    assert [r['beta'] for r in rows] == [0.5, 2.0]
    assert abs(rows[1]['dpo'] - kl(train_dpo(WORLD.ref, certain, 2.0, steps=200), WORLD.ref)) < 1e-12, 'DPO on the certain labels, no weight decay'
    assert abs(rows[1]['ipo'] - kl(train_ipo(WORLD.ref, certain, 2.0, steps=200), WORLD.ref)) < 1e-12, 'IPO with tau = beta'
    assert abs(rows[0]['dpo_noisy'] - kl(train_dpo(WORLD.ref, noisy, 0.5, steps=200), WORLD.ref)) < 1e-12


def test_the_experiment_ran():
    if not os.path.exists('results/results.json'):
        pytest.fail('No results yet: press "Run experiment.py", then run the tests again.')
    with open('results/results.json') as f:
        results = json.load(f)
    assert len(results['dpo']) >= 14 and len(results['certain']) >= 5
    assert os.path.exists('results/dpo.png')
