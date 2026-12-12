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
    rows = []
    for n in sizes:
        for seed in seeds:
            counts = tally(*world.sample_pairs(n, seed=100 + seed), world.shape)
            reward = fit_reward_model(counts, WEIGHT_DECAY)
            for beta in betas:
                theta = train_dpo(world.ref, counts, beta, WEIGHT_DECAY)
                row = {'n': n, 'seed': seed, 'beta': beta, 'kl': kl(theta, world.ref),
                       'reward': expected_reward(theta, world.reward),
                       'gap_to_rlhf': tv_distance(theta, optimal_policy(world.ref, reward, beta)),
                       'agreement': agreement(implied_reward(theta, world.ref, beta), world.reward)}
                rows.append(row)
                if log:
                    log(row)
    return rows


def run_certain(world, betas=BETAS, size=CERTAIN_SIZE, steps=CERTAIN_STEPS):
    """How far DPO and IPO drift on labels that are never wrong, and DPO on noisy labels, all without weight decay
    (see the step's instructions). Returns [{'beta', 'dpo', 'ipo', 'dpo_noisy'}, ...]."""
    certain = tally(*world.sample_pairs(size, seed=200, certain=True), world.shape)
    noisy = tally(*world.sample_pairs(size, seed=200), world.shape)
    rows = []
    for beta in betas:
        rows.append({'beta': beta,
                     'dpo': kl(train_dpo(world.ref, certain, beta, steps=steps), world.ref),
                     'ipo': kl(train_ipo(world.ref, certain, beta, steps=steps), world.ref),
                     'dpo_noisy': kl(train_dpo(world.ref, noisy, beta, steps=steps), world.ref)})
    return rows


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
