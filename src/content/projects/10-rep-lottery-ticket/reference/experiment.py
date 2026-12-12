"""Iterative magnitude pruning with rewinding (Frankle and Carbin, 2019), and its two controls.

    python experiment.py    # about half a minute; writes results/results.json and results/lottery.png
"""
import json
import os

import numpy as np

from ticket import MLP, keep_largest, load_digits_split, prune, remaining, rewind, train

QUICK = os.environ.get('AIML_QUICK') == '1'  # fewer rounds and epochs for automated checks
SIZES = (64, 300, 100, 10)
RATES = (0.5, 0.5, 0.25)  # each round removes half of each hidden layer's survivors and a quarter of the output layer's
ROUNDS = 4 if QUICK else 7
EPOCHS = 8 if QUICK else 15
THRESHOLD = 0.95
SEED = 0


def summarise(result):
    """The numbers from one training run, without its history."""
    return {k: result[k] for k in ('test_acc', 'stop_iteration', 'reach_iteration')}


def run_imp(data, rounds=ROUNDS, epochs=EPOCHS, rates=RATES, sizes=SIZES, seed=SEED, threshold=THRESHOLD, log=None):
    """Iterative magnitude pruning with rewinding, and two controls at every level of sparsity.

    Round r trains three networks with the same mask: the winning ticket (the original initialisation, rewound),
    'one_shot' (a mask pruned in one go from the trained full network, rewound) and 'reinit' (the ticket's mask
    on a new random initialisation, MLP(sizes, seed=1000 + r)). Then it prunes the ticket's trained weights.
    Returns one dict per round: {'round', 'remaining', 'ticket', 'one_shot', 'reinit', 'curve'}, where the three
    results are summarise()d and 'curve' is the ticket's validation accuracy at each evaluation. If `log` is
    given, it's called with each round's dict as soon as the round is done."""
    model = MLP(sizes, seed=seed)
    initial = model.state()
    masks = [np.ones_like(W) for W in model.W]
    dense, out = None, []
    for r in range(rounds):
        rewind(model, initial, masks)
        ticket = train(model, masks, data, epochs, seed=seed, threshold=threshold)
        trained = [W.copy() for W in model.W]
        if r == 0:
            dense = trained
        control = MLP(sizes, seed=1000 + r)
        reinit = train(control, masks, data, epochs, seed=seed, threshold=threshold)
        if r == 0:
            one_shot = ticket
        else:
            shot_masks = [keep_largest(W, int(m.sum())) for W, m in zip(dense, masks)]
            other = MLP(sizes, seed=seed)
            rewind(other, initial, shot_masks)
            one_shot = train(other, shot_masks, data, epochs, seed=seed, threshold=threshold)
        entry = {'round': r, 'remaining': remaining(masks), 'ticket': summarise(ticket), 'one_shot': summarise(one_shot),
                 'reinit': summarise(reinit), 'curve': [h['val_acc'] for h in ticket['history']]}
        out.append(entry)
        if log:
            log(entry)
        masks = prune(trained, masks, rates)
    return out


def plot(rounds, path='results/lottery.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    pct = [100 * r['remaining'] for r in rounds]
    series = [('ticket', 'winning ticket', '-o'), ('one_shot', 'one-shot pruning', '--s'), ('reinit', 'same mask, new random start', ':^')]
    fig, (acc, speed) = plt.subplots(1, 2, figsize=(9.5, 4))
    reached = [r[k]['reach_iteration'] for r in rounds for k, _, _ in series if r[k]['reach_iteration'] is not None]
    top = max(reached) if reached else 1.0
    for n, (key, label, style) in enumerate(series):
        colour = f'C{n}'
        acc.plot(pct, [r[key]['test_acc'] for r in rounds], style, color=colour, label=label)
        its = [r[key]['reach_iteration'] for r in rounds]
        speed.plot([p for p, i in zip(pct, its) if i is not None], [i for i in its if i is not None], style, color=colour)
        missing = [p for p, i in zip(pct, its) if i is None]
        speed.plot(missing, [top * (1.1 + 0.05 * n)] * len(missing), 'x', color=colour, markersize=8, mew=2)
    speed.axhspan(top * 1.06, top * 1.24, color='grey', alpha=0.1, lw=0)
    speed.text(pct[0], top * 1.215, ' never reached', va='top', fontsize=8, color='grey')
    acc.set(ylabel='test accuracy (at early stopping)', title='How accurate?')
    speed.set(ylabel=f'iterations to {100 * THRESHOLD:g}% validation accuracy', title='How fast?')
    for ax in (acc, speed):
        ax.set_xscale('log')
        ax.set_xticks(pct)
        ax.set_xticklabels([f'{p:.0f}' if p >= 10 else f'{p:.1f}' for p in pct])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.invert_xaxis()
        ax.set_xlabel('weights remaining (%)')
    acc.legend(fontsize=8, loc='lower left')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def show(entry):
    t, s, n = entry['ticket'], entry['one_shot'], entry['reinit']
    print(f"{100 * entry['remaining']:6.2f}% left   ticket {t['test_acc']:.3f}   one-shot {s['test_acc']:.3f}   new start {n['test_acc']:.3f}")


def main():
    os.makedirs('results', exist_ok=True)
    data = load_digits_split()
    rounds = run_imp(data, log=show)
    out = {'rounds': rounds, 'sizes': list(SIZES), 'rates': list(RATES), 'epochs': EPOCHS, 'threshold': THRESHOLD,
           'n_train': len(data['y_train']), 'quick': QUICK}
    with open('results/results.json', 'w') as f:
        json.dump(out, f, indent=1)
    plot(rounds)


if __name__ == '__main__':
    main()
