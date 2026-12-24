---
id: imp
title: Find winning tickets
file: experiment.py
kind: run
run: experiment.py
xp: 80
minutes: 40
timeout: 900
---
--- prompt
Now the experiment. Iterative magnitude pruning with rewinding works in rounds:

1. train the network from its starting values $\theta_0$;
2. prune a fraction of the surviving weights, the ones with the smallest *trained* magnitudes;
3. **rewind** the survivors to their values in $\theta_0$, and go back to 1.

The network a round trains is that round's **ticket**. To test whether the starting values matter, and not just which weights survive, every round also trains two controls with the same number of weights in each layer:

- **`reinit`**: the ticket's mask on a **new random start**, `MLP(sizes, seed=1000 + r)` in round `r`. Same structure, different starting values.
- **`one_shot`**: a mask cut in one go from the trained **full** network, keeping as many of its largest weights in each layer as the ticket has (`keep_largest(W, int(mask.sum()))`), then rewound to $\theta_0$. It's far cheaper, because finding the mask takes one training run instead of one for every round.

Write **`run_imp(data, rounds, epochs, rates, sizes, seed, threshold, log=None)`**:

- make `model = MLP(sizes, seed=seed)`, save `initial = model.state()`, and start with masks of ones;
- each round: rewind the model to `initial` with the current masks; train it with `train(model, masks, data, epochs, seed=seed, threshold=threshold)`; keep a copy of its trained weights (in round 0, those are the full network's); train the two controls with the same `train` arguments; then prune the ticket's trained weights with `rates` to get the next round's masks;
- in round 0 nothing has been pruned, so `one_shot` is simply the ticket's result;
- for each round, append `{'round', 'remaining', 'ticket', 'one_shot', 'reinit', 'curve'}`, where the three results go through `summarise`, `remaining` is the fraction left *before* this round's pruning, and `curve` is the ticket's validation accuracy at each evaluation. Call `log(entry)` if `log` was given.

In round 1, the one-shot mask and the iterative mask are identical: pruning once from the trained full network is exactly what round 0 did. So the two results must match exactly. The tests check this, and it catches a lot of mistakes.

Press **Run experiment.py**. It trains 20 networks in about half a minute. Then look at `results/lottery.png`: where does each line start to fall?
--- starter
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
    # TODO
    raise NotImplementedError('run_imp')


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
--- hint
The loop body starts with `rewind(model, initial, masks)`, then `ticket = train(model, masks, data, epochs, seed=seed, threshold=threshold)` and `trained = [W.copy() for W in model.W]`. It ends with `masks = prune(trained, masks, rates)`.
--- hint
Keep round 0's trained weights as `dense`. In later rounds, the one-shot control is `shot_masks = [keep_largest(W, int(m.sum())) for W, m in zip(dense, masks)]` on a fresh `MLP(sizes, seed=seed)`, rewound to `initial` with `shot_masks` and then trained.
--- tests
import json
import os

import numpy as np
import pytest

from experiment import run_imp
from ticket import MLP, load_digits_split, prune, rewind, train

DATA = load_digits_split()
SIZES, RATES = (64, 20, 10), (0.5, 0.25)
ARGS = dict(rounds=3, epochs=2, rates=RATES, sizes=SIZES, seed=0, threshold=0.5)


@pytest.fixture(scope='module')
def rounds():
    return run_imp(DATA, **ARGS)


def same(a, b):
    return all(a[k] == b[k] for k in ('test_acc', 'stop_iteration', 'reach_iteration'))


def test_each_round_prunes_the_survivors(rounds):
    assert [r['round'] for r in rounds] == [0, 1, 2]
    counts, expected = [64 * 20, 20 * 10], []
    for _ in range(3):
        expected.append(sum(counts) / (64 * 20 + 20 * 10))
        counts = [c - int(round(rate * c)) for c, rate in zip(counts, RATES)]
    assert np.allclose([r['remaining'] for r in rounds], expected), 'remaining is measured before each round prunes a fraction of the survivors'
    for r in rounds:
        assert {'ticket', 'one_shot', 'reinit', 'curve'} <= set(r)
        assert {'test_acc', 'stop_iteration', 'reach_iteration'} <= set(r['ticket']) and 'history' not in r['ticket']


def test_tickets_are_rewound_to_their_starting_values(rounds):
    model = MLP(SIZES, seed=0)
    initial = model.state()
    masks = [np.ones_like(W) for W in model.W]
    full = train(model, masks, DATA, 2, seed=0, threshold=0.5)
    assert same(rounds[0]['ticket'], full), 'round 0 trains the full network from its starting values'
    masks = prune(model.W, masks, RATES)
    rewind(model, initial, masks)
    assert same(rounds[1]['ticket'], train(model, masks, DATA, 2, seed=0, threshold=0.5)), 'prune the trained weights, then rewind the survivors to their values before training'


def test_the_controls(rounds):
    assert same(rounds[0]['one_shot'], rounds[0]['ticket']), 'in round 0 nothing is pruned yet'
    assert same(rounds[1]['one_shot'], rounds[1]['ticket']), 'pruning the full network once gives the same mask as round 1 of iterative pruning'
    model = MLP(SIZES, seed=0)
    train(model, [np.ones_like(W) for W in model.W], DATA, 2, seed=0, threshold=0.5)
    masks = prune(model.W, [np.ones_like(W) for W in model.W], RATES)
    control = MLP(SIZES, seed=1001)
    assert same(rounds[1]['reinit'], train(control, masks, DATA, 2, seed=0, threshold=0.5)), "round 1's control is MLP(sizes, seed=1001) with round 1's masks"
    assert len(rounds[2]['curve']) == 2 * 12 // 4, "curve is the ticket's validation accuracy at each evaluation"


def test_the_experiment_ran():
    if not os.path.exists('results/results.json'):
        pytest.fail('No results yet: press "Run experiment.py", then run the tests again.')
    with open('results/results.json') as f:
        rounds = json.load(f)['rounds']
    assert rounds[0]['remaining'] == 1.0 and rounds[0]['ticket']['test_acc'] > 0.9, 'the full network should learn the digits well'
    assert all(a['remaining'] > b['remaining'] for a, b in zip(rounds, rounds[1:]))
    assert os.path.exists('results/lottery.png')
