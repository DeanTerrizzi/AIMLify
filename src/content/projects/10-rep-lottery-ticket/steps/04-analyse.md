---
id: analyse
title: Did the tickets win?
file: analyse.py
kind: run
run: analyse.py
xp: 70
minutes: 35
---
--- prompt
Frankle and Carbin claimed that:

1. Dense networks contain **winning tickets**: subnetworks a small fraction of the size that, trained from their original starting values, match the full network's test accuracy.
2. Tickets that keep a moderate fraction of the weights **learn faster** than the full network.
3. The **starting values matter**: the same structure from a new random start ends up less accurate.
4. **Iterative** pruning finds smaller winning tickets than pruning in one shot.

`report` is written for you. Write:

1. **`mean_gap(rounds, a, b)`**: the mean of `r[a]['test_acc'] - r[b]['test_acc']` over the given rounds, or `None` for an empty list.
2. **`verdict(data)`**. Round 0 is the full network, and the other rounds are pruned. Return a dict with:
   - `dense_acc`, the full network's test accuracy;
   - `sparsest`, the last round's `remaining`, and `sparsest_ticket_acc`, `sparsest_one_shot_acc` and `sparsest_reinit_acc`, that round's three test accuracies;
   - `smallest_matching`: the smallest `remaining` among the pruned rounds whose ticket scores at least `dense_acc - 0.01`, or `None`;
   - `ticket_reach`: the median `reach_iteration` of the tickets in pruned rounds with `remaining` between 0.1 and 0.6 inclusive, counting `None` (never reached) as infinitely slow. Also `dense_reach`, the full network's. Report either one as `None` if it's infinite or there were no such rounds;
   - `reinit_gap`: `mean_gap` of ticket over reinit for the pruned rounds with `remaining` at most 0.1, and `one_shot_gap`: ticket over one-shot for the rounds with `remaining` at most 0.05;
   - four booleans, one per claim: `ticket_matches_dense` (`smallest_matching` is at most 0.1), `ticket_learns_faster` (the tickets' median is strictly below the full network's), `reinit_is_worse` (`reinit_gap` is at least 0.03) and `iterative_beats_one_shot` (`one_shot_gap` is at least 0.01). A check whose number is `None` fails.

Press **Run analyse.py** and read `results/report.md`. Then write your verdict. Keep in mind that later work found the method changes for deeper networks trained with larger learning rates: rewinding all the way to the start stops working, and you rewind to a point early in training instead (Frankle and others, 2020). Some studies found that random restarts did as well as tickets (Liu and others, 2019). What about your setup might explain the difference?
--- starter
"""Turn the paper's claims into checks that could fail, and write the verdict.

    python analyse.py   # reads results/results.json; writes results/verdict.json and results/report.md
"""
import json
from statistics import median


def mean_gap(rounds, a, b):
    """The mean of (a's test accuracy - b's test accuracy) over the given rounds, or None if there are none."""
    # TODO
    raise NotImplementedError('mean_gap')


def verdict(data):
    """The numbers and checks for the report (see the step's instructions)."""
    # TODO
    raise NotImplementedError('verdict')


def report(data, v):
    yes = lambda ok: 'yes' if ok else '**no**'
    pct = lambda x: f'{100 * x:.1f}%'
    its = lambda i: 'never' if i is None else f'{i:g}'
    pts = lambda g: 'no rounds that sparse' if g is None else f'{100 * g:.1f} points'
    goal = f"{100 * data['threshold']:g}%"
    rows = [f'| Weights left | Ticket | One-shot | New start | Ticket at {goal} | New start at {goal} |', '|---|---|---|---|---|---|']
    for r in data['rounds']:
        t, s, n = r['ticket'], r['one_shot'], r['reinit']
        rows.append(f"| {pct(r['remaining'])} | {t['test_acc']:.3f} | {s['test_acc']:.3f} | {n['test_acc']:.3f} | {its(t['reach_iteration'])} | {its(n['reach_iteration'])} |")
    smallest = 'none did' if v['smallest_matching'] is None else f"the smallest had {pct(v['smallest_matching'])}"
    checks = [
        '',
        '| Claim | Holds? |',
        '|---|---|',
        f"| A ticket with at most 10% of the weights is within a point of the full network ({smallest}) | {yes(v['ticket_matches_dense'])} |",
        f"| Tickets with 10–60% of the weights learn faster than the full network (iteration {its(v['ticket_reach'])} against {its(v['dense_reach'])}) | {yes(v['ticket_learns_faster'])} |",
        f"| The same masks on a new random start do worse at 10% of the weights or fewer ({pts(v['reinit_gap'])}) | {yes(v['reinit_is_worse'])} |",
        f"| Iterative pruning beats one-shot pruning at 5% of the weights or fewer ({pts(v['one_shot_gap'])}) | {yes(v['iterative_beats_one_shot'])} |",
    ]
    sizes = '-'.join(str(s) for s in data['sizes'])
    intro = (f"A {sizes} network on {data['n_train']} training digits, pruned for {len(data['rounds']) - 1} rounds. Test accuracy is "
             f"measured where early stopping would have stopped; speed is the first iteration with {goal} validation accuracy.")
    return '\n'.join([intro, ''] + rows + checks) + '\n'


def main():
    with open('results/results.json') as f:
        data = json.load(f)
    v = verdict(data)
    with open('results/verdict.json', 'w') as f:
        json.dump(v, f, indent=1)
    text = report(data, v)
    with open('results/report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
--- hint
`statistics.median` copes with `float('inf')`: replace each `None` with it before taking the median, and turn an infinite answer back into `None` before returning, because JSON has no infinity.
--- hint
Split the rounds with `dense, pruned = rounds[0], rounds[1:]`. Then `smallest_matching` is `min` of `[r['remaining'] for r in pruned if r['ticket']['test_acc'] >= dense_acc - 0.01]`, or `None` if that list is empty.
--- tests
import json
import os

import pytest

from analyse import mean_gap, verdict


def rnd(remaining, ticket, one_shot, reinit, reach, reinit_reach=None):
    res = lambda acc, it: {'test_acc': acc, 'stop_iteration': 100, 'reach_iteration': it}
    return {'round': 0, 'remaining': remaining, 'ticket': res(ticket, reach), 'one_shot': res(one_shot, reach), 'reinit': res(reinit, reinit_reach), 'curve': []}


def data(rounds):
    return {'rounds': rounds, 'sizes': [64, 300, 100, 10], 'rates': [0.5, 0.5, 0.25], 'epochs': 15, 'threshold': 0.95, 'n_train': 600}


GOOD = [rnd(1.0, 0.950, 0.950, 0.968, 48, 24), rnd(0.5, 0.964, 0.964, 0.969, 36, 84), rnd(0.25, 0.960, 0.959, 0.962, 40, 152),
        rnd(0.13, 0.969, 0.969, 0.934, 32), rnd(0.068, 0.965, 0.949, 0.880, 32), rnd(0.035, 0.958, 0.926, 0.788, 52),
        rnd(0.019, 0.954, 0.834, 0.523, 88)]


def test_mean_gap():
    expected = ((0.965 - 0.880) + (0.958 - 0.788) + (0.954 - 0.523)) / 3
    assert abs(mean_gap(GOOD[4:], 'ticket', 'reinit') - expected) < 1e-12
    assert mean_gap([], 'ticket', 'reinit') is None


def test_a_result_like_the_paper_passes():
    v = verdict(data(GOOD))
    assert v['dense_acc'] == 0.950 and v['sparsest'] == 0.019 and v['sparsest_reinit_acc'] == 0.523
    assert v['smallest_matching'] == 0.019, 'every pruned ticket is within a point of 0.950, and the smallest keeps 1.9% of the weights'
    assert v['ticket_reach'] == 36 and v['dense_reach'] == 48, 'the median of 36, 40 and 32, against 48'
    assert abs(v['one_shot_gap'] - ((0.958 - 0.926) + (0.954 - 0.834)) / 2) < 1e-12
    assert v['ticket_matches_dense'] and v['ticket_learns_faster'] and v['reinit_is_worse'] and v['iterative_beats_one_shot']
    json.dumps(v, allow_nan=False)


def test_the_checks_can_fail():
    bad = [rnd(1.0, 0.97, 0.97, 0.97, 30, 30), rnd(0.5, 0.95, 0.95, 0.95, None, 40), rnd(0.25, 0.94, 0.94, 0.95, 60, 50),
           rnd(0.08, 0.90, 0.91, 0.89, None), rnd(0.04, 0.85, 0.86, 0.84, None)]
    v = verdict(data(bad))
    assert v['smallest_matching'] is None and v['ticket_reach'] is None and v['dense_reach'] == 30
    assert not (v['ticket_matches_dense'] or v['ticket_learns_faster'] or v['reinit_is_worse'] or v['iterative_beats_one_shot'])
    few = verdict(data(bad[:3]))
    assert few['reinit_gap'] is None and few['one_shot_gap'] is None and not few['reinit_is_worse'], 'with no rounds that sparse, the check fails'
    json.dumps(v, allow_nan=False)
    json.dumps(few, allow_nan=False)


def test_the_report_was_written():
    if not os.path.exists('results/verdict.json'):
        pytest.fail('No verdict yet: run experiment.py, then press "Run analyse.py", then run the tests again.')
    with open('results/report.md', encoding='utf-8') as f:
        text = f.read()
    assert '| Weights left |' in text and '| Claim |' in text
