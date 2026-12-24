---
id: analyse
title: What did it prove?
file: analyse.py
kind: run
run: analyse.py
xp: 70
minutes: 35
---
--- prompt
Now turn the paper's claims into checks that could fail. Zhang and others claimed that:

1. Networks **memorise** randomly labelled data, and even pure noise, perfectly.
2. Random labels take only a **small constant factor** longer to fit than true ones.
3. Test accuracy falls **steadily** as more labels are corrupted, down to chance.
4. **Explicit regularisation**, such as weight decay, doesn't stop the network memorising random labels.
5. Random **inputs** are memorised faster than random **labels** on real images. The authors suggest that this is because noise images lie further apart than real images of the same class do, so they're easier to separate.

`find` and the report are written. Write:

1. **`spearman(xs, ys)`**: Spearman's rank correlation for two equal-length lists without ties. Replace each value by its rank (0 for the smallest), then compute the Pearson correlation of the two lists of ranks.
2. **`verdict(data)`**, which returns:
   - `slowdown`: the epochs to fit `labels-1` divided by the epochs to fit `labels-0` (both without weight decay), or `None` if either never fitted;
   - `test_by_fraction`: `[fraction, test accuracy]` pairs for the label conditions without weight decay, by increasing fraction;
   - five booleans, one per claim: `everything_memorised` (every run fitted), `small_slowdown` (`slowdown` is at most 10), `test_falls_to_chance` (the Spearman correlation between fraction and test accuracy is below −0.9, and the test accuracy at fraction 1 is at most 0.15), `weight_decay_does_not_stop_it` (the weight-decayed `labels-1` run fitted), and `noise_inputs_fit_faster` (`gaussian` fitted in fewer epochs than `labels-1`).

Press **Run analyse.py** and read `results/report.md`. Then write your verdict. One thing to think about: the paper used convolutional networks, which rely on neighbouring pixels. Your network is fully connected. What does that mean for the shuffled-pixels result?
--- starter
"""Turn the paper's claims into checks that could fail, and write the verdict.

    python analyse.py   # reads results/results.json; writes results/verdict.json and results/report.md
"""
import json


def find(results, name, weight_decay=0.0):
    """The result with this name and weight decay."""
    for r in results:
        if r['name'] == name and r['weight_decay'] == weight_decay:
            return r
    raise KeyError(f'{name} (weight decay {weight_decay})')


def spearman(xs, ys):
    """Spearman's rank correlation of two equal-length lists without ties (the correlation of their ranks)."""
    # TODO
    raise NotImplementedError('spearman')


def verdict(data):
    """The numbers and checks for the report (see the step's instructions)."""
    # TODO
    raise NotImplementedError('verdict')


def report(data, v):
    yes = lambda ok: 'yes' if ok else '**no**'
    rows = ['| Condition | Epochs to memorise | Test accuracy |', '|---|---|---|']
    for r in data['results']:
        name = r['name'] + (f" + weight decay {r['weight_decay']:g}" if r['weight_decay'] else '')
        epochs = r['epochs_to_fit'] if r['epochs_to_fit'] is not None else f"not within {data['max_epochs']}"
        rows.append(f"| {name} | {epochs} | {r['test_acc']:.3f} |")
    slow = f"{v['slowdown']:.1f} times as many epochs" if v['slowdown'] else 'random labels were never fitted'
    checks = [
        '',
        '| Claim | Holds? |',
        '|---|---|',
        f"| The network memorises every condition, even random labels and pure noise | {yes(v['everything_memorised'])} |",
        f"| Random labels take only a small constant factor longer ({slow}) | {yes(v['small_slowdown'])} |",
        f"| Test accuracy falls steadily with label noise, to chance at 100% | {yes(v['test_falls_to_chance'])} |",
        f"| Weight decay doesn't stop it memorising random labels | {yes(v['weight_decay_does_not_stop_it'])} |",
        f"| Random inputs are memorised faster than random labels | {yes(v['noise_inputs_fit_faster'])} |",
    ]
    intro = f"A {data['hidden']}-unit network on {data['n_train']} training images, trained until every training image was classified correctly."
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
To rank a list, sort the positions by value: `order = sorted(range(n), key=lambda k: xs[k])`; the item at `order[r]` has rank `r`. With ranks `rx` and `ry`, Spearman's correlation is `sum((rx - m)(ry - m)) / sum((rx - m)^2)` with `m = (n - 1) / 2`, because both lists of ranks have the same spread.
--- hint
Collect the label runs with `[r for r in results if r['name'].startswith('labels-') and r['weight_decay'] == 0]`, and sort them by `float(r['name'][7:])`. The weight-decayed run is `find(results, 'labels-1', weight_decay)` with the largest weight decay in the results.
--- tests
import json
import os

import pytest

from analyse import spearman, verdict


def run(name, epochs, test, wd=0.0):
    return {'name': name, 'weight_decay': wd, 'epochs_to_fit': epochs, 'train_acc': 1.0 if epochs else 0.9, 'test_acc': test, 'curve': []}


def data(results):
    return {'results': results, 'max_epochs': 300, 'hidden': 256, 'n_train': 500}


GOOD = [run('labels-0', 15, 0.96), run('labels-0.5', 90, 0.55), run('labels-1', 100, 0.1), run('labels-1', 140, 0.09, wd=5e-4),
        run('shuffled-pixels', 18, 0.95), run('random-pixels', 60, 0.11), run('gaussian', 20, 0.1)]


def test_spearman():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [9, 4, 1, 0]) + 1) < 1e-12, 'only the order matters, not the spacing'
    assert abs(spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) - 0.8) < 1e-12


def test_a_result_like_the_paper_passes():
    v = verdict(data(GOOD))
    assert abs(v['slowdown'] - 100 / 15) < 1e-9
    assert [list(p) for p in v['test_by_fraction']] == [[0.0, 0.96], [0.5, 0.55], [1.0, 0.1]]
    assert v['everything_memorised'] and v['small_slowdown'] and v['test_falls_to_chance']
    assert v['weight_decay_does_not_stop_it'] and v['noise_inputs_fit_faster']
    json.dumps(v)


def test_the_checks_can_fail():
    bad = [run('labels-0', 10, 0.96), run('labels-0.5', 200, 0.97), run('labels-1', None, 0.3), run('labels-1', None, 0.2, wd=5e-4),
           run('shuffled-pixels', 18, 0.95), run('random-pixels', 60, 0.11), run('gaussian', 150, 0.1)]
    v = verdict(data(bad))
    assert v['slowdown'] is None
    assert not v['everything_memorised'] and not v['small_slowdown'] and not v['test_falls_to_chance']
    assert not v['weight_decay_does_not_stop_it'] and not v['noise_inputs_fit_faster']


def test_the_report_was_written():
    if not os.path.exists('results/verdict.json'):
        pytest.fail('No verdict yet: run experiment.py, then press "Run analyse.py", then run the tests again.')
    with open('results/report.md', encoding='utf-8') as f:
        text = f.read()
    assert '| Condition |' in text and '| Claim |' in text
