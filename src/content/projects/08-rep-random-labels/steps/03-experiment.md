---
id: experiment
title: Memorise everything
file: experiment.py
kind: run
run: experiment.py
xp: 80
minutes: 40
timeout: 900
---
--- prompt
Time for the experiment. `experiment.py` trains a fresh network on each of ten conditions until it classifies every training image correctly, or gives up after 300 epochs:

- the true labels, then labels corrupted at 20%, 40%, 60%, 80% and 100%;
- fully random labels again, this time **with weight decay**, the kind of explicit regularisation usually credited with preventing overfitting;
- true labels with **shuffled pixels**, **random pixels** and pure **Gaussian** noise as inputs.

The list of conditions, the plot and the saving are written for you. Write:

1. **`make_condition(name, X, y, X_test, y_test, seed=0)`**, which returns `(X, y, X_test, y_test)` for one condition:
   - `'labels-0.4'` corrupts 40% of the **training** labels with `corrupt_labels(y, 0.4, seed=seed)`, and leaves the test labels true, so test accuracy still measures real learning;
   - `'shuffled-pixels'` applies the same `shuffle_pixels(..., seed)` to training and test images;
   - `'random-pixels'` uses `random_pixels` with `seed` for the training images and `seed + 1` for the test images;
   - `'gaussian'` replaces the images with `gaussian_inputs`, again with `seed` and `seed + 1`;
   - any other name raises `ValueError`.
2. **`run_condition(name, data, seed=0, weight_decay=0.0, max_epochs=MAX_EPOCHS)`**: train a fresh `MLP(64, HIDDEN, 10, seed=seed)` with `fit(model, X, y, max_epochs=max_epochs, weight_decay=weight_decay, seed=seed)`, and return a dictionary with `name`, `weight_decay`, `epochs_to_fit`, the final `train_acc` and `test_acc`, and `curve`, the list of training accuracies after each epoch.

Press **Run experiment.py**. It takes about half a minute. Then look at `results/curves.png`: which conditions are memorised fastest, and why might that be?
--- starter
"""Can a small network memorise labels that mean nothing? Train it on true labels, on partly and fully random
labels, and on inputs with the information destroyed, until it classifies every training image correctly.

    python experiment.py    # about half a minute; writes results/results.json and results/curves.png
"""
import json
import os

import numpy as np

from memorise import MLP, corrupt_labels, fit, gaussian_inputs, load_digits_split, random_pixels, shuffle_pixels

QUICK = os.environ.get('AIML_QUICK') == '1'  # fewer conditions and epochs for automated checks
MAX_EPOCHS = 150 if QUICK else 300
HIDDEN = 256
FRACTIONS = [0.0, 0.5, 1.0] if QUICK else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
WEIGHT_DECAY = 5e-4


def make_condition(name, X, y, X_test, y_test, seed=0):
    """The (X, y, X_test, y_test) for one condition.

    'labels-0.4' corrupts 40% of the training labels and leaves the test labels true; 'shuffled-pixels' applies one
    pixel permutation to training and test images alike; 'random-pixels' permutes every image separately;
    'gaussian' replaces every training and test image with noise. Labels are untouched in the last three."""
    # TODO
    raise NotImplementedError('make_condition')


def run_condition(name, data, seed=0, weight_decay=0.0, max_epochs=MAX_EPOCHS):
    """Train a fresh MLP(64, HIDDEN, 10, seed) on one condition's training data, then measure it.

    Returns {'name', 'weight_decay', 'epochs_to_fit', 'train_acc', 'test_acc', 'curve'}, where curve is the
    training accuracy after each epoch."""
    # TODO
    raise NotImplementedError('run_condition')


def conditions():
    """(name, weight decay) for every run."""
    runs = [(f'labels-{f:g}', 0.0) for f in FRACTIONS]
    runs.append(('labels-1', WEIGHT_DECAY))
    runs += [('shuffled-pixels', 0.0), ('random-pixels', 0.0), ('gaussian', 0.0)]
    return runs


def plot(results, path='results/curves.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for r in results:
        label = r['name'] + (' + weight decay' if r['weight_decay'] else '')
        style = ':' if r['weight_decay'] else ('--' if not r['name'].startswith('labels-') else '-')
        ax.plot(range(1, len(r['curve']) + 1), r['curve'], style, label=label)
    ax.set(xlabel='epoch', ylabel='training accuracy', title='How fast does it memorise?', ylim=(0, 1.02))
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs('results', exist_ok=True)
    X, y, X_test, y_test = load_digits_split()
    results = []
    for name, wd in conditions():
        r = run_condition(name, make_condition(name, X, y, X_test, y_test), weight_decay=wd)
        results.append(r)
        print(f"{name:16s} wd={wd:<6g} fitted after {r['epochs_to_fit']} epochs, test accuracy {r['test_acc']:.3f}")
    out = {'results': results, 'max_epochs': MAX_EPOCHS, 'hidden': HIDDEN, 'n_train': len(y), 'quick': QUICK}
    with open('results/results.json', 'w') as f:
        json.dump(out, f, indent=1)
    plot(results)


if __name__ == '__main__':
    main()
--- hint
Parse the corruption level from the name with `float(name.split('-')[1])`. For the label conditions only the training labels change, so return `X, corrupt_labels(y, fraction, seed=seed), X_test, y_test`.
--- hint
In `run_condition`, unpack `X, y, X_test, y_test = data`, train, then use `model.accuracy(X, y)` and `model.accuracy(X_test, y_test)`. The curve is `history['train_acc']`.
--- tests
import json
import os

import numpy as np
import pytest

from experiment import make_condition, run_condition
from memorise import corrupt_labels, shuffle_pixels

rng = np.random.default_rng(0)
X, y = rng.random((40, 64)), rng.integers(0, 10, 40)
Xt, yt = rng.random((20, 64)), rng.integers(0, 10, 20)


def test_label_conditions_only_touch_training_labels():
    a, b, c, d = make_condition('labels-0.4', X, y, Xt, yt, seed=3)
    assert a is X or np.array_equal(a, X)
    assert np.array_equal(b, corrupt_labels(y, 0.4, seed=3)), "use corrupt_labels(y, fraction, seed=seed)"
    assert np.array_equal(c, Xt) and np.array_equal(d, yt), 'test data stays true, so test accuracy measures real learning'


def test_input_conditions():
    a, b, c, d = make_condition('shuffled-pixels', X, y, Xt, yt, seed=2)
    assert np.allclose(a, shuffle_pixels(X, 2)) and np.allclose(c, shuffle_pixels(Xt, 2)), 'one permutation for training and test images'
    assert np.array_equal(b, y) and np.array_equal(d, yt)
    a, b, c, d = make_condition('random-pixels', X, y, Xt, yt, seed=0)
    assert np.allclose(np.sort(a, axis=1), np.sort(X, axis=1)) and not np.allclose(a, X)
    a, b, c, d = make_condition('gaussian', X, y, Xt, yt, seed=0)
    assert a.shape == X.shape and c.shape == Xt.shape and not np.allclose(a[:20], c), 'training and test noise must differ'
    with pytest.raises(ValueError):
        make_condition('upside-down', X, y, Xt, yt)


def test_run_condition_reports_everything():
    data = (rng.normal(size=(60, 64)), rng.integers(0, 10, 60), rng.normal(size=(30, 64)), rng.integers(0, 10, 30))
    r = run_condition('labels-1', data, seed=0, max_epochs=200)
    assert {'name', 'weight_decay', 'epochs_to_fit', 'train_acc', 'test_acc', 'curve'} <= set(r)
    assert r['epochs_to_fit'] is not None and r['train_acc'] == 1.0, 'a 256-unit network memorises 60 random points'
    assert len(r['curve']) == r['epochs_to_fit'] and r['curve'][-1] == 1.0
    assert 0.0 <= r['test_acc'] <= 1.0


def _results():
    if not os.path.exists('results/results.json'):
        pytest.fail('No results yet: press "Run experiment.py", then run the tests again.')
    with open('results/results.json') as f:
        return json.load(f)['results']


def test_the_experiment_ran():
    results = _results()
    clean = next(r for r in results if r['name'] == 'labels-0' and r['weight_decay'] == 0)
    assert clean['epochs_to_fit'] is not None and clean['test_acc'] > 0.9, 'with true labels the network should learn digits well'
    assert any(r['weight_decay'] > 0 for r in results) and any(r['name'] == 'gaussian' for r in results)
    assert os.path.exists('results/curves.png')
