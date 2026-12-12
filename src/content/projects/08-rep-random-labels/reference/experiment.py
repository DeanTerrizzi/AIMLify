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
    if name.startswith('labels-'):
        return X, corrupt_labels(y, float(name.split('-')[1]), seed=seed), X_test, y_test
    if name == 'shuffled-pixels':
        return shuffle_pixels(X, seed), y, shuffle_pixels(X_test, seed), y_test
    if name == 'random-pixels':
        return random_pixels(X, seed), y, random_pixels(X_test, seed + 1), y_test
    if name == 'gaussian':
        return gaussian_inputs(X, seed), y, gaussian_inputs(X_test, seed + 1), y_test
    raise ValueError(f'unknown condition {name!r}')


def run_condition(name, data, seed=0, weight_decay=0.0, max_epochs=MAX_EPOCHS):
    """Train a fresh MLP(64, HIDDEN, 10, seed) on one condition's training data, then measure it.

    Returns {'name', 'weight_decay', 'epochs_to_fit', 'train_acc', 'test_acc', 'curve'}, where curve is the
    training accuracy after each epoch."""
    X, y, X_test, y_test = data
    model = MLP(X.shape[1], HIDDEN, 10, seed=seed)
    history = fit(model, X, y, max_epochs=max_epochs, weight_decay=weight_decay, seed=seed)
    return {
        'name': name,
        'weight_decay': weight_decay,
        'epochs_to_fit': history['epochs_to_fit'],
        'train_acc': model.accuracy(X, y),
        'test_acc': model.accuracy(X_test, y_test),
        'curve': history['train_acc'],
    }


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
