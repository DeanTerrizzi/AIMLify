---
id: train
title: Read handwritten digits
file: train.py
kind: run
run: train.py
xp: 100
minutes: 60
timeout: 900
---
--- prompt
Time to use your library for real. `train.py` trains a small network (64 inputs → 128 hidden units with ReLU → 10 classes) on scikit-learn's 1,797 handwritten digits: 8×8 greyscale images of the digits 0 to 9. Loading the data, building the model and plotting are done. You write the two functions every training script needs.

**`evaluate(model, X, y)`** returns `(loss, accuracy)`: the mean cross-entropy and the fraction of predictions (the `argmax` of the logits) that match `y`. Run it inside `with mg.no_grad():`, because evaluation needs no graph. Forgetting that wastes memory, and it's a classic cause of out-of-memory errors in real PyTorch code.

**`train(epochs, lr, batch_size, seed, log)`** is the loop at the heart of deep learning:

```text
for each epoch:
    model.train()
    for each mini-batch (xb, yb) from a DataLoader:
        loss = cross_entropy(model(Tensor(xb)), yb)
        zero the gradients → loss.backward() → optimiser step
    model.eval(); measure validation loss and accuracy
    remember a copy of the weights if this is the best validation accuracy so far
restore the best weights, then measure the test set exactly once
```

Use `Adam` with the given learning rate. Log one line per epoch with `log(...)` so you can watch it learn. Return `(model, history, metrics)`: `history` holds lists `train_loss`, `val_loss` and `val_accuracy` (one entry per epoch), and `metrics` matches the keys `main()` and the tests use. The docstring lists them.

Two habits that interviewers check for:

- **Model selection uses the validation set; the test set is touched once, at the very end.** Choosing the best epoch by test accuracy would quietly overfit to the test set.
- Keep a **copy** of the best weights (`model.state_dict()`), not a reference to tensors that keep changing.

Then press **Run train.py**. In about a minute it writes `results/metrics.json`, `results/model.npz` and `results/loss_curve.png`, and those go into your exported repository. A network you built from nothing but NumPy should reach **over 95%** test accuracy.

--- starter
"""Train a neural network, built on my own minigrad library, to read handwritten digits.

    python train.py      # about a minute; writes results/
"""
import json
import os
import time

import numpy as np

import minigrad as mg
from minigrad import nn, optim
from minigrad.data import DataLoader, train_test_split
from minigrad.functional import cross_entropy

QUICK = os.environ.get('AIML_QUICK') == '1'  # a shorter run for automated checks


def load_digits_data(seed=0):
    """8×8 images of handwritten digits (scikit-learn's copy of the UCI dataset), scaled to [0, 1].
    Returns (train, validation, test) splits of (X, y)."""
    from sklearn.datasets import load_digits

    digits = load_digits()
    X, y = digits.data / 16.0, digits.target
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, seed=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.15, seed=seed + 1)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def build_model(seed=0):
    return nn.Sequential(nn.Linear(64, 128, seed=seed), nn.ReLU(), nn.Linear(128, 10, seed=seed + 1))


def evaluate(model, X, y):
    """(mean cross-entropy loss, accuracy) of `model` on X, y, without building a graph."""
    # TODO
    raise NotImplementedError('evaluate')


def train(epochs=40, lr=3e-3, batch_size=64, seed=0, log=print):
    """Train with Adam, keep the weights from the epoch with the best validation accuracy.
    Returns (model, history, metrics) where
      history = {'train_loss': [...], 'val_loss': [...], 'val_accuracy': [...]}   (one entry per epoch)
      metrics = {'test_accuracy', 'test_accuracy_pct' (rounded to 1 decimal), 'test_loss',
                 'best_val_accuracy', 'epochs', 'parameters', 'train_examples', 'test_examples'}"""
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_digits_data(seed)
    model = build_model(seed)
    # TODO: an Adam optimiser, a shuffled DataLoader (seed=seed), the epoch loop, best-weights tracking,
    #       then restore the best weights and evaluate on the test set once.
    raise NotImplementedError('train')


def plot(history, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    epochs = range(1, len(history['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    ax1.plot(epochs, history['train_loss'], label='train')
    ax1.plot(epochs, history['val_loss'], label='validation')
    ax1.set_xlabel('epoch')
    ax1.set_ylabel('cross-entropy loss')
    ax1.legend()
    ax2.plot(epochs, [100 * a for a in history['val_accuracy']], color='tab:green')
    ax2.set_xlabel('epoch')
    ax2.set_ylabel('validation accuracy (%)')
    fig.suptitle('minigrad MLP on handwritten digits')
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    os.makedirs('results', exist_ok=True)
    start = time.time()
    model, history, metrics = train(epochs=12 if QUICK else 40)
    metrics['seconds'] = round(time.time() - start, 1)
    model.save('results/model.npz')
    with open('results/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    plot(history, 'results/loss_curve.png')
    print(f"\nTest accuracy: {metrics['test_accuracy']:.1%} with {metrics['parameters']:,} parameters ({metrics['seconds']} s).")
    print('Saved results/metrics.json, results/model.npz and results/loss_curve.png')


if __name__ == '__main__':
    main()

--- hint
`evaluate` in four lines: inside `with mg.no_grad():`, compute `logits = model(mg.Tensor(X))` and `loss = cross_entropy(logits, y).item()`. Outside the `with`, `accuracy = float((logits.data.argmax(axis=1) == y).mean())`. Return both.

--- hint
Set up before the loop: `opt = optim.Adam(model.parameters(), lr=lr)` and `loader = DataLoader(X_train, y_train, batch_size=batch_size, shuffle=True, seed=seed)`. Track `best_accuracy, best_state = -1.0, None`, and after each epoch's validation, save `model.state_dict()` (which returns copies) when the accuracy improves.

--- hint
After the loop: `model.load_state_dict(best_state)`, then `test_loss, test_accuracy = evaluate(model, X_test, y_test)`. Build `metrics` with the keys from the docstring: `parameters` is `model.num_parameters()`, and `train_examples` and `test_examples` are `len(X_train)` and `len(X_test)`. Run the script after the tests for `evaluate` pass: the last tests read the files it writes.

--- tests
import json
import os

import numpy as np
import pytest

import minigrad as mg
from minigrad import nn
from minigrad.functional import cross_entropy
from train import build_model, evaluate, load_digits_data, train

RESULTS = 'results/metrics.json'


def test_evaluate_reports_loss_and_accuracy():
    model = nn.Sequential(nn.Linear(3, 3, bias=False, seed=0))
    model.layers[0].weight.data[...] = np.eye(3) * 5
    X = np.eye(3)[[0, 1, 2, 1]]
    y = np.array([0, 1, 2, 0])
    loss, accuracy = evaluate(model, X, y)
    assert np.isclose(accuracy, 0.75), 'three of the four predictions (the argmax) are right'
    assert np.isclose(loss, cross_entropy(mg.Tensor(X @ (np.eye(3) * 5)), y).item())
    assert all(p.grad is None for p in model.parameters()), 'evaluation must not touch gradients'


def test_training_learns():
    _, history, metrics = train(epochs=2, seed=1, log=lambda *a, **k: None)
    assert len(history['train_loss']) == 2 and len(history['val_accuracy']) == 2
    assert history['train_loss'][1] < history['train_loss'][0], 'the training loss should fall'
    assert history['val_accuracy'][-1] > 0.7
    for key in ['test_accuracy', 'test_accuracy_pct', 'test_loss', 'best_val_accuracy', 'epochs', 'parameters', 'train_examples', 'test_examples']:
        assert key in metrics, f'metrics is missing "{key}"'
    assert metrics['parameters'] == 64 * 128 + 128 + 128 * 10 + 10


def _metrics():
    if not os.path.exists(RESULTS):
        pytest.fail('No results yet: press "Run train.py" to train your model, then run the tests again.')
    with open(RESULTS) as f:
        return json.load(f)


def test_your_training_run_reads_digits():
    m = _metrics()
    assert m['test_accuracy'] >= 0.95, f"test accuracy {m['test_accuracy']:.1%} is below 95%"
    assert m['test_examples'] == 360 and m['epochs'] >= 8


def test_saved_weights_reproduce_the_test_accuracy():
    m = _metrics()
    assert os.path.exists('results/model.npz'), 'run train.py to save the model'
    model = build_model().load('results/model.npz')
    _, _, (X_test, y_test) = load_digits_data()
    _, accuracy = evaluate(model, X_test, y_test)
    assert abs(accuracy - m['test_accuracy']) < 1e-9, 'the saved weights should give exactly the reported test accuracy'


def test_loss_curve_was_saved():
    assert os.path.exists('results/loss_curve.png'), 'run train.py to save the loss curve'
    with open('results/loss_curve.png', 'rb') as f:
        assert f.read(4) == b'\x89PNG'
