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
    with mg.no_grad():
        logits = model(mg.Tensor(X))
        loss = cross_entropy(logits, y).item()
    accuracy = float((logits.data.argmax(axis=1) == np.asarray(y)).mean())
    return loss, accuracy


def train(epochs=40, lr=3e-3, batch_size=64, seed=0, log=print):
    """Train with Adam, keep the weights from the epoch with the best validation accuracy.
    Returns (model, history, metrics)."""
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_digits_data(seed)
    model = build_model(seed)
    opt = optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(X_train, y_train, batch_size=batch_size, shuffle=True, seed=seed)
    history = {'train_loss': [], 'val_loss': [], 'val_accuracy': []}
    best_accuracy, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            loss = cross_entropy(model(mg.Tensor(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        val_loss, val_accuracy = evaluate(model, X_val, y_val)
        history['train_loss'].append(float(np.mean(losses)))
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        if val_accuracy > best_accuracy:
            best_accuracy, best_state = val_accuracy, model.state_dict()
        log(f'epoch {epoch:2d}  train loss {history["train_loss"][-1]:.3f}  val loss {val_loss:.3f}  val accuracy {val_accuracy:.1%}')
    model.load_state_dict(best_state)
    test_loss, test_accuracy = evaluate(model, X_test, y_test)
    metrics = {
        'test_accuracy': test_accuracy,
        'test_accuracy_pct': round(100 * test_accuracy, 1),
        'test_loss': test_loss,
        'best_val_accuracy': best_accuracy,
        'epochs': epochs,
        'parameters': model.num_parameters(),
        'train_examples': int(len(X_train)),
        'test_examples': int(len(X_test)),
    }
    return model, history, metrics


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
