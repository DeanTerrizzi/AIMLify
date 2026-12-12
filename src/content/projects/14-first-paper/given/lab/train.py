"""The model and its training: a small fully connected ReLU network, trained by minibatch SGD with momentum.

Every setting you might want to study is a key of DEFAULTS. A configuration is a dict that overrides some of
them, and train(config, seed) does one training run and returns its metrics.
"""
import numpy as np

from .data import load

# Change VERSION whenever you change this file, so that runs cached with the old code aren't reused.
VERSION = 1

DEFAULTS = {
    'lr': 0.1,               # the peak learning rate
    'momentum': 0.9,
    'batch': 32,             # images per minibatch
    'epochs': 20,
    'warmup': 0.0,           # the fraction of all steps spent rising linearly to the peak learning rate
    'schedule': 'constant',  # what the learning rate does after warmup: constant, cosine, linear or step
    'width': 64,             # units per hidden layer
    'depth': 1,              # hidden layers
    'weight_decay': 0.0,     # an L2 penalty on the weights (not the biases)
    'label_smoothing': 0.0,  # the probability spread evenly over all 10 classes in each training target
    'n_train': 500,          # training images, up to 1,000
    'noise': 0.35,           # the standard deviation of the noise added to every pixel
    'label_noise': 0.0,      # the fraction of training labels swapped for a random wrong class
}

SCHEDULES = ('constant', 'cosine', 'linear', 'step')
METRICS = ('accuracy', 'loss', 'train_accuracy', 'diverged')


def lr_at(step, total, lr, warmup=0.0, schedule='constant'):
    """The learning rate at step `step` of `total` (counting from 0).

    For the first round(warmup * total) steps it rises in equal increments to lr. After that, with t going from 0
    to 1 over the remaining steps: constant keeps lr; cosine follows lr * (1 + cos(pi * t)) / 2; linear falls as
    lr * (1 - t); and step divides it by 10 when t reaches 0.5 and by 10 again when t reaches 0.75."""
    w = int(round(warmup * total))
    if step < w:
        return lr * (step + 1) / w
    t = (step - w) / max(1, total - w)
    if schedule == 'constant':
        return lr
    if schedule == 'cosine':
        return lr * 0.5 * (1.0 + np.cos(np.pi * t))
    if schedule == 'linear':
        return lr * (1.0 - t)
    if schedule == 'step':
        return lr * (0.1 if t >= 0.5 else 1.0) * (0.1 if t >= 0.75 else 1.0)
    raise ValueError(f'Unknown schedule {schedule!r}: use one of {", ".join(SCHEDULES)}')


def _log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def _forward(W, b, X):
    acts = [X]
    h = X
    for i in range(len(W)):
        z = h @ W[i] + b[i]
        h = np.maximum(z, 0.0) if i < len(W) - 1 else z
        acts.append(h)
    return acts


def train(config, seed):
    """Train one network with this configuration and seed, and return its metrics as a dict:

    - accuracy and loss (the cross-entropy) on the 797 test images;
    - train_accuracy on the training images, against their labels (noisy ones included);
    - diverged: True if the loss stopped being a finite number. The run is then stopped and scored as a guess
      (accuracy 0.1, loss ln 10), so that it still counts in every average.

    The seed decides the data (see data.load), the initial weights and the order of the minibatches, each from its
    own random stream, so that changing one setting changes as little of the randomness as possible."""
    unknown = sorted(set(config) - set(DEFAULTS))
    if unknown:
        raise ValueError(f'Unknown setting {unknown[0]!r}. The settings are: {", ".join(DEFAULTS)}')
    c = {**DEFAULTS, **config}
    X, y, X_test, y_test = load(seed, c['n_train'], c['noise'], c['label_noise'])
    init_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2]))
    order_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3]))

    sizes = [X.shape[1]] + [int(c['width'])] * int(c['depth']) + [10]
    W = [init_rng.normal(0.0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
    b = [np.zeros(n) for n in sizes[1:]]
    vW = [np.zeros_like(w) for w in W]
    vb = [np.zeros_like(v) for v in b]
    eps = float(c['label_smoothing'])
    targets = np.full((len(y), 10), eps / 10)
    targets[np.arange(len(y)), y] += 1.0 - eps

    n, batch, momentum, decay = len(X), int(c['batch']), float(c['momentum']), float(c['weight_decay'])
    total = int(c['epochs']) * -(-n // batch)
    step = 0
    diverged = False
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for _ in range(int(c['epochs'])):
            order = order_rng.permutation(n)
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                acts = _forward(W, b, X[idx])
                g = (np.exp(_log_softmax(acts[-1])) - targets[idx]) / len(idx)
                lr = lr_at(step, total, c['lr'], c['warmup'], c['schedule'])
                for i in range(len(W) - 1, -1, -1):
                    gW = acts[i].T @ g + decay * W[i]
                    gb = g.sum(axis=0)
                    if i > 0:
                        g = (g @ W[i].T) * (acts[i] > 0)
                    vW[i] = momentum * vW[i] - lr * gW
                    vb[i] = momentum * vb[i] - lr * gb
                    W[i] = W[i] + vW[i]
                    b[i] = b[i] + vb[i]
                step += 1
            if not all(np.isfinite(w).all() for w in W):
                diverged = True
                break
        if not diverged:
            logp = _log_softmax(_forward(W, b, X_test)[-1])
            loss = float(-logp[np.arange(len(y_test)), y_test].mean())
            diverged = not np.isfinite(loss)
    if diverged:
        return {'accuracy': 0.1, 'loss': float(np.log(10.0)), 'train_accuracy': 0.1, 'diverged': True}
    accuracy = float((logp.argmax(axis=1) == y_test).mean())
    train_accuracy = float((_forward(W, b, X)[-1].argmax(axis=1) == y).mean())
    return {'accuracy': accuracy, 'loss': loss, 'train_accuracy': train_accuracy, 'diverged': False}
