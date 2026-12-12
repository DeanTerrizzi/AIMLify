---
id: train
title: Train with masks, and rewind
file: ticket/train.py
kind: code
xp: 70
minutes: 40
---
--- prompt
A winning ticket is two things: a mask, and the *starting values* of the weights it keeps. So you need to train a network while some of its weights are held at zero, and to reset a network to the values it started with.

Write, in `ticket/train.py`:

1. **`train(model, masks, data, epochs, seed=0, lr=0.05, momentum=0.9, batch=50, eval_every=4, threshold=0.95)`**, minibatch SGD with momentum that never lets a pruned weight move:
   - first multiply every weight matrix by its mask, so the pruned weights start at zero;
   - make one `rng = np.random.default_rng(seed)` before the first epoch. Each epoch, shuffle with `order = rng.permutation(n)` and take batches of `batch` examples in that order (the last batch may be smaller);
   - for each batch, get `loss, gW, gb = model.loss_and_grads(...)`, multiply each weight gradient by its mask, and update every parameter with momentum: $v \leftarrow \mu v - \eta g$, then $w \leftarrow w + v$. Biases are never pruned;
   - count iterations (batches) from 1. Every `eval_every` iterations, record `{'iteration', 'val_loss', 'val_acc'}` from `model.evaluate` on the validation set, and keep a copy of the model (`model.state()`) whenever the validation loss reaches a new low;
   - return a dict with `history`, `stop_iteration` (the iteration with the lowest validation loss, which is where early stopping would stop), `reach_iteration` (the first recorded iteration with validation accuracy of at least `threshold`, or `None`) and `test_acc`, the test accuracy of the copy you saved at `stop_iteration`;
   - leave the model with its weights from the **end** of training, not the saved copy: the next round prunes those.
2. **`rewind(model, initial, masks)`**: set the model's weights to `initial`'s (a state saved with `model.state()` before training) times the masks, and its biases to `initial`'s biases. Give the model copies, so training it afterwards can't change `initial`.

Why mask the gradients as well as the weights? If you only zeroed the pruned weights at the start, the first update would move them again. With masked gradients, a pruned weight and its momentum both stay at exactly zero.

The paper measures how fast a network learns by its early-stopping iteration. Your runs are short, and the validation loss is often still falling when they end, so step 4 measures speed with `reach_iteration` instead.
--- starter
"""Training with masks, and rewinding to the original initialisation."""
import numpy as np


def train(model, masks, data, epochs, seed=0, lr=0.05, momentum=0.9, batch=50, eval_every=4, threshold=0.95):
    """Train the model in place with minibatch SGD and momentum, keeping every pruned weight at exactly zero.

    Every `eval_every` iterations, measure the validation loss and accuracy. Returns a dict with
      history          [{'iteration', 'val_loss', 'val_acc'}, ...]
      stop_iteration   the iteration with the lowest validation loss (the first, if several tie): where early
                       stopping would have stopped
      reach_iteration  the first evaluated iteration with validation accuracy >= threshold, or None
      test_acc         the test accuracy of the weights at stop_iteration
    The model is left with its weights from the end of training."""
    # TODO
    raise NotImplementedError('train')


def rewind(model, initial, masks):
    """Reset the model to a saved state (from model.state()) with the pruned weights set to zero. The model gets
    copies, so training it afterwards can't change the saved state."""
    # TODO
    raise NotImplementedError('rewind')
--- hint
Start every velocity at `np.zeros_like` of its parameter. Inside the batch loop: `vW[i] = momentum * vW[i] - lr * gW[i] * masks[i]` and `model.W[i] = model.W[i] + vW[i]` for each layer, and the same for the biases without a mask.
--- hint
Track `best_loss = np.inf` and `best_state = None`, and update both when `val_loss < best_loss`. After training: `stop = min(history, key=lambda h: h['val_loss'])` (`min` returns the first of equal values), then `final = model.state()`, `model.load(best_state)`, measure the test accuracy, and `model.load(final)`.
--- tests
import numpy as np

from ticket import MLP, load_digits_split
from ticket.train import rewind, train

DATA = load_digits_split()
SMALL = dict(DATA, X_train=DATA['X_train'][:100], y_train=DATA['y_train'][:100])


def ones(model):
    return [np.ones_like(W) for W in model.W]


def random_masks(model, keep=0.3):
    rng = np.random.default_rng(0)
    return [(rng.random(W.shape) < keep).astype(float) for W in model.W]


def test_pruned_weights_stay_exactly_zero():
    model = MLP((64, 32, 10), seed=0)
    masks = random_masks(model)
    before = [W.copy() for W in model.W]
    train(model, masks, DATA, 2, seed=0)
    for W, m, W0 in zip(model.W, masks, before):
        assert np.all(W[m == 0] == 0), 'pruned weights must be zero after training: mask the weights first, then the gradients'
        assert not np.allclose(W[m == 1], W0[m == 1]), 'the surviving weights should train'


def test_history_and_early_stopping():
    model = MLP((64, 32, 10), seed=0)
    r = train(model, ones(model), DATA, 3, seed=0, eval_every=6)
    assert [h['iteration'] for h in r['history']] == [6, 12, 18, 24, 30, 36], '600 / 50 = 12 iterations an epoch, 36 in all, recorded every 6'
    losses = [h['val_loss'] for h in r['history']]
    assert r['stop_iteration'] == r['history'][int(np.argmin(losses))]['iteration']
    assert r['test_acc'] > 0.8, 'a full network should learn the digits in three epochs'


def test_reach_iteration():
    model = MLP((64, 32, 10), seed=0)
    assert train(model, ones(model), DATA, 2, seed=0, threshold=0.0)['reach_iteration'] == 4, 'with a threshold of 0 the first evaluation counts'
    model = MLP((64, 32, 10), seed=0)
    assert train(model, ones(model), DATA, 2, seed=0, threshold=1.01)['reach_iteration'] is None


def test_test_accuracy_comes_from_the_early_stopping_point():
    model = MLP((64, 32, 10), seed=0)
    r = train(model, ones(model), SMALL, 30, seed=0, lr=0.2, eval_every=2)
    k = r['stop_iteration'] // 2
    assert k < 30, 'with 100 images and a high learning rate, the validation loss should bottom out before the end'
    again = MLP((64, 32, 10), seed=0)
    train(again, ones(again), SMALL, k, seed=0, lr=0.2, eval_every=2)
    assert r['test_acc'] == again.evaluate(DATA['X_test'], DATA['y_test'])[1], 'measure test accuracy with the copy saved at the lowest validation loss'
    assert model.evaluate(DATA['X_val'], DATA['y_val'])[0] == r['history'][-1]['val_loss'], 'leave the model with its final weights'


def test_rewind():
    model = MLP((64, 32, 10), seed=0)
    initial = model.state()
    masks = random_masks(model)
    train(model, ones(model), DATA, 1, seed=0)
    rewind(model, initial, masks)
    for W, W0, m in zip(model.W, initial['W'], masks):
        assert np.array_equal(W, W0 * m), 'the survivors go back to their starting values and the pruned weights to zero'
    for b, b0 in zip(model.b, initial['b']):
        assert np.array_equal(b, b0)
    saved = initial['W'][0][0, 0], initial['b'][0][0]
    model.W[0][0, 0] += 1.0
    model.b[0][0] += 1.0
    assert (initial['W'][0][0, 0], initial['b'][0][0]) == saved, 'give the model copies, so changing it leaves the saved state alone'
