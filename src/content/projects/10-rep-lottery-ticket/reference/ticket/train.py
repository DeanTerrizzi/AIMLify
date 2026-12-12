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
    model.W = [W * m for W, m in zip(model.W, masks)]
    vW = [np.zeros_like(W) for W in model.W]
    vb = [np.zeros_like(b) for b in model.b]
    X, y = data['X_train'], data['y_train']
    rng = np.random.default_rng(seed)
    history, best_loss, best_state, iteration = [], np.inf, None, 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch):
            idx = order[start:start + batch]
            _, gW, gb = model.loss_and_grads(X[idx], y[idx])
            for i in range(len(model.W)):
                vW[i] = momentum * vW[i] - lr * (gW[i] * masks[i])
                model.W[i] = (model.W[i] + vW[i]) * masks[i]
                vb[i] = momentum * vb[i] - lr * gb[i]
                model.b[i] = model.b[i] + vb[i]
            iteration += 1
            if iteration % eval_every == 0:
                val_loss, val_acc = model.evaluate(data['X_val'], data['y_val'])
                history.append({'iteration': iteration, 'val_loss': val_loss, 'val_acc': val_acc})
                if val_loss < best_loss:
                    best_loss, best_state = val_loss, model.state()
    stop = min(history, key=lambda h: h['val_loss'])
    reach = next((h['iteration'] for h in history if h['val_acc'] >= threshold), None)
    final = model.state()
    model.load(best_state)
    test_acc = model.evaluate(data['X_test'], data['y_test'])[1]
    model.load(final)
    return {'history': history, 'stop_iteration': stop['iteration'], 'reach_iteration': reach, 'test_acc': test_acc}


def rewind(model, initial, masks):
    """Reset the model to a saved state (from model.state()) with the pruned weights set to zero. The model gets
    copies, so training it afterwards can't change the saved state."""
    model.W = [W * m for W, m in zip(initial['W'], masks)]
    model.b = [b.copy() for b in initial['b']]
