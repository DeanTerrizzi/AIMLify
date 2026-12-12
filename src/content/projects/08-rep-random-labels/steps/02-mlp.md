---
id: mlp
title: A network that can memorise
file: memorise/mlp.py
xp: 80
minutes: 60
---
--- prompt
The network is a single hidden layer of 256 ReLU units, small by modern standards but with about 19,000 parameters for 500 training images: room to memorise every one.

The constructor, `logits`, `predict` and `accuracy` are written. Write:

1. **`MLP.loss_and_grads(X, y)`**: the mean softmax cross-entropy over the batch, and a dictionary of gradients with the same keys as `params()`. With $h = \text{ReLU}(XW_1 + b_1)$ and logits $z = hW_2 + b_2$:
   - subtract each row's maximum from $z$, then compute log-probabilities as $\log p_y = z_y - \log \sum_j e^{z_j}$, so that large logits can neither overflow nor send a probability to exactly zero (and its log to minus infinity);
   - the gradient of the mean loss with respect to $z$ is $(p - \text{onehot}(y)) / n$, where $p$ is the softmax;
   - back-propagate: $\partial W_2 = h^\top \partial z$, $\partial h = \partial z\, W_2^\top$, then multiply by the ReLU's derivative (1 where the pre-activation was positive) to get $\partial(XW_1 + b_1)$, and so on.
2. **`fit(model, X, y, max_epochs, lr, momentum, batch_size, weight_decay, seed)`**: minibatch SGD with momentum.
   - Each epoch, visit the examples in a fresh random order from `np.random.default_rng(seed)`, in batches of `batch_size`.
   - For each parameter, add `weight_decay × parameter` to the gradient of the **weights** (`W1` and `W2`, not the biases), then update `velocity = momentum × velocity − lr × gradient` and `parameter += velocity`.
   - After each epoch, record the mean batch loss and the training accuracy. Stop as soon as the training accuracy reaches 100%.
   - Return `{'epochs_to_fit', 'train_acc', 'loss'}`. `epochs_to_fit` is the epoch, counting from 1, after which every training example was classified correctly, or `None` if that never happened.

Update the parameter arrays **in place** (`param += velocity`), so the model sees the change.
--- starter
"""A one-hidden-layer ReLU network, trained with minibatch SGD, momentum and optional weight decay."""
import numpy as np


class MLP:
    def __init__(self, n_in, n_hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(scale=np.sqrt(2 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(scale=np.sqrt(2 / n_hidden), size=(n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    def params(self):
        return {'W1': self.W1, 'b1': self.b1, 'W2': self.W2, 'b2': self.b2}

    def logits(self, X):
        return np.maximum(X @ self.W1 + self.b1, 0.0) @ self.W2 + self.b2

    def loss_and_grads(self, X, y):
        """Mean softmax cross-entropy over the batch, and its gradient for every parameter (a dict like params())."""
        # TODO
        raise NotImplementedError('loss_and_grads')

    def predict(self, X):
        return self.logits(X).argmax(axis=1)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))


def fit(model, X, y, max_epochs=300, lr=0.05, momentum=0.9, batch_size=50, weight_decay=0.0, seed=0):
    """Train until every training example is classified correctly, or until max_epochs.

    Returns {'epochs_to_fit': the epoch (counting from 1) after which training accuracy first reached 100%, or None,
    'train_acc': training accuracy after each epoch, 'loss': the mean minibatch loss in each epoch}."""
    # TODO
    raise NotImplementedError('fit')
--- hint
In `loss_and_grads`, keep the pre-activation `h_pre = X @ self.W1 + self.b1`; the ReLU's derivative is `(h_pre > 0)`. After shifting `z`, `log_norm = np.log(np.exp(z).sum(axis=1))`, the loss is `np.mean(log_norm - z[np.arange(n), y])`, and the softmax is `np.exp(z - log_norm[:, None])`. Then `dz` is the softmax with 1 subtracted at each row's true class, divided by `n`.
--- hint
The gradients are `dW2 = h.T @ dz`, `db2 = dz.sum(axis=0)`, `dh = (dz @ self.W2.T) * (h_pre > 0)`, `dW1 = X.T @ dh` and `db1 = dh.sum(axis=0)`. If the gradient check fails, check each one's shape against its parameter's shape first.
--- hint
In `fit`, keep `velocity = {k: np.zeros_like(v) for k, v in model.params().items()}`, and loop `for name, param in model.params().items():` after each batch. `model.params()` returns the arrays themselves, so `param += velocity[name]` updates the model.
--- tests
import numpy as np

from memorise.mlp import MLP, fit


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    model = MLP(5, 7, 3, seed=1)
    X, y = rng.normal(size=(6, 5)), rng.integers(0, 3, 6)
    loss, grads = model.loss_and_grads(X, y)
    assert set(grads) == {'W1', 'b1', 'W2', 'b2'}
    for name, param in model.params().items():
        assert grads[name].shape == param.shape, f'the gradient of {name} must have its shape'
        for idx in [(0,) * param.ndim, tuple(s - 1 for s in param.shape)]:
            old = param[idx]
            param[idx] = old + 1e-6
            up = model.loss_and_grads(X, y)[0]
            param[idx] = old - 1e-6
            down = model.loss_and_grads(X, y)[0]
            param[idx] = old
            assert abs((up - down) / 2e-6 - grads[name][idx]) < 1e-5, f'gradient of {name}{list(idx)}'


def test_loss_is_stable_for_huge_logits():
    model = MLP(2, 3, 2, seed=0)
    model.W2 *= 1e4
    loss, _ = model.loss_and_grads(np.array([[5.0, 5.0]]), np.array([0]))
    assert np.isfinite(loss), 'shift by the maximum logit and work with log-probabilities'


def test_fit_memorises_random_labels():
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(60, 10)), rng.integers(0, 4, 60)
    model = MLP(10, 64, 4, seed=0)
    history = fit(model, X, y, max_epochs=300, batch_size=20, seed=0)
    assert history['epochs_to_fit'] is not None, 'a wide enough network memorises 60 random labels'
    assert history['train_acc'][-1] == 1.0 and len(history['train_acc']) == history['epochs_to_fit'], 'stop as soon as training accuracy reaches 100%'
    assert history['loss'][-1] < history['loss'][0]
    assert model.accuracy(X, y) == 1.0


def test_fit_is_reproducible_and_reports_failure():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(40, 5)), rng.integers(0, 3, 40)
    a = fit(MLP(5, 16, 3, seed=0), X, y, max_epochs=3, seed=7)
    b = fit(MLP(5, 16, 3, seed=0), X, y, max_epochs=3, seed=7)
    assert a == b, 'the same seeds must give the same training run'
    assert a['epochs_to_fit'] is None and len(a['train_acc']) == 3, 'three epochs are not enough: return None'


def test_weight_decay_shrinks_the_weights():
    rng = np.random.default_rng(4)
    X, y = rng.normal(size=(50, 8)), rng.integers(0, 3, 50)
    plain, decayed = MLP(8, 32, 3, seed=0), MLP(8, 32, 3, seed=0)
    fit(plain, X, y, max_epochs=20, seed=0)
    fit(decayed, X, y, max_epochs=20, seed=0, weight_decay=0.05)
    assert np.abs(decayed.W1).sum() < np.abs(plain.W1).sum(), 'weight decay pulls the weights towards zero'
