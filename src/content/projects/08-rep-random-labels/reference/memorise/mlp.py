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
        h_pre = X @ self.W1 + self.b1
        h = np.maximum(h_pre, 0.0)
        z = h @ self.W2 + self.b2
        z = z - z.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(z).sum(axis=1))
        n = len(y)
        loss = float(np.mean(log_norm - z[np.arange(n), y]))
        dz = np.exp(z - log_norm[:, None])
        dz[np.arange(n), y] -= 1.0
        dz /= n
        dh = (dz @ self.W2.T) * (h_pre > 0)
        grads = {'W1': X.T @ dh, 'b1': dh.sum(axis=0), 'W2': h.T @ dz, 'b2': dz.sum(axis=0)}
        return loss, grads

    def predict(self, X):
        return self.logits(X).argmax(axis=1)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))


def fit(model, X, y, max_epochs=300, lr=0.05, momentum=0.9, batch_size=50, weight_decay=0.0, seed=0):
    """Train until every training example is classified correctly, or until max_epochs.

    Returns {'epochs_to_fit': the epoch (counting from 1) after which training accuracy first reached 100%, or None,
    'train_acc': training accuracy after each epoch, 'loss': the mean minibatch loss in each epoch}."""
    rng = np.random.default_rng(seed)
    velocity = {k: np.zeros_like(v) for k, v in model.params().items()}
    history = {'epochs_to_fit': None, 'train_acc': [], 'loss': []}
    n = len(y)
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(n)
        losses = []
        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            loss, grads = model.loss_and_grads(X[batch], y[batch])
            losses.append(loss)
            for name, param in model.params().items():
                g = grads[name] + (weight_decay * param if name.startswith('W') else 0.0)
                velocity[name] = momentum * velocity[name] - lr * g
                param += velocity[name]
        history['loss'].append(float(np.mean(losses)))
        acc = model.accuracy(X, y)
        history['train_acc'].append(acc)
        if acc == 1.0:
            history['epochs_to_fit'] = epoch
            break
    return history
