"""A fully connected ReLU network with a softmax output.

The paper's smallest network was LeNet-300-100: two hidden layers of 300 and 100 units on 784-pixel MNIST images.
This one has the same hidden layers on 64-pixel digits, so it has 50,200 weights.
"""
import numpy as np


class MLP:
    def __init__(self, sizes=(64, 300, 100, 10), seed=0):
        """He-initialised weights (normal, standard deviation sqrt(2 / fan-in)) and zero biases."""
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.W = [rng.normal(0.0, np.sqrt(2.0 / a), size=(a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X):
        """Every layer's output, starting with X itself; the last entry holds the logits."""
        acts = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.maximum(z, 0.0) if i < len(self.W) - 1 else z
            acts.append(h)
        return acts

    def loss_and_grads(self, X, y):
        """The mean cross-entropy, and its gradients for every weight matrix and every bias vector."""
        acts = self.forward(X)
        z = acts[-1] - acts[-1].max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(z).sum(axis=1))
        n = len(y)
        loss = float(np.mean(log_norm - z[np.arange(n), y]))
        g = np.exp(z - log_norm[:, None])
        g[np.arange(n), y] -= 1.0
        g /= n
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = acts[i].T @ g
            gb[i] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.W[i].T) * (acts[i] > 0)
        return loss, gW, gb

    def evaluate(self, X, y):
        """(mean cross-entropy, accuracy) on a dataset."""
        z = self.forward(X)[-1]
        z = z - z.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(z).sum(axis=1))
        loss = float(np.mean(log_norm - z[np.arange(len(y)), y]))
        return loss, float(np.mean(z.argmax(axis=1) == y))

    def state(self):
        """A copy of every weight and bias, to restore later with load()."""
        return {'W': [w.copy() for w in self.W], 'b': [b.copy() for b in self.b]}

    def load(self, state):
        """Restore a copy of a saved state."""
        self.W = [w.copy() for w in state['W']]
        self.b = [b.copy() for b in state['b']]
