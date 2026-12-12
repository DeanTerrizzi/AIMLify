"""A small fully connected ReLU network, trained against soft targets."""
import numpy as np


class MLP:
    def __init__(self, sizes, seed=0):
        """He-initialised weights (normal, standard deviation sqrt(2 / fan-in)) and zero biases."""
        rng = np.random.default_rng(seed)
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

    def logits(self, X):
        return self.forward(X)[-1]

    def backward(self, acts, g):
        """The gradients of every weight and bias, given g, the gradient of the loss with respect to the logits."""
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = acts[i].T @ g
            gb[i] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.W[i].T) * (acts[i] > 0)
        return gW, gb


def fit(model, X, targets, epochs=150, seed=0, temperature=1.0, lr=0.05, momentum=0.9, batch=50):
    """Minibatch SGD with momentum on the cross-entropy between softmax(logits / temperature) and soft targets.

    For distillation, with a temperature above 1, the gradient is multiplied by temperature ** 2, as Hinton and
    others (2015) suggest, so that it stays about as large as with ordinary labels. Returns the model."""
    from .targets import soft_cross_entropy

    vW = [np.zeros_like(W) for W in model.W]
    vb = [np.zeros_like(b) for b in model.b]
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), batch):
            idx = order[start:start + batch]
            acts = model.forward(X[idx])
            _, g = soft_cross_entropy(acts[-1] / temperature, targets[idx])
            gW, gb = model.backward(acts, g * temperature)
            for i in range(len(model.W)):
                vW[i] = momentum * vW[i] - lr * gW[i]
                model.W[i] = model.W[i] + vW[i]
                vb[i] = momentum * vb[i] - lr * gb[i]
                model.b[i] = model.b[i] + vb[i]
    return model
