"""Training targets: smoothed labels, a teacher's softened predictions, and the loss for soft targets."""
import numpy as np


def smooth_labels(y, k, eps):
    """One row per label, with 1 - eps + eps / k for the true class and eps / k for each of the other classes."""
    T = np.full((len(y), k), eps / k)
    T[np.arange(len(y)), y] += 1.0 - eps
    return T


def soft_cross_entropy(logits, targets):
    """(the mean cross-entropy between softmax(logits) and the target rows, its gradient with respect to the
    logits). Stable for very large logits."""
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = len(logits)
    loss = float(-np.sum(targets * log_p) / n)
    return loss, (np.exp(log_p) - targets) / n


def distillation_targets(logits, temperature):
    """A teacher's softened predictions: softmax(logits / temperature)."""
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def wrong_class_entropy(probs, y):
    """How evenly each row spreads its probability over the wrong classes: the entropy of the wrong-class
    probabilities, rescaled to sum to 1, divided by log(k - 1) and averaged over the rows. 1 means perfectly even:
    the row gives no hint of which wrong classes look most like the right one."""
    q = np.array(probs, dtype=float)
    q[np.arange(len(y)), y] = 0.0
    q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-300)
    with np.errstate(divide='ignore', invalid='ignore'):
        h = -np.where(q > 0, q * np.log(q), 0.0).sum(axis=1)
    return float(np.mean(h) / np.log(q.shape[1] - 1))
