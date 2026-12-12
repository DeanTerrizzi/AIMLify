"""Measuring calibration: when a model says it's 80% sure, is it right 80% of the time?"""
import numpy as np


def softmax(z):
    """Row-wise softmax, safe for very large logits."""
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs, y):
    """The mean negative log-probability of the true class. A probability below 1e-12 counts as 1e-12."""
    return float(-np.mean(np.log(np.maximum(probs[np.arange(len(y)), y], 1e-12))))


def reliability(probs, y, bins=15):
    """Calibration bin by bin. Split (0, 1] into `bins` equal intervals (lo, hi] by confidence, the top probability
    in each row, and for every non-empty bin return {'lo', 'hi', 'count', 'confidence', 'accuracy'}: its edges,
    how many predictions fall in it, their mean confidence and the fraction of them that are right."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            out.append({'lo': float(lo), 'hi': float(hi), 'count': int(sel.sum()),
                        'confidence': float(conf[sel].mean()), 'accuracy': float(correct[sel].mean())})
    return out


def ece(probs, y, bins=15):
    """Expected calibration error: each bin's |accuracy - confidence|, weighted by its share of the predictions."""
    n = len(y)
    return float(sum(b['count'] / n * abs(b['accuracy'] - b['confidence']) for b in reliability(probs, y, bins)))


TEMPERATURES = np.round(np.arange(0.25, 5.0001, 0.05), 2)


def fit_temperature(logits, y, temperatures=TEMPERATURES):
    """The temperature T from the grid whose softmax(logits / T) has the lowest NLL on these labels (the first,
    if several tie)."""
    losses = [nll(softmax(logits / T), y) for T in temperatures]
    return float(temperatures[int(np.argmin(losses))])
