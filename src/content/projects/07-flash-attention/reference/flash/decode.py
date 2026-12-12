"""FlashDecoding: one new token's attention over a long cache, split into chunks that run in parallel."""
import numpy as np


def partial(q, K, V):
    """Attention of one query over one chunk of the cache, before normalising: (m, l, o), the chunk's largest scaled
    score, the sum of exp(score - m), and the sum of the values weighted by exp(score - m)."""
    scores = K @ q / np.sqrt(len(q))
    m = scores.max()
    weights = np.exp(scores - m)
    return m, weights.sum(), weights @ V


def combine(a, b):
    """Two chunks' partial results as one, both rescaled to the larger maximum, as in the online softmax."""
    (m1, l1, o1), (m2, l2, o2) = a, b
    m = max(m1, m2)
    f1, f2 = np.exp(m1 - m), np.exp(m2 - m)
    return m, l1 * f1 + l2 * f2, o1 * f1 + o2 * f2


def split_decode(q, K, V, splits):
    """Attention for one query: split the cache into `splits` nearly equal chunks with np.array_split, compute each
    chunk's partial result, combine them in order, and normalise."""
    parts = [partial(q, k, v) for k, v in zip(np.array_split(K, splits), np.array_split(V, splits))]
    total = parts[0]
    for part in parts[1:]:
        total = combine(total, part)
    m, l, o = total
    return o / l


def decode_time(batch, heads, length, d, splits, gpu, bytes_per_element=2):
    """Predicted seconds for the attention of one decoding step (see the step's instructions)."""
    units = batch * heads * splits
    waves = -(-units // gpu['sms'])
    rows = -(-length // splits)
    seconds = waves * 2 * rows * d * bytes_per_element / (gpu['bandwidth'] / gpu['sms'])
    return seconds + (gpu['launch'] if splits > 1 else 0.0)
