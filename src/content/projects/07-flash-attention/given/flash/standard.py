"""Attention the way a framework runs it without fusion: one kernel per operation, each a round trip through HBM."""
import numpy as np


def standard_forward(Q, K, V, mem, causal=False):
    """softmax(Q K^T / sqrt(d)) V as four kernels, for Tensors Q, K and V. The s × s scores are written to HBM, read
    back to be scaled and masked, written again, read for the softmax, and the probabilities written and read once
    more for the output: six passes over an s × s matrix (eight in training, where dropout adds a read and a write).
    Returns O, a Tensor."""
    s, d = Q.shape
    n = K.shape[0]
    S = mem.zeros((s, n))
    mem.write(S, slice(None), mem.read(Q) @ mem.read(K).T)  # kernel 1: the scores
    scores = mem.read(S) / np.sqrt(d)  # kernel 2: scale and mask
    if causal:
        scores = np.where(np.tril(np.ones((s, n), bool)), scores, -np.inf)
    mem.write(S, slice(None), scores)
    scores = mem.read(S)  # kernel 3: softmax
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    P = mem.zeros((s, n))
    mem.write(P, slice(None), weights / weights.sum(axis=1, keepdims=True))
    O = mem.zeros((s, V.shape[1]))
    mem.write(O, slice(None), mem.read(P) @ mem.read(V))  # kernel 4: the output
    return O
