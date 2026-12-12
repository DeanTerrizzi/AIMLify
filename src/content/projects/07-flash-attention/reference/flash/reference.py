"""Attention computed the obvious way, with its gradients: the answers every faster version must reproduce."""
import numpy as np


def attention(Q, K, V, causal=False):
    """softmax(Q K^T / sqrt(d)) V for NumPy arrays, with an optional causal mask: query i sees keys 0 to i only.
    Returns (O, L), where L holds each row's log-sum-exp of its scaled, masked scores."""
    d = Q.shape[1]
    S = Q @ K.T / np.sqrt(d)
    if causal:
        S = np.where(np.tril(np.ones(S.shape, bool)), S, -np.inf)
    m = S.max(axis=1, keepdims=True)
    W = np.exp(S - m)
    l = W.sum(axis=1, keepdims=True)
    return W @ V / l, (m + np.log(l))[:, 0]


def attention_backward(Q, K, V, dO, causal=False):
    """The gradients of sum(O * dO) with respect to Q, K and V, where O is attention's output. Returns
    (dQ, dK, dV)."""
    d = Q.shape[1]
    O, L = attention(Q, K, V, causal)
    S = Q @ K.T / np.sqrt(d)
    if causal:
        S = np.where(np.tril(np.ones(S.shape, bool)), S, -np.inf)
    P = np.exp(S - L[:, None])
    dV = P.T @ dO
    dS = P * (dO @ V.T - (dO * O).sum(axis=1, keepdims=True))
    return dS @ K / np.sqrt(d), dS.T @ Q / np.sqrt(d), dV
