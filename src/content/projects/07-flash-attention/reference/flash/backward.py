"""The FlashAttention backward pass: gradients without storing the s × s probabilities, which are recomputed tile by
tile from the log-sum-exp saved by the forward pass."""
import numpy as np


def flash_backward(Q, K, V, O, L, dO, mem, block_q, block_k, causal=False):
    """The gradients of sum(O * dO) with respect to Q, K and V, given the forward pass's O and L. Every input is a
    Tensor read through `mem`. Returns (dQ, dK, dV) as Tensors. The step's instructions give the order of the loops
    and what each one reads and writes."""
    s, d = Q.shape
    n = K.shape[0]
    scale = 1 / np.sqrt(d)
    D = mem.zeros((s,))
    for i in range(0, s, block_q):  # a first pass: D_i = dO_i . O_i
        rows = slice(i, i + block_q)
        mem.write(D, rows, (mem.read(dO, rows) * mem.read(O, rows)).sum(axis=1))
    dQ = mem.zeros((s, d))
    dK = mem.zeros((n, d))
    dV = mem.zeros((n, V.shape[1]))
    for j in range(0, n, block_k):
        cols = slice(j, j + block_k)
        k = mem.read(K, cols)
        v = mem.read(V, cols)
        dk = np.zeros_like(k)
        dv = np.zeros_like(v)
        start = (j // block_q) * block_q if causal else 0  # earlier query tiles can't see these keys
        for i in range(start, s, block_q):
            rows = slice(i, i + block_q)
            q = mem.read(Q, rows)
            do = mem.read(dO, rows)
            lse = mem.read(L, rows)
            Di = mem.read(D, rows)
            scores = q @ k.T * scale
            if causal:
                visible = np.arange(j, j + len(k))[None, :] <= np.arange(i, i + len(q))[:, None]
                scores = np.where(visible, scores, -np.inf)
            P = np.exp(scores - lse[:, None])  # the probabilities, recomputed
            dv += P.T @ do
            dS = P * (do @ v.T - Di[:, None])
            mem.write(dQ, rows, mem.read(dQ, rows) + dS @ k * scale)  # an atomic add, on a real GPU
            dk += dS.T @ q * scale
        mem.write(dK, cols, dk)
        mem.write(dV, cols, dv)
    return dQ, dK, dV
