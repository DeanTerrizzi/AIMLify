"""The FlashAttention forward pass: attention one tile at a time, so the s × s scores never reach HBM."""
import numpy as np


def flash_forward(Q, K, V, mem, block_q, block_k, causal=False):
    """softmax(Q K^T / sqrt(d)) V for Tensors Q, K and V, read through `mem` in tiles of block_q query rows and
    block_k key rows (see the step's instructions). With causal=True, query i sees keys 0 to i only, and key tiles
    entirely above the diagonal are never loaded. Returns (O, L) as Tensors: the output, and each row's log-sum-exp
    of its scaled scores, saved for the backward pass."""
    s, d = Q.shape
    n = K.shape[0]
    O = mem.zeros((s, V.shape[1]))
    L = mem.zeros((s,))
    scale = 1 / np.sqrt(d)
    for i in range(0, s, block_q):
        q = mem.read(Q, slice(i, i + block_q))
        rows = len(q)
        m = np.full(rows, -np.inf)
        l = np.zeros(rows)
        acc = np.zeros((rows, V.shape[1]))
        end = min(n, i + rows) if causal else n  # with the mask, keys after the tile's last query are never seen
        for j in range(0, end, block_k):
            k = mem.read(K, slice(j, j + block_k))
            v = mem.read(V, slice(j, j + block_k))
            scores = q @ k.T * scale
            if causal and j + len(k) > i + 1:  # the tile crosses the diagonal
                visible = np.arange(j, j + len(k))[None, :] <= np.arange(i, i + rows)[:, None]
                scores = np.where(visible, scores, -np.inf)
            m_new = np.maximum(m, scores.max(axis=1))
            p = np.exp(scores - m_new[:, None])
            rescale = np.exp(m - m_new)
            l = l * rescale + p.sum(axis=1)
            acc = acc * rescale[:, None] + p @ v
            m = m_new
        mem.write(O, slice(i, i + rows), acc / l[:, None])
        mem.write(L, slice(i, i + rows), m + np.log(l))
    return O, L
