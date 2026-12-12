---
id: forward
title: Attention in tiles
file: flash/forward.py
kind: code
xp: 70
minutes: 40
---
--- prompt
`flash/memory.py` makes the cost of attention visible. `Q`, `K` and `V` are now `Tensor`s in HBM, the GPU's main memory, and a kernel can't compute on them directly:

- `mem.read(K, slice(j, j + block_k))` loads a tile of rows onto the chip, as an ordinary NumPy array;
- `mem.write(O, rows, tile)` stores a tile back;
- `mem` counts every element moved.

`flash/standard.py` is the baseline. It runs attention as four separate kernels, which make six passes over $s \times s$ matrices.

Write **`flash_forward(Q, K, V, mem, block_q, block_k, causal=False)`**, FlashAttention's forward pass in the order FlashAttention-2 uses:

1. Create the outputs with `mem.zeros`: `O`, shaped like `Q`, and `L`, with one number per query.
2. For each tile of `block_q` query rows: load it, and start a running maximum $m$ at $-\infty$, a running sum $\ell$ at 0 and an output accumulator at 0 for each row.
3. Stream through the keys and values in tiles of `block_k` rows. For each pair of tiles, compute the scores on chip and update the online softmax:
$$m' = \max\big(m, \max_j S_{ij}\big)$$
$$\ell' = \ell\,e^{m - m'} + \sum_j e^{S_{ij} - m'}$$
Rescale the accumulator by the same $e^{m - m'}$ before adding $\sum_j e^{S_{ij} - m'}\,V_j$.
4. After the last key tile, write the tile's rows of $O = \mathrm{acc} / \ell$ and $L = m + \log \ell$.

With `causal=True`, mask the scores of keys after each query, as before, and skip the work the mask makes pointless. A query tile that ends at row $r$ never needs keys after row $r$, so stop loading key tiles there. Only the tiles that cross the diagonal need masking.

Each key tile is still loaded once per query tile, so the traffic grows with $s^2$. But the $s \times s$ scores never leave the chip, and the extra memory is one number per query instead of $s^2$.
--- starter
"""The FlashAttention forward pass: attention one tile at a time, so the s × s scores never reach HBM."""
import numpy as np


def flash_forward(Q, K, V, mem, block_q, block_k, causal=False):
    """softmax(Q K^T / sqrt(d)) V for Tensors Q, K and V, read through `mem` in tiles of block_q query rows and
    block_k key rows (see the step's instructions). With causal=True, query i sees keys 0 to i only, and key tiles
    entirely above the diagonal are never loaded. Returns (O, L) as Tensors: the output, and each row's log-sum-exp
    of its scaled scores, saved for the backward pass."""
    # TODO
    raise NotImplementedError('flash_forward')
--- hint
`q = mem.read(Q, slice(i, i + block_q))` and `rows = len(q)`, because the last tile can be shorter. In the inner loop: `scores = q @ k.T / np.sqrt(d)`, `m_new = np.maximum(m, scores.max(axis=1))`, `p = np.exp(scores - m_new[:, None])` and `rescale = np.exp(m - m_new)`. On the first key tile, $m$ is $-\infty$ and `rescale` is 0, which is exactly right.
--- hint
For causal attention, loop `for j in range(0, end, block_k)` with `end = min(n, i + rows)`. In tiles that cross the diagonal (`j + len(k) > i + 1`), the visible scores are where `np.arange(j, j + len(k))[None, :] <= np.arange(i, i + rows)[:, None]`; set the rest to `-np.inf`. Every row sees key 0 in the first tile, so $m$ is finite from then on.
--- tests
import numpy as np
import pytest

from flash import Memory, attention, flash_forward


class Strict(Memory):
    """A Memory that refuses to load more than `limit` rows at once."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def read(self, tensor, rows=slice(None)):
        tile = super().read(tensor, rows)
        assert len(tile) <= self.limit, f'loaded {len(tile)} rows at once: load one tile at a time'
        return tile


def inputs(s=50, d=8, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(s, d)) for _ in range(3)]


@pytest.mark.parametrize('block_q, block_k', [(16, 16), (7, 13), (64, 64)])
@pytest.mark.parametrize('causal', [False, True])
def test_same_answer_as_attention(block_q, block_k, causal):
    Q, K, V = inputs()
    mem = Strict(max(block_q, block_k))
    O, L = flash_forward(*(mem.tensor(x) for x in (Q, K, V)), mem, block_q, block_k, causal)
    O_ref, L_ref = attention(Q, K, V, causal)
    assert np.abs(O.numpy() - O_ref).max() < 1e-12
    assert np.abs(L.numpy() - L_ref).max() < 1e-12, 'L = m + log(l) for each row'


def test_reads_and_writes():
    Q, K, V = inputs(s=48)
    mem = Memory()
    flash_forward(*(mem.tensor(x) for x in (Q, K, V)), mem, 16, 12)
    # Q once (48 x 8), all of K and V once for each of the 3 query tiles, and O and L written once
    assert mem.reads == 48 * 8 + 3 * 2 * 48 * 8, 'read Q once, and K and V once per query tile'
    assert mem.writes == 48 * 8 + 48, 'write O and L once'


def test_causal_skips_tiles_above_the_diagonal():
    Q, K, V = inputs(s=64)
    mem = Memory()
    flash_forward(*(mem.tensor(x) for x in (Q, K, V)), mem, 16, 16, causal=True)
    # query tile i needs keys up to row i + 15 only: 16 + 32 + 48 + 64 = 160 rows of K and of V, not 4 x 64
    assert mem.reads == 64 * 8 + 2 * 160 * 8, 'stop loading key tiles after the query tile\'s last row'
    assert mem.writes == 64 * 8 + 64


def test_large_scores_stay_finite():
    Q, K, V = inputs()
    mem = Memory()
    O, _ = flash_forward(mem.tensor(500 * Q), mem.tensor(K), mem.tensor(V), mem, 16, 16)
    assert np.isfinite(O.numpy()).all(), 'exponentiate scores minus the running maximum'
    assert np.abs(O.numpy() - attention(500 * Q, K, V)[0]).max() < 1e-9
