---
id: backward
title: Recompute, don't store
file: flash/backward.py
kind: code
xp: 80
minutes: 45
---
--- prompt
Training needs gradients, and the standard backward pass needs $P$, the $s \times s$ probabilities, which a framework keeps in memory after the forward pass. For a 32,768-token sequence, that's a billion numbers per head in every layer. FlashAttention keeps only `L` and **recomputes** $P$ tile by tile, as $P_{ij} = e^{S_{ij} - L_i}$. That costs extra arithmetic, but attention is limited by memory, so trading bytes for arithmetic makes training faster as well as lighter.

Write **`flash_backward(Q, K, V, O, L, dO, mem, block_q, block_k, causal=False)`** in this order, so that your traffic matches the tests:

1. **A first pass.** For each query tile, read `dO` and `O`, and write $D_i = dO_i \cdot O_i$ to a new tensor `D`.
2. **The main loop.** Create `dQ`, `dK` and `dV` with `mem.zeros`. For each tile of `block_k` keys, read its `K` and `V` once and start on-chip accumulators for its `dK` and `dV`. Then, for each query tile, read `Q`, `dO`, `L` and `D` for those rows, and:
   - recompute $P$ from the scores and `L`;
   - add $P^\top dO$ to the `dV` accumulator;
   - compute $dS = P \odot (dO\,V^\top - D)$;
   - add $dS\,K/\sqrt d$ to those rows of `dQ` in HBM, by reading them, adding and writing them back. On a GPU this is an atomic add, because other key tiles update the same rows at the same time;
   - add $dS^\top Q / \sqrt d$ to the `dK` accumulator.
3. After the last query tile, write the key tile's `dK` and `dV`.

With `causal=True`, mask the scores as in the forward pass, and skip query tiles entirely above the diagonal. Key tile $j$ is seen only by the query tile containing row $j$ and the tiles after it.

Keeping `K` and `V` on chip in the outer loop means `dK` and `dV` are each written once, with no atomics. `dQ` takes the atomics instead.
--- starter
"""The FlashAttention backward pass: gradients without storing the s × s probabilities, which are recomputed tile by
tile from the log-sum-exp saved by the forward pass."""
import numpy as np


def flash_backward(Q, K, V, O, L, dO, mem, block_q, block_k, causal=False):
    """The gradients of sum(O * dO) with respect to Q, K and V, given the forward pass's O and L. Every input is a
    Tensor read through `mem`. Returns (dQ, dK, dV) as Tensors. The step's instructions give the order of the loops
    and what each one reads and writes."""
    # TODO
    raise NotImplementedError('flash_backward')
--- hint
The first pass is `mem.write(D, rows, (mem.read(dO, rows) * mem.read(O, rows)).sum(axis=1))` with `rows = slice(i, i + block_q)`. In the main loop, the scores are `q @ k.T / np.sqrt(d)`. Once they're masked with `-np.inf`, `P = np.exp(scores - lse[:, None])` is exactly the forward pass's probabilities for these rows and keys.
--- hint
For causal attention, start the inner loop at `(j // block_q) * block_q`. The update to `dQ` is `mem.write(dQ, rows, mem.read(dQ, rows) + dS @ k / np.sqrt(d))`. If your gradients are right but a traffic test fails, compare your reads with the list in the instructions: every read counts.
--- tests
import numpy as np
import pytest

from flash import Memory, attention_backward, flash_backward, flash_forward


class Strict(Memory):
    """A Memory that refuses to load more than `limit` rows at once."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def read(self, tensor, rows=slice(None)):
        tile = super().read(tensor, rows)
        assert len(tile) <= self.limit, f'loaded {len(tile)} rows at once: load one tile at a time'
        return tile


def run(s=40, d=8, block_q=16, block_k=12, causal=False, seed=0, mem=None):
    rng = np.random.default_rng(seed)
    Q, K, V, dO = (rng.normal(size=(s, d)) for _ in range(4))
    forward = Memory()
    tensors = [forward.tensor(x) for x in (Q, K, V)]
    O, L = flash_forward(*tensors, forward, block_q, block_k, causal)
    mem = mem or Memory()
    grads = flash_backward(*tensors, O, L, mem.tensor(dO), mem, block_q, block_k, causal)
    return [g.numpy() for g in grads], attention_backward(Q, K, V, dO, causal), mem


@pytest.mark.parametrize('block_q, block_k', [(16, 12), (5, 9), (64, 64)])
@pytest.mark.parametrize('causal', [False, True])
def test_same_gradients_as_the_reference(block_q, block_k, causal):
    mine, reference, _ = run(block_q=block_q, block_k=block_k, causal=causal, mem=Strict(max(block_q, block_k)))
    for name, a, b in zip('QKV', mine, reference):
        assert np.abs(a - b).max() < 1e-10, f'd{name}'


def test_reads_and_writes():
    _, _, mem = run(s=48, block_q=16, block_k=12)
    # the first pass reads dO and O (2 x 48 x 8) and writes D (48)
    # each of the 4 key tiles reads K and V (2 x 12 x 8) and writes dK and dV once
    # each of the 4 x 3 pairs of tiles reads Q, dO, L, D and dQ (16 x (8 + 8 + 1 + 1 + 8)) and writes dQ (16 x 8)
    assert mem.reads == 2 * 48 * 8 + 4 * 2 * 12 * 8 + 12 * 16 * (8 + 8 + 1 + 1 + 8)
    assert mem.writes == 48 + 4 * 2 * 12 * 8 + 12 * 16 * 8


def test_causal_skips_tiles_above_the_diagonal():
    _, _, full = run(s=48, block_q=16, block_k=16)
    _, _, causal = run(s=48, block_q=16, block_k=16, causal=True)
    # key tile j is seen only from query tile j onwards: 3 + 2 + 1 = 6 pairs of tiles instead of 9
    assert full.reads - causal.reads == 3 * 16 * (8 + 8 + 1 + 1 + 8)
    assert full.writes - causal.writes == 3 * 16 * 8
