---
id: flash-attention
title: "FlashAttention: Attention Without the Memory Traffic"
summary: How the fastest attention kernels work. The memory traffic of standard attention, the online softmax that computes a row in pieces, tiling queries, keys and values so the score matrix never reaches HBM, the backward pass by recomputation, what FlashAttention-2 and 3 changed, causal skipping, and the related kernels for inference.
minutes: 28
xp: 120
tags: attention, gpu, flash-attention, kernels, transformers
added: 0.5.0
---

FlashAttention, introduced in 2022, made attention several times faster and let models train on much longer contexts, and it did so without changing the mathematics at all. It computes exactly the same result as ordinary attention, with far less memory traffic. It is the clearest example of the ideas in this module at work: a computation that was limited by memory, made fast by tiling, fusion and recomputation.

## Standard attention's traffic

For one head, with queries $Q$, keys $K$ and values $V$ each of shape $s \times d$ for a sequence of length $s$:

$$S = QK^\top / \sqrt{d}, \quad P = \mathrm{softmax}(S), \quad O = PV$$

Implemented directly, each step is a separate kernel, and every intermediate result makes a round trip through HBM:

1. The first matrix multiplication writes the $s \times s$ score matrix $S$.
2. Scaling and masking read it and write it back.
3. Softmax reads it and writes the probabilities $P$.
4. Dropout, during training, reads and writes $P$ again.
5. The second matrix multiplication reads $P$.

That is about eight passes over an $s \times s$ matrix, against only a few passes over the $s \times d$ inputs and output. With $s = 8{,}192$ and $d = 128$, the score matrix is 64 times bigger than $Q$. The arithmetic, about $4s^2d$ FLOPs, is modest by comparison, so standard attention is limited by memory, and its traffic grows with the square of the sequence length. Worse, $P$ must be kept for the backward pass, which takes $s^2$ values per head per layer.

## The online softmax

Fusing everything into one kernel seems impossible at first, because softmax needs the whole row: its maximum, for numerical stability, and the sum of its exponentials, to normalise. But both can be computed in pieces. Process a row in blocks, keeping a running maximum $m$ and a running sum $\ell$. When a new block of scores $x_j$ arrives:

$$m' = \max(m, \max_j x_j)$$

$$\ell' = \ell\, e^{m - m'} + \sum_j e^{x_j - m'}$$

The factor $e^{m - m'}$ rescales the earlier sum, which was computed relative to the old maximum. The output can be accumulated the same way, as an unnormalised sum that is rescaled whenever the maximum grows:

$$o' = o\, e^{m - m'} + \sum_j e^{x_j - m'} v_j$$

At the end, $O = o / \ell$. Nothing about the row needs to be known in advance.

## Tiling attention

FlashAttention combines the online softmax with the tiling from the matrix multiplication lesson. Each block of threads takes a block of $B_r$ query rows and keeps it on chip. Then it streams through the keys and values in blocks of $B_c$ rows:

1. Load the next blocks of $K$ and $V$ into shared memory.
2. Compute the $B_r \times B_c$ block of scores, on chip.
3. Update each row's running maximum and sum, and rescale the accumulated output.
4. Add this block's contribution to the output, then move on to the next block.

When the last block is done, it divides by $\ell$ and writes the output block. It also writes one extra number per row, the **log-sum-exp** $L = m + \log \ell$, for the backward pass.

The $s \times s$ matrices never exist in HBM. The traffic is reading $Q$ once, $K$ and $V$ once per block of queries, and writing $O$ once. The extra memory is $O(s)$, for the per-row statistics, instead of $O(s^2)$. Scaling, masking, softmax and dropout all happen on chip, inside the same kernel. Dropout uses a random seed to regenerate its mask, rather than storing it.

With a **causal mask**, where each token attends only to earlier ones, every block lying entirely above the diagonal is skipped without being computed. For long sequences that is about half the work.

## The backward pass

The gradients need $P$. With $dO$ the adjoint of the output, the backward pass computes:

- $dV = P^\top dO$ and $dP = dO\, V^\top$;
- $dS = P \odot (dP - D)$, where $D_i = dO_i \cdot O_i$, one number per row;
- $dQ = dS\, K / \sqrt{d}$ and $dK = dS^\top Q / \sqrt{d}$.

Rather than store $P$, FlashAttention **recomputes** it block by block from $Q$ and $K$, using the saved log-sum-exp: $P_{ij} = e^{S_{ij} - L_i}$. That costs extra arithmetic, but attention is limited by memory, so trading bytes for FLOPs makes the backward pass faster, not slower. It is activation checkpointing again, at the level of a single kernel.

## FlashAttention-2 and 3

The algorithm has been refined twice:

- **FlashAttention-2** (2023) cut the non-matrix-multiplication arithmetic, for example by dividing by $\ell$ once at the end rather than after every block. It also split the work across warps more efficiently, and parallelised over the sequence as well as over batches and heads, so that a long sequence with a small batch still fills the GPU. It roughly doubled the speed, reaching around half to three-quarters of an A100's peak.
- **FlashAttention-3** (2024) targets H100s. It uses the Tensor Memory Accelerator for asynchronous loads, and **warp specialisation**: some warps only load data while others only compute. It overlaps the softmax of one block with the matrix multiplications of another, and supports fp8, reaching about three-quarters of the H100's bf16 peak.

The lesson is the same as for matrix multiplication: the algorithm is simple, but reaching the hardware's limits takes deep knowledge of the specific GPU.

## Attention when generating

When a model generates text, each new token's single query attends to the whole KV cache. There is little arithmetic, and the cost is reading the cache, so decoding is memory-bound. Several kernels target this case:

- **FlashDecoding.** With a long context and a small batch, one query per head can't fill the GPU. FlashDecoding splits the cached keys and values into chunks, has different blocks attend to different chunks in parallel, and then merges their partial results. The merge uses the same rescaling as the online softmax: given partial results $(m_1, \ell_1, o_1)$ and $(m_2, \ell_2, o_2)$, set $m = \max(m_1, m_2)$, then add $\ell_1 e^{m_1 - m} + \ell_2 e^{m_2 - m}$, and likewise for $o$.
- **PagedAttention**, in vLLM, reads the KV cache from fixed-size pages scattered through memory, so the cache can grow without large contiguous allocations. The KV-cache lesson in The Forge covers it.
- **Grouped-query attention** shares each key and value head among several query heads, which cuts the bytes read per token.

## Using it

You rarely write these kernels yourself:

- In PyTorch, `torch.nn.functional.scaled_dot_product_attention` chooses a FlashAttention or another memory-efficient kernel automatically when the shapes, data types and mask allow.
- **FlexAttention** lets you write a custom mask or score modification, such as a sliding window, document boundaries or a relative-position bias, as a small Python function, and compiles it into a fused kernel.
- JAX users write such kernels with **Pallas**.

When attention is slow, check first that a fused kernel is actually being used. An unusual mask or data type can silently fall back to the standard version.

:::exercise
id: flash-attention-ex
title: Online softmax and blocked attention
--- prompt
Implement the core of FlashAttention in NumPy.

- `online_softmax(x, block)`: process the vector `x` in blocks of `block` values, keeping a running maximum `m` and running sum `l`, and return `(m, l)`. At the end, `m` must equal `max(x)` and `l` must equal `sum(exp(x - max(x)))`.
- `flash_attention(Q, K, V, block_q, block_k, causal=False)`: attention `softmax(Q Kᵀ / √d) V`, computed one block of queries at a time, streaming over blocks of keys and values with the online softmax. Return `(O, L)`, where `L` is each row's log-sum-exp of its scaled scores. With `causal=True`, query `i` may only attend to keys `j ≤ i`. The tests pass `K` and `V` as objects that support only `.shape` and row slices of at most `block_k` rows, such as `K[j:j + block_k]`, so the whole score matrix can't be formed.
- `merge(a, b)`: merge two partial results, each `(m, l, o)` for one query, where `o` is the unnormalised weighted sum of values.
- `standard_traffic(s, d)` and `flash_traffic(s, d, block_q)`: elements moved to or from HBM. Standard attention moves `8s² + 4sd`. FlashAttention reads `Q` and writes `O` once, and reads `K` and `V` once per block of queries.
--- starter
import math
import numpy as np


def online_softmax(x, block):
    return float(np.max(x)), float(np.sum(np.exp(x)))


def flash_attention(Q, K, V, block_q, block_k, causal=False):
    S = Q @ K.T / np.sqrt(Q.shape[1])
    P = np.exp(S - S.max(axis=1, keepdims=True))
    return P @ V / P.sum(axis=1, keepdims=True), np.zeros(Q.shape[0])


def merge(a, b):
    return a


def standard_traffic(s, d):
    return 8 * s * s + 4 * s * d


def flash_traffic(s, d, block_q):
    return 4 * s * d
--- solution
import math
import numpy as np


def online_softmax(x, block):
    m, l = -np.inf, 0.0
    for i in range(0, len(x), block):
        chunk = x[i:i + block]
        m_new = max(m, float(np.max(chunk)))
        l = l * math.exp(m - m_new) + float(np.sum(np.exp(chunk - m_new)))
        m = m_new
    return m, l


def flash_attention(Q, K, V, block_q, block_k, causal=False):
    s, d = Q.shape
    n = K.shape[0]
    scale = 1 / math.sqrt(d)
    O = np.zeros((s, V.shape[1]))
    L = np.zeros(s)
    for i in range(0, s, block_q):
        q = Q[i:i + block_q]
        rows = q.shape[0]
        m = np.full(rows, -np.inf)
        l = np.zeros(rows)
        acc = np.zeros((rows, V.shape[1]))
        for j in range(0, n, block_k):
            if causal and j > i + rows - 1:
                break
            k, v = K[j:j + block_k], V[j:j + block_k]
            scores = q @ k.T * scale
            if causal:
                qi = np.arange(i, i + rows)[:, None]
                kj = np.arange(j, j + k.shape[0])[None, :]
                scores = np.where(kj <= qi, scores, -np.inf)
            m_new = np.maximum(m, scores.max(axis=1))
            p = np.exp(scores - m_new[:, None])
            fix = np.exp(m - m_new)
            l = l * fix + p.sum(axis=1)
            acc = acc * fix[:, None] + p @ v
            m = m_new
        O[i:i + rows] = acc / l[:, None]
        L[i:i + rows] = m + np.log(l)
    return O, L


def merge(a, b):
    (m1, l1, o1), (m2, l2, o2) = a, b
    m = max(m1, m2)
    f1, f2 = math.exp(m1 - m), math.exp(m2 - m)
    return m, l1 * f1 + l2 * f2, o1 * f1 + o2 * f2


def standard_traffic(s, d):
    return 8 * s * s + 4 * s * d


def flash_traffic(s, d, block_q):
    return 2 * s * d + 2 * s * d * math.ceil(s / block_q)
--- tests
import math
import numpy as np

rng = np.random.default_rng(1)
x = rng.normal(size=37) * 5
m, l = online_softmax(x, 8)
assert abs(m - x.max()) < 1e-12 and abs(l - np.exp(x - x.max()).sum()) < 1e-9, f"Expected ({x.max()}, {np.exp(x - x.max()).sum()}), got ({m}, {l})"
big = np.array([1000.0, 1001.0, 999.0, 1002.0])
m, l = online_softmax(big, 1)
assert np.isfinite(l) and abs(l - np.exp(big - 1002).sum()) < 1e-9, "Rescaling by the running maximum keeps large scores from overflowing"


class Rows:
    def __init__(self, a, limit):
        self._a, self._limit, self.shape = a, limit, a.shape

    def __getitem__(self, key):
        assert isinstance(key, slice), "K and V only support slices of rows"
        start, stop, _ = key.indices(self._a.shape[0])
        assert stop - start <= self._limit, f"Load at most {self._limit} rows of K or V at a time"
        return self._a[key]


def naive(Q, K, V, causal=False):
    S = Q @ K.T / math.sqrt(Q.shape[1])
    if causal:
        S = np.where(np.tril(np.ones_like(S)) > 0, S, -np.inf)
    P = np.exp(S - S.max(axis=1, keepdims=True))
    return P @ V / P.sum(axis=1, keepdims=True), S.max(axis=1) + np.log(np.exp(S - S.max(axis=1, keepdims=True)).sum(axis=1))


Q, K, V = rng.normal(size=(50, 16)), rng.normal(size=(50, 16)), rng.normal(size=(50, 16))
for causal in (False, True):
    O, L = flash_attention(Q, Rows(K, 8), Rows(V, 8), 16, 8, causal)
    O_ref, L_ref = naive(Q, K, V, causal)
    assert np.allclose(O, O_ref), f"Output differs from ordinary attention (causal={causal})"
    assert np.allclose(L, L_ref), f"L should be each row's log-sum-exp of its scaled scores (causal={causal})"

q = rng.normal(size=16)
scores = K @ q / 4.0
def partial(idx):
    sc = scores[idx]
    mm = sc.max()
    w = np.exp(sc - mm)
    return mm, w.sum(), w @ V[idx]
mm, ll, oo = merge(partial(slice(0, 20)), partial(slice(20, 50)))
full = np.exp(scores - scores.max())
assert np.allclose(oo / ll, full @ V / full.sum()), "Merged partial results should equal attention over all keys"

ratio = standard_traffic(4096, 64) / flash_traffic(4096, 64, 128)
assert flash_traffic(4096, 64, 128) == 2 * 4096 * 64 * 33, f"Q and O once, K and V 32 times. Got {flash_traffic(4096, 64, 128)}"
assert ratio > 7, f"FlashAttention should move several times less data here; ratio {ratio:.1f}"
O, L = flash_attention(Q, Rows(K, 4), Rows(V, 4), 5, 4, True)
assert np.allclose(O, naive(Q, K, V, True)[0]) and np.allclose(L, naive(Q, K, V, True)[1]), "Causal attention must also work when a key block starts exactly at a query block's last row"
for first, second in ((slice(0, 20), slice(20, 50)), (slice(20, 50), slice(0, 20))):
    mm, ll, oo = merge(partial(first), partial(second))
    assert abs(mm - scores.max()) < 1e-12 and abs(ll - full.sum()) < 1e-9 and np.allclose(oo, full @ V), "Rescale both parts to the larger maximum, whichever part holds it"
assert flash_traffic(100, 64, 32) == 2 * 100 * 64 * 5, "100 queries in blocks of 32 take 4 passes over K and V, the last with only 4 queries"
--- hint
Inside each query block, keep arrays `m`, `l` and `acc` with one entry (or row) per query. For each key block: compute the scores, take `m_new = maximum(m, scores.max(axis=1))`, rescale `l` and `acc` by `exp(m - m_new)`, and add `exp(scores - m_new)` summed, and multiplied by the value block. Divide by `l` at the end, and set `L = m + log(l)`.
:::

:::quiz
Q: Standard attention keeps the s × s probability matrix for the backward pass. For s = 8,192, how many million values is that, per head per layer?
= 67.1 ~ 0.2
E: 8,192² ≈ 67.1 million, or about 134 MB per head per layer in bf16. FlashAttention keeps one number per row instead.

Q: What does the online softmax keep for each row as it streams through blocks of scores?
+ A running maximum, and a running sum relative to it
- Every score seen so far, so that the largest of them can be found at the end
- Only the largest score
- The average of the scores
E: The earlier sum is rescaled whenever the maximum grows. The rescaling factor $e^{m - m'}$ corrects earlier work done relative to an old maximum.

Q: Why does FlashAttention recompute the attention probabilities in the backward pass instead of storing them?
+ Moving them would take longer than recomputing them
- Storing them is numerically unstable for long sequences
- The backward pass needs different probabilities
- GPUs can't read stored matrices in reverse, as backward passes do
E: Attention is memory-bound, and recomputing from Q, K and the saved log-sum-exp costs extra FLOPs but moves far fewer bytes. The same trade as activation checkpointing, at the level of one kernel.

Q: In FlashAttention-2's loop order, with queries in blocks of 128 and a sequence of 4,096 tokens, how many times are K and V read from HBM?
= 32 ~ 0
E: Once per block of queries: 4,096 / 128 = 32. Q is read once and O written once.

Q: Roughly what share of the score blocks can a causal attention kernel skip for long sequences, as a percentage?
= 50 ~ 5
E: Blocks lying entirely above the diagonal need no computation.

Q: Why does FlashDecoding split a long KV cache into chunks?
+ One query alone can't keep the whole GPU busy
- To save memory, as each chunk can be freed after use
- Because the KV cache doesn't fit in HBM in one piece
- To apply a different attention mask to each chunk
E: Chunks of keys are processed in parallel, and their partial softmax results are merged. The merge rescales each partial result by $e^{m_i - m}$, exactly as the online softmax does.
:::
