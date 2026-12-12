---
id: decode
title: Split the cache
file: flash/decode.py
kind: code
xp: 60
minutes: 30
---
--- prompt
When a model generates text, each new token's single query attends to the whole KV cache. There's almost no arithmetic: the cost is reading the cache. A decoding kernel gives each (sequence, head) pair to one streaming multiprocessor, or SM. With one long conversation and 32 heads, that's 32 blocks of work, so an A100 with 108 SMs is mostly idle. **FlashDecoding** splits the cache into chunks, attends to each chunk in parallel, and merges the results with the same rescaling as the online softmax.

1. **`partial(q, K, V)`**: one query against one chunk, not yet normalised. Return `(m, l, o)`: the chunk's largest scaled score $m$, then $\ell = \sum_j e^{s_j - m}$ and $o = \sum_j e^{s_j - m} V_j$.
2. **`combine(a, b)`**: two partial results as one. Rescale both to $m = \max(m_a, m_b)$, so $\ell = \ell_a e^{m_a - m} + \ell_b e^{m_b - m}$, and the same for $o$.
3. **`split_decode(q, K, V, splits)`**: split the cache into `splits` chunks with `np.array_split`, combine their partial results in order, and return $o / \ell$.
4. **`decode_time(batch, heads, length, d, splits, gpu, bytes_per_element=2)`**: a simple model of the time.
   - There are `batch × heads × splits` units of work. Each reads its chunk's keys and values: $2 \lceil \text{length} / \text{splits} \rceil\, d$ elements.
   - The units run in waves of `gpu['sms']`, one per SM.
   - Assume each SM can stream only its share of the bandwidth, `gpu['bandwidth'] / gpu['sms']`. The time is then the number of waves times one unit's bytes over that share.
   - With more than one split, add `gpu['launch']` for the second kernel, which merges the partial results.

The model leaves out a lot, but it captures the effect that matters: an idle SM wastes its share of the bandwidth.
--- starter
"""FlashDecoding: one new token's attention over a long cache, split into chunks that run in parallel."""
import numpy as np


def partial(q, K, V):
    """Attention of one query over one chunk of the cache, before normalising: (m, l, o), the chunk's largest scaled
    score, the sum of exp(score - m), and the sum of the values weighted by exp(score - m)."""
    # TODO
    raise NotImplementedError('partial')


def combine(a, b):
    """Two chunks' partial results as one, both rescaled to the larger maximum, as in the online softmax."""
    # TODO
    raise NotImplementedError('combine')


def split_decode(q, K, V, splits):
    """Attention for one query: split the cache into `splits` nearly equal chunks with np.array_split, compute each
    chunk's partial result, combine them in order, and normalise."""
    # TODO
    raise NotImplementedError('split_decode')


def decode_time(batch, heads, length, d, splits, gpu, bytes_per_element=2):
    """Predicted seconds for the attention of one decoding step (see the step's instructions)."""
    # TODO
    raise NotImplementedError('decode_time')
--- hint
`scores = K @ q / np.sqrt(len(q))`, then `m = scores.max()` and `w = np.exp(scores - m)`, so `l = w.sum()` and `o = w @ V`. In `combine`, `f1 = np.exp(m1 - m)` and `f2 = np.exp(m2 - m)`: one is 1 and the other at most 1, so nothing can overflow.
--- hint
`units = batch * heads * splits`, `waves = -(-units // gpu['sms'])` and `rows = -(-length // splits)` round up. One unit moves `2 * rows * d * bytes_per_element` bytes at `gpu['bandwidth'] / gpu['sms']` bytes a second.
--- tests
import numpy as np
import pytest

from flash import attention, combine, decode_time, partial, split_decode


def cache(n=1000, d=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=d), rng.normal(size=(n, d)), rng.normal(size=(n, d))


def test_partial_by_hand():
    q = np.array([2.0, 0.0, 0.0, 0.0])  # sqrt(d) is 2, so the scores are the first column of K
    K = np.array([[1.0, 0, 0, 0], [3.0, 0, 0, 0]])
    V = np.array([[1.0, 0.0], [0.0, 1.0]])
    m, l, o = partial(q, K, V)
    assert m == pytest.approx(3.0)
    assert l == pytest.approx(np.exp(-2) + 1)
    assert o == pytest.approx([np.exp(-2), 1.0])


@pytest.mark.parametrize('splits', [1, 2, 7, 64, 1000])
def test_splitting_changes_nothing(splits):
    q, K, V = cache()
    exact = attention(q[None, :], K, V)[0][0]
    assert np.abs(split_decode(q, K, V, splits) - exact).max() < 1e-12


def test_combine_is_stable_and_order_free():
    a = (1000.0, 2.0, np.array([2.0, 4.0]))
    b = (0.0, 3.0, np.array([3.0, 3.0]))
    m, l, o = combine(a, b)
    assert m == 1000.0 and np.isfinite(l), 'rescale to the larger maximum: never compute e to the 1000'
    assert np.allclose(o / l, [1.0, 2.0]), 'b counts e^-1000 times as much, so a decides the output'
    c = (999.0, 1.0, np.array([0.0, 5.0]))
    left, right = combine(combine(a, b), c), combine(a, combine(c, b))
    assert all(np.allclose(x, y) for x, y in zip(left, right)), 'chunks can be combined in any order'


def test_decode_time_by_hand():
    gpu = {'sms': 4, 'bandwidth': 4e9, 'launch': 1e-6}  # each SM streams a quarter: 1e9 bytes a second
    one = 2 * 1000 * 10 * 2 / 1e9  # one head's keys and values: 2 x 1,000 rows x 10 x 2 bytes
    assert decode_time(1, 2, 1000, 10, 1, gpu) == pytest.approx(one), 'two heads: two units, one wave'
    assert decode_time(1, 2, 1000, 10, 2, gpu) == pytest.approx(one / 2 + 1e-6), 'four chunks fill the four SMs'
    assert decode_time(1, 2, 1000, 10, 3, gpu) == pytest.approx(2 * 2 * 334 * 10 * 2 / 1e9 + 1e-6), 'six chunks take two waves'
