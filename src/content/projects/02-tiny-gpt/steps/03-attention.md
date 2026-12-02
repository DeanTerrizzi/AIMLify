---
id: attention
title: Causal self-attention
file: tinygpt/attention.py
xp: 90
minutes: 75
---
--- prompt
Attention is how each position in the text gathers information from the others. Every position emits a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what will I pass on?"). A position's output is a weighted average of the values, weighted by how well its query matches each key:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V$$

Two details make it a **GPT**:

- **Causal mask $M$**: a language model predicts the next character, so position $t$ may only look at positions $\le t$. $M$ is 0 on and below the diagonal and a huge negative number (−1e9) above it. After the softmax, those future positions get weight zero.
- **Multiple heads**: split the `C` channels into `n_head` heads of `D = C / n_head` channels each. Each head attends independently (one might track rhyme, another the speaker's name), then the heads are put back together.

`__init__` sets up the pieces: `self.qkv`, one `Linear(C, 3C)` that computes queries, keys and values together; `self.proj`, a `Linear(C, C)` for the output; and the mask (yours to fill in). Write `forward(x)` for `x` of shape `(B, T, C)`:

1. `qkv = self.qkv(x)`, then slice the last axis into thirds: **q = first C channels, k = the next C, v = the last C**.
2. Reshape each to `(B, T, H, D)` and transpose to `(B, H, T, D)`, so heads act like a batch dimension.
3. Scores `q @ kᵀ` (transpose the last two axes) times $1/\sqrt{D}$, plus the mask cropped to `[:T, :T]`.
4. `softmax` over the last axis, then `@ v`, giving `(B, H, T, D)`.
5. Transpose back to `(B, T, H, D)`, reshape to `(B, T, C)`, and apply `self.proj`.

Why divide by $\sqrt{D}$? A dot product of `D` random unit-variance numbers has variance `D`. Unscaled, the softmax would saturate, putting nearly all the weight on one position, and gradients would vanish. Interviewers love this question.

--- starter
"""Causal multi-head self-attention: every position looks back at earlier positions, never ahead."""
import numpy as np

from minigrad import Tensor, nn
from minigrad.functional import softmax


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, seed=None):
        if n_embd % n_head:
            raise ValueError('n_embd must be divisible by n_head')
        self.n_embd, self.n_head = n_embd, n_head
        seed = 0 if seed is None else seed
        self.qkv = nn.Linear(n_embd, 3 * n_embd, seed=seed)
        self.proj = nn.Linear(n_embd, n_embd, seed=seed + 1)
        # TODO: self.mask, a NumPy array of shape (block_size, block_size):
        #       0 on and below the diagonal, -1e9 above it (np.triu helps)
        raise NotImplementedError('the causal mask')

    def forward(self, x):
        B, T, C = x.shape
        H, D = self.n_head, C // self.n_head
        # TODO
        raise NotImplementedError('CausalSelfAttention.forward')

--- hint
The mask in one line: `self.mask = np.triu(np.full((block_size, block_size), -1e9), k=1)`. `k=1` keeps the diagonal at zero, because a position may attend to itself.

--- hint
Slicing the thirds: `q, k, v = qkv[:, :, :C], qkv[:, :, C:2 * C], qkv[:, :, 2 * C:]`. Then `q = q.reshape(B, T, H, D).transpose(0, 2, 1, 3)`, and the same for `k` and `v`.

--- hint
`scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(D)) + self.mask[:T, :T]`, then `weights = softmax(scores, axis=-1)` and `y = weights @ v`. To merge the heads: `y.transpose(0, 2, 1, 3).reshape(B, T, C)`, then `return self.proj(y)`.

--- tests
import numpy as np
import pytest

from minigrad import Tensor
from minigrad.gradcheck import gradcheck
from tinygpt.attention import CausalSelfAttention

rng = np.random.default_rng(0)


def numpy_attention(attn, x):
    B, T, C = x.shape
    H, D = attn.n_head, C // attn.n_head
    qkv = x @ attn.qkv.weight.data + attn.qkv.bias.data
    q, k, v = (t.reshape(B, T, H, D).transpose(0, 2, 1, 3) for t in np.split(qkv, 3, axis=-1))
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
    s = np.where(np.triu(np.ones((T, T)), 1) == 1, -np.inf, s)
    w = np.exp(s - s.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    y = (w @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
    return y @ attn.proj.weight.data + attn.proj.bias.data


def test_shapes_and_parameters():
    attn = CausalSelfAttention(16, 4, block_size=8, seed=0)
    assert attn(Tensor(rng.normal(size=(2, 5, 16)))).shape == (2, 5, 16)
    assert [n for n, _ in attn.named_parameters()] == ['qkv.weight', 'qkv.bias', 'proj.weight', 'proj.bias']
    assert attn.mask.shape == (8, 8) and attn.mask[0, 1] < -1e8 and attn.mask[1, 0] == 0 and attn.mask[3, 3] == 0


def test_matches_a_plain_numpy_implementation():
    attn = CausalSelfAttention(8, 2, block_size=6, seed=3)
    x = rng.normal(size=(2, 6, 8))
    assert np.allclose(attn(Tensor(x)).data, numpy_attention(attn, x), atol=1e-8)


def test_the_future_cannot_leak():
    attn = CausalSelfAttention(8, 2, block_size=6, seed=1)
    x = rng.normal(size=(1, 6, 8))
    x2 = x.copy()
    x2[0, 4:] += 10.0
    y, y2 = attn(Tensor(x)).data, attn(Tensor(x2)).data
    assert np.allclose(y[0, :4], y2[0, :4]), 'positions 0 to 3 must not be affected by positions 4 and 5'
    assert not np.allclose(y[0, 4:], y2[0, 4:])


def test_the_first_position_only_sees_itself():
    attn = CausalSelfAttention(6, 3, block_size=4, seed=5)
    x = rng.normal(size=(1, 4, 6))
    v0 = (x[0, 0] @ attn.qkv.weight.data + attn.qkv.bias.data)[12:]
    expected = v0 @ attn.proj.weight.data + attn.proj.bias.data
    assert np.allclose(attn(Tensor(x)).data[0, 0], expected)


def test_gradients_reach_inputs_and_weights():
    attn = CausalSelfAttention(4, 2, block_size=3, seed=2)
    x, w = rng.normal(size=(1, 3, 4)), rng.normal(size=(1, 3, 4))
    gradcheck(lambda a: (attn(a) * Tensor(w)).sum(), [x])
    attn(Tensor(x)).sum().backward()
    assert all(p.grad is not None for p in attn.parameters())


def test_rejects_heads_that_do_not_divide_the_width():
    with pytest.raises(ValueError):
        CausalSelfAttention(10, 4, block_size=4)
