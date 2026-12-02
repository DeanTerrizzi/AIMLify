---
id: model
title: The transformer
file: tinygpt/model.py
xp: 80
minutes: 60
---
--- prompt
Now assemble a GPT. The architecture is the one behind GPT-2, just much smaller.

**`MLP(n_embd)`**: `fc = Linear(C, 4C)`, GELU, then `proj = Linear(4C, C)`. Attention moves information *between* positions; the MLP processes each position on its own. The 4× widening is the standard ratio.

**`Block(n_embd, n_head, block_size)`**, a *pre-norm* transformer block:

```text
x = x + attn(ln1(x))
x = x + mlp(ln2(x))
```

The `x + …` **residual connections** give gradients a direct path through every block, which is what lets transformers stack dozens of layers. Normalising *before* each sub-layer (pre-norm) trains more stably than GPT-1's post-norm.

**`GPT(vocab_size, block_size, n_embd=48, n_head=4, n_layer=2, seed=0)`**:

1. `tok_emb = Embedding(vocab_size, C)` and `pos_emb = Embedding(block_size, C)`. Attention by itself can't tell positions apart, so each position gets a learned vector added to its token's vector.
2. `blocks`: a **list** of `n_layer` blocks, then `ln_f`, a final layer norm.
3. `head = Linear(C, vocab_size, bias=False)` turns each position's vector into one score (logit) per character.

`forward(idx, targets=None)` takes `idx` of shape `(B, T)` with integer ids. It raises `ValueError` if `T > block_size`, computes `tok_emb(idx) + pos_emb(np.arange(T))`, runs the blocks, `ln_f` and `head`, and returns `(logits, loss)`. `loss` is `cross_entropy(logits, targets)` when targets are given, otherwise `None`. Keep `self.block_size` and `self.vocab_size` as attributes: generation needs them.

Use the attribute names above exactly. They become the parameter names (`blocks.0.attn.qkv.weight`, …) your saved model uses. For reproducible weights, give each sub-module its own seed, for example `seed + 10 * (i + 1)` for block `i`.

**Sanity checks the tests make**, which you should know for interviews: at initialisation the loss is close to $\ln(\text{vocab\_size})$, because the model is uncertain about everything. The parameter count is $VC + TC + L(12C^2 + 13C) + 2C + CV$. And changing a *later* token never changes an earlier position's logits.

--- starter
"""A GPT: token and position embeddings, a stack of transformer blocks, and a head that predicts the next token."""
import numpy as np

from minigrad import Tensor, nn
from minigrad.functional import cross_entropy, gelu

from .attention import CausalSelfAttention
from .layers import Embedding, LayerNorm


class MLP(nn.Module):
    def __init__(self, n_embd, seed=0):
        # TODO: self.fc (C → 4C) and self.proj (4C → C)
        raise NotImplementedError('MLP')

    def forward(self, x):
        # TODO
        raise NotImplementedError('MLP.forward')


class Block(nn.Module):
    """Pre-norm transformer block: x + attention(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, n_embd, n_head, block_size, seed=0):
        # TODO: self.ln1, self.attn, self.ln2, self.mlp
        raise NotImplementedError('Block')

    def forward(self, x):
        # TODO
        raise NotImplementedError('Block.forward')


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd=48, n_head=4, n_layer=2, seed=0):
        self.vocab_size, self.block_size = vocab_size, block_size
        # TODO: self.tok_emb, self.pos_emb, self.blocks (a list), self.ln_f, self.head (no bias)
        raise NotImplementedError('GPT')

    def forward(self, idx, targets=None):
        """idx: (B, T) integer token ids. Returns (logits of shape (B, T, vocab_size), loss or None)."""
        idx = np.asarray(idx)
        B, T = idx.shape
        # TODO
        raise NotImplementedError('GPT.forward')

--- hint
`Block.__init__`: `self.ln1 = LayerNorm(n_embd)`, `self.attn = CausalSelfAttention(n_embd, n_head, block_size, seed=seed)`, `self.ln2 = LayerNorm(n_embd)`, `self.mlp = MLP(n_embd, seed=seed + 2)`. Its forward is exactly the two residual lines above.

--- hint
`self.blocks = [Block(n_embd, n_head, block_size, seed=seed + 10 * (i + 1)) for i in range(n_layer)]`. Because it's a list, `named_parameters()` finds the blocks as `blocks.0…`, `blocks.1…`.

--- hint
In `forward`: `x = self.tok_emb(idx) + self.pos_emb(np.arange(T))` broadcasts the `(T, C)` position vectors across the batch. Then loop over the blocks, apply `self.ln_f` and `self.head`, and compute the loss only if `targets is not None`.

--- tests
import numpy as np
import pytest

from minigrad.optim import Adam
from tinygpt.model import GPT

rng = np.random.default_rng(4)


def test_logits_and_loss():
    model = GPT(vocab_size=20, block_size=8, n_embd=16, n_head=2, n_layer=2, seed=0)
    idx = rng.integers(0, 20, size=(3, 8))
    logits, loss = model(idx)
    assert logits.shape == (3, 8, 20) and loss is None
    _, loss = model(idx, rng.integers(0, 20, size=(3, 8)))
    assert loss.size == 1


def test_initial_loss_is_about_ln_vocab():
    model = GPT(62, 16, 48, 4, 2, seed=0)
    _, loss = model(rng.integers(0, 62, size=(8, 16)), rng.integers(0, 62, size=(8, 16)))
    assert abs(loss.item() - np.log(62)) < 0.3, f'a fresh model should be uncertain: loss {loss.item():.2f} vs ln(62) = {np.log(62):.2f}'


def test_parameter_count():
    V, T, C, L = 30, 12, 16, 3
    model = GPT(V, T, C, 4, L, seed=0)
    assert model.num_parameters() == V * C + T * C + L * (12 * C * C + 13 * C) + 2 * C + C * V


def test_parameter_names():
    names = [n for n, _ in GPT(10, 8, 8, 2, 1).named_parameters()]
    assert names[:2] == ['tok_emb.weight', 'pos_emb.weight'] and names[-1] == 'head.weight'
    for name in ['blocks.0.ln1.gamma', 'blocks.0.attn.qkv.weight', 'blocks.0.mlp.fc.weight', 'blocks.0.mlp.proj.bias', 'ln_f.beta']:
        assert name in names, f'missing parameter {name}'


def test_too_long_sequences_raise():
    with pytest.raises(ValueError):
        GPT(10, 8, 8, 2, 1)(np.zeros((1, 9), dtype=int))


def test_earlier_logits_ignore_later_tokens():
    model = GPT(12, 8, 16, 2, 2, seed=1)
    idx = rng.integers(0, 12, size=(1, 8))
    changed = idx.copy()
    changed[0, 5:] = (changed[0, 5:] + 1) % 12
    a, b = model(idx)[0].data, model(changed)[0].data
    assert np.allclose(a[0, :5], b[0, :5]) and not np.allclose(a[0, 5:], b[0, 5:])


def test_a_tiny_gpt_memorises_a_pattern():
    model = GPT(5, 8, 16, 2, 1, seed=0)
    opt = Adam(model.parameters(), lr=0.01)
    seq = np.array([[0, 1, 2, 3, 4, 0, 1, 2, 3]])
    for _ in range(60):
        _, loss = model(seq[:, :8], seq[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2, 'the model should memorise a short repeating sequence'
