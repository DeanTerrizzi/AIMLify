"""A GPT: token and position embeddings, a stack of transformer blocks, and a head that predicts the next token."""
import numpy as np

from minigrad import Tensor, nn
from minigrad.functional import cross_entropy, gelu

from .attention import CausalSelfAttention
from .layers import Embedding, LayerNorm


class MLP(nn.Module):
    def __init__(self, n_embd, seed=0):
        self.fc = nn.Linear(n_embd, 4 * n_embd, seed=seed)
        self.proj = nn.Linear(4 * n_embd, n_embd, seed=seed + 1)

    def forward(self, x):
        return self.proj(gelu(self.fc(x)))


class Block(nn.Module):
    """Pre-norm transformer block: x + attention(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, n_embd, n_head, block_size, seed=0):
        self.ln1 = LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, seed=seed)
        self.ln2 = LayerNorm(n_embd)
        self.mlp = MLP(n_embd, seed=seed + 2)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd=48, n_head=4, n_layer=2, seed=0):
        self.vocab_size, self.block_size = vocab_size, block_size
        self.tok_emb = Embedding(vocab_size, n_embd, seed=seed)
        self.pos_emb = Embedding(block_size, n_embd, seed=seed + 1)
        self.blocks = [Block(n_embd, n_head, block_size, seed=seed + 10 * (i + 1)) for i in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False, seed=seed + 2)

    def forward(self, idx, targets=None):
        """idx: (B, T) integer token ids. Returns (logits of shape (B, T, vocab_size), loss or None)."""
        idx = np.asarray(idx)
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f'sequence of length {T} is longer than block_size {self.block_size}')
        x = self.tok_emb(idx) + self.pos_emb(np.arange(T))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = cross_entropy(logits, targets) if targets is not None else None
        return logits, loss
