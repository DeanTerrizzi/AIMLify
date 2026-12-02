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
        # -1e9 above the diagonal: after softmax those positions get (almost exactly) zero weight.
        self.mask = np.triu(np.full((block_size, block_size), -1e9), k=1)

    def forward(self, x):
        B, T, C = x.shape
        H, D = self.n_head, C // self.n_head
        qkv = self.qkv(x)  # (B, T, 3C)
        q, k, v = qkv[:, :, :C], qkv[:, :, C : 2 * C], qkv[:, :, 2 * C :]
        # (B, T, C) → (B, H, T, D): each head works on its own D-dimensional slice.
        q = q.reshape(B, T, H, D).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, H, D).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, H, D).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(D)) + self.mask[:T, :T]
        weights = softmax(scores, axis=-1)  # (B, H, T, T)
        y = weights @ v  # (B, H, T, D)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.proj(y)
