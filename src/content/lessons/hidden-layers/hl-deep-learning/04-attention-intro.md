---
id: attention-intro
title: "Attention: The Big Idea"
summary: Queries, keys and values, scaled dot-product attention, causal masks and multiple heads, the mechanism at the heart of every transformer.
minutes: 22
xp: 80
tags: attention, transformers, deep learning
---

In the sentence "The cat sat on the mat because **it** was tired", what does "it" refer to? To understand any word you need to look at other words, and *which* ones depends on the word. **Attention** is a learned, differentiable way for each position in a sequence to look at every other position and decide what's relevant. It's the core of the transformer, and therefore of modern AI.

## Queries, keys and values

Each token's vector $x_i$ is projected three ways with learned matrices:

- a **query** $q_i = W_Q x_i$: what am I looking for?
- a **key** $k_j = W_K x_j$: what do I contain?
- a **value** $v_j = W_V x_j$: what do I pass on if selected?

Token $i$ scores every token $j$ by the dot product $q_i \cdot k_j$, turns the scores into weights with a softmax, and outputs the weighted average of the values. Stacked as matrices, for a whole sequence at once:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.$$

$QK^\top$ is a $T \times T$ matrix of scores (every query against every key); softmax runs along each row; multiplying by $V$ mixes the values.

:::widget attention
{"head": "coreference"}
:::

## Why scale by the square root of d?

If the components of $q$ and $k$ have unit variance, their dot product has variance $d_k$. With $d_k = 128$ that's a standard deviation of about 11, so scores of ±20 are common, and softmax would put essentially all the weight on one token, with near-zero gradients everywhere else. Dividing by $\sqrt{d_k}$ keeps the scores around unit scale. Toggle the scaling in the lab and watch the attention sharpen.

## Masking

A language model predicts the next token, so position $i$ must not see positions after it, or it would just copy the answer. A **causal mask** sets the scores for $j > i$ to $-\infty$ before the softmax, so their weights are exactly zero. Padding masks similarly hide padding tokens in batches of different-length sequences.

## Multiple heads

One attention pattern can't capture everything: one head might track which noun a pronoun refers to, another the previous token, another syntax. **Multi-head attention** runs $h$ attention operations in parallel with separate projections, each in a $d/h$-dimensional subspace, then concatenates the results and projects them back. The lab's three heads show patterns similar to ones found in real trained models.

## Cost

The score matrix is $T \times T$, so attention's compute and memory grow **quadratically** with sequence length. At 100,000 tokens that's $10^{10}$ entries per head per layer. Much of the work on long-context models (FlashAttention, sparse and linear attention, KV-cache tricks) is about this one term. You'll meet them in The Forge and Latent Space.

:::callout interview Interview insight
"Implement scaled dot-product attention with a causal mask in NumPy" is one of the most common ML coding questions of the transformer era. Know the shapes cold: $Q$ is $(T, d_k)$, $K^\top$ is $(d_k, T)$, the scores and weights are $(T, T)$, $V$ is $(T, d_v)$, and the output is $(T, d_v)$.
:::

:::exercise
id: dl-attention
title: Scaled dot-product attention
--- prompt
Write `attention(Q, K, V, causal=False)` for 2-D arrays `Q` `(T, d)`, `K` `(T, d)` and `V` `(T, dv)`. Compute the scores $QK^\top/\sqrt{d}$; if `causal`, set the entries above the diagonal to `-np.inf`; apply a numerically stable row-wise softmax; and return `(output, weights)` with shapes `(T, dv)` and `(T, T)`.
--- starter
import numpy as np

def attention(Q, K, V, causal=False):
    T = len(Q)
    w = np.full((T, T), 1.0 / T)
    return w @ V, w
--- solution
import numpy as np

def attention(Q, K, V, causal=False):
    Q, K, V = (np.asarray(a, dtype=float) for a in (Q, K, V))
    scores = Q @ K.T / np.sqrt(Q.shape[-1])
    if causal:
        T = len(Q)
        scores = np.where(np.triu(np.ones((T, T), dtype=bool), k=1), -np.inf, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    w = np.exp(scores)
    w = w / w.sum(axis=-1, keepdims=True)
    return w @ V, w
--- tests
import numpy as np
rng = np.random.default_rng(0)
T, d = 5, 8
Q, K, V = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, 3))
out, w = attention(Q, K, V)
assert out.shape == (5, 3) and w.shape == (5, 5), "Output (T, dv), weights (T, T)"
assert np.allclose(w.sum(axis=1), 1), "Each row of weights is a probability distribution"
ref = np.exp(Q @ K.T / np.sqrt(d))
ref /= ref.sum(axis=1, keepdims=True)
assert np.allclose(w, ref), "Use scores Q·Kᵀ/√d and a softmax over each row"
outc, wc = attention(Q, K, V, causal=True)
assert np.allclose(np.triu(wc, k=1), 0), "With the causal mask, no position attends to the future"
assert np.allclose(outc[0], V[0]), "The first position can only attend to itself"
big = attention(Q * 1000, K, V)[1]
assert np.all(np.isfinite(big)), "Large scores must not overflow: subtract the row maximum before exponentiating"
--- hint
Scores: `Q @ K.T / np.sqrt(d)`. Mask with `np.triu(..., k=1)`. Subtract each row's max, exponentiate, normalise, then multiply by `V`.
:::

:::quiz
Q: In self-attention over a sequence of 1,024 tokens, how many entries does one head's score matrix have?
= 1048576
E: T × T = 1,024² = 1,048,576. Attention is quadratic in sequence length.

Q: What does the causal mask prevent?
+ Positions attending to tokens that come after them
- Attention to padding tokens only
- The use of the softmax
E: Language models predict the next token, so they must not see it.

Q: Why are attention scores divided by √d_k?
+ Otherwise large dot products saturate the softmax
- To make the weights sum to 1, as a probability distribution must
- To save memory
E: Dot products grow with d_k, and a saturated softmax has vanishing gradients. Scaling keeps the score variance near 1 regardless of the head dimension.

Q: Which statements about multi-head attention are true? (Select all that apply.)
+ Each head has its own query, key and value projections
+ Heads can specialise in different relationships
- All heads must attend to the same tokens
+ The heads' outputs are concatenated and projected back to the model width
E: Separate projections let heads learn different patterns, which is the point of having many.
:::
