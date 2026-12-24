---
id: transformer-architecture
title: The Transformer, Block by Block
summary: From attention to a full language model. Multi-head attention, the MLP, residual streams and normalisation, encoder versus decoder designs, parameter counts, FLOPs per token and the modern LLM recipe.
minutes: 26
xp: 120
tags: transformers, attention, architecture, llm
---

You met attention in Hidden Layers. A transformer is attention plus a handful of components that make it trainable at depth. Every frontier language model is a variation on the design in this lesson, so knowing it cold (shapes, parameter counts and all) is table stakes for research and LLM interviews.

## The whole model in one picture

A decoder-only language model, like the GPT and Llama families:

1. **Embed**: each token id indexes a row of an embedding matrix, giving a vector of size $d_{\text{model}}$.
2. **Blocks**: $L$ identical transformer blocks, each refining every position's vector.
3. **Unembed**: a final normalisation, then a matrix multiply back to vocabulary size gives the logits for the next token. Many models **tie** this matrix to the embedding matrix.

## Inside a block

The modern **pre-norm** block:

$$\begin{aligned} x &\leftarrow x + \text{Attention}(\text{Norm}(x)) \\ x &\leftarrow x + \text{MLP}(\text{Norm}(x)) \end{aligned}$$

- **Multi-head attention** lets positions exchange information. Each of $h$ heads projects the input to queries, keys and values of size $d_{\text{model}}/h$, attends with a **causal mask** (no peeking at future tokens), and the concatenated heads go through an output projection $W_O$. Different heads learn different relations: the previous token, the subject of a verb, a matching bracket.
- **The MLP** (feed-forward network) processes each position independently: expand to a hidden size (classically $4d_{\text{model}}$), apply a nonlinearity, project back. Roughly two thirds of a model's parameters live here, and interpretability research suggests much of its factual knowledge does too.
- **Residual connections** let each sublayer add an update instead of replacing its input. A useful mental model is the **residual stream**: a shared vector per position that every attention head and MLP reads from and writes to.
- **Normalisation** keeps activations well scaled. The original transformer normalised *after* the residual add (post-norm), which needs careful learning-rate warmup; **pre-norm** trains stably at great depth and is now standard, usually with the cheaper **RMSNorm**.

:::widget attention
{"head": "coreference"}
:::

## Three families

| Family | Attention | Trained to | Examples and uses |
|---|---|---|---|
| **Encoder-only** | Bidirectional | Fill in masked tokens | BERT: classification, embeddings, retrieval |
| **Decoder-only** | Causal | Predict the next token | GPT, Llama, Qwen: generation, chat, most LLMs |
| **Encoder–decoder** | Encoder bidirectional, decoder causal with cross-attention | Map an input sequence to an output sequence | Original transformer, T5: translation, summarisation |

Decoder-only won for general-purpose models because next-token prediction uses every token as a training signal and turns any task into text continuation.

## Counting parameters

With $d = d_{\text{model}}$, ignoring the small biases and norm weights:

- Attention: four $d \times d$ projections ($W_Q, W_K, W_V, W_O$) $= 4d^2$.
- MLP with hidden size $4d$: two matrices $= 8d^2$.
- Per block: $12d^2$. Plus the embedding, $V \times d$ for a vocabulary of size $V$.

GPT-2 small has $d = 768$, 12 blocks and a 50,257-token vocabulary: $12 \times 12 \times 768^2 \approx 85\text{M}$ in the blocks plus about $39\text{M}$ for token embeddings and under $1\text{M}$ for learned positions, which is the familiar 124M.

## FLOPs per token

A forward pass costs about $2N$ FLOPs per token for a model with $N$ parameters (one multiply and one add per weight), plus an attention term that grows with context length. Training (forward plus backward) costs about $6N$ per token, which is where the $6ND$ rule for training compute comes from.

## The modern recipe

Most open LLMs since 2023 share a recipe: decoder-only, pre-norm with RMSNorm, **SwiGLU** MLPs (a gated variant with three matrices and a hidden size of about $\tfrac83 d$ to keep the parameter count unchanged), **rotary position embeddings** (next lesson), no biases, and **grouped-query attention** to shrink the KV cache. The differences between frontier models lie mostly in data, scale and post-training rather than in the block itself.

:::callout tip Train one yourself
The [**Tiny GPT** Colab notebook](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/tiny-gpt.ipynb) builds exactly this architecture in PyTorch (embeddings, causal multi-head attention, pre-norm blocks, tied weights) and trains it on Shakespeare in a few minutes on a free GPU.
:::

:::exercise
id: tf-multi-head
title: Causal multi-head self-attention
--- prompt
Write `mha(x, Wq, Wk, Wv, Wo, n_heads)` for an input `x` of shape `(T, d)` and four `(d, d)` weight matrices. Project to queries, keys and values; split each into `n_heads` heads of size `d // n_heads` (head `h` uses columns `h*dh` to `(h+1)*dh`); apply scaled, **causal** softmax attention in each head; concatenate the heads back to `(T, d)` and multiply by `Wo`. Use array reshapes rather than a Python loop over heads if you can.
--- starter
import numpy as np

def mha(x, Wq, Wk, Wv, Wo, n_heads):
    return x @ Wv @ Wo
--- solution
import numpy as np

def mha(x, Wq, Wk, Wv, Wo, n_heads):
    T, d = x.shape
    dh = d // n_heads
    def split(m):
        return m.reshape(T, n_heads, dh).transpose(1, 0, 2)
    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
    mask = np.triu(np.ones((T, T), dtype=bool), 1)
    scores = np.where(mask, -np.inf, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    w = np.exp(scores)
    w = w / w.sum(axis=-1, keepdims=True)
    out = (w @ v).transpose(1, 0, 2).reshape(T, d)
    return out @ Wo
--- tests
import numpy as np
rng = np.random.default_rng(0)
T, d = 6, 8
x = rng.normal(size=(T, d))
Wq, Wk, Wv, Wo = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(4))
out = mha(x, Wq, Wk, Wv, Wo, 2)
assert out.shape == (T, d), "The output should have the same shape as the input"
assert np.allclose(out[0], x[0] @ Wv @ Wo), "The first token can only attend to itself"
x2 = x.copy()
x2[4:] = rng.normal(size=(2, d))
assert np.allclose(mha(x2, Wq, Wk, Wv, Wo, 2)[:4], out[:4]), "Causal: changing later tokens must not change earlier outputs"
def reference(x, heads):
    dh = d // heads
    parts = []
    for h in range(heads):
        sl = slice(h * dh, (h + 1) * dh)
        q, k, v = x @ Wq[:, sl], x @ Wk[:, sl], x @ Wv[:, sl]
        s = q @ k.T / np.sqrt(dh) + np.triu(np.full((T, T), -1e30), 1)
        a = np.exp(s - s.max(1, keepdims=True))
        parts.append(a / a.sum(1, keepdims=True) @ v)
    return np.concatenate(parts, axis=1) @ Wo
assert np.allclose(out, reference(x, 2)), "Two-head output doesn't match a head-by-head computation"
assert np.allclose(mha(x, Wq, Wk, Wv, Wo, 4), reference(x, 4)), "Four-head output doesn't match"
assert not np.allclose(mha(x, Wq, Wk, Wv, Wo, 1), out), "Splitting into heads should change the result"
--- hint
`m.reshape(T, n_heads, dh).transpose(1, 0, 2)` gives shape `(heads, T, dh)`. Batched matrix multiplies (`q @ k.transpose(0, 2, 1)`) then handle every head at once. Mask with `np.triu(..., 1)` before the softmax, and undo the split with `.transpose(1, 0, 2).reshape(T, d)`.
:::

:::quiz
Q: Ignoring biases, norms and embeddings, roughly how many parameters does one transformer block with d_model = 1024 and a 4× MLP have?
= 12*1024^2 ~ 1%
E: 4d² for the attention projections plus 8d² for the MLP: 12 × 1024² ≈ 12.6 million.

Q: Why is pre-norm now preferred over the original post-norm arrangement?
+ It trains more stably, with less need for warmup
- It uses fewer parameters, because the two norms of each block share their weights
- It makes attention bidirectional
E: In pre-norm, the residual path is an uninterrupted identity, so gradients flow cleanly through many layers.

Q: Which family suits producing sentence embeddings for retrieval, with bidirectional attention?
+ Encoder-only (BERT-style)
- Decoder-only, as GPT-style models are
- None of them, as retrieval needs keywords
E: Bidirectional attention lets every token see the whole input; decoder-only models can also produce embeddings but must be adapted.

Q: About how many FLOPs does training a 7-billion-parameter model on one token cost (forward and backward)?
= 6*7e9 ~ 5%
E: Training costs about 6N FLOPs per token: 2N forward and 4N backward.
:::
