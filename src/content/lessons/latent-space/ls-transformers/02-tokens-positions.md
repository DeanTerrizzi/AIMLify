---
id: tokens-positions
title: Tokens and Positions
summary: How text becomes integers and how transformers know word order. BPE, WordPiece and Unigram tokenisers, vocabulary trade-offs and quirks, then absolute, relative and rotary position encodings and long-context extension.
minutes: 22
xp: 100
tags: tokenization, bpe, positional encoding, rope, long context
---

Two unglamorous design choices shape everything a language model can do: how text is cut into **tokens**, and how the model is told **where** each token sits. Plenty of odd LLM behaviour, from miscounting letters to forgetting the middle of long documents, traces back to one of the two.

## Why subwords

Whole words make a huge vocabulary and can't handle new words; single characters make sequences very long, which is expensive for attention. **Subword** tokenisers sit in between: common words become single tokens, rare words split into reusable pieces ("unbelievably" → "un", "believ", "ably").

- **Byte-pair encoding (BPE)** starts from single characters (or bytes). At each step it finds the two neighbours that occur together most often, and joins them into a new token. Used by GPT models and Llama 3. **Byte-level** BPE starts from the 256 byte values, so any input, in any script or even binary, can be encoded.
- **WordPiece**, used by BERT, is similar but chooses merges by likelihood gain rather than raw frequency.
- **Unigram language model** tokenisation (in the SentencePiece library, used by T5 and many multilingual models) starts with a large vocabulary and prunes the pieces that least hurt the likelihood.

:::widget tokenizer
{"merges": 60}
:::

## Choosing the vocabulary size

A bigger vocabulary means shorter sequences (cheaper attention, more text fits in the context) but larger embedding and output matrices, and rare tokens that get few training updates. Sizes have grown: GPT-2 used about 50k tokens, Llama 2 used 32k and Llama 3 128k, partly to cover more languages efficiently.

## Quirks that come from tokenisation

- **Spelling and counting**: the model sees " strawberry" as one or a few tokens, not ten letters, so letter-level questions are surprisingly hard.
- **Numbers**: if "1234" splits as "123" + "4" here and "12" + "34" there, arithmetic is harder to learn. Some tokenisers split digits individually for this reason.
- **Whitespace and case**: " the", "the" and "The" are different tokens with different embeddings.
- **Language cost**: languages under-represented in the tokeniser's training text need more tokens per word, so they're more expensive per sentence and fit less into the same context window.

## Why positions are needed

Attention compares every query with every key, and nothing in that computation depends on order: shuffle the tokens and each output is shuffled the same way. Without position information, "dog bites man" and "man bites dog" look identical. Position encodings fix this.

| Method | How | Used by |
|---|---|---|
| **Sinusoidal** | Add fixed sine and cosine waves of different frequencies to the embeddings | Original transformer |
| **Learned absolute** | Add a learned vector per position | GPT-2, BERT |
| **Relative bias** | Add a learned bias to attention scores based on the distance between tokens | T5 |
| **ALiBi** | Subtract a penalty proportional to distance from the scores | BLOOM, MPT |
| **Rotary (RoPE)** | Rotate queries and keys by angles proportional to position | Llama, Mistral, Qwen and most open LLMs |

Learned absolute positions can't handle sequences longer than those seen in training. Relative schemes generalise better.

## Rotary position embeddings

RoPE splits each query and key vector into pairs of coordinates and rotates pair $i$ by the angle $m\,\theta_i$, where $m$ is the token's position and $\theta_i = 10000^{-2i/d}$ ranges from fast to slow frequencies. Because rotations compose,

$$\langle R_m q,\; R_n k \rangle = \langle q,\; R_{n-m}\, k\rangle,$$

the attention score depends only on the **relative** offset $n - m$, even though each vector was rotated by its absolute position. It adds no parameters and leaves vector norms unchanged.

## Stretching the context

To use a model beyond its training length, practitioners rescale RoPE: **position interpolation** squeezes the new positions into the trained range, while NTK-aware scaling and **YaRN** adjust the frequencies more cleverly. A short fine-tune on long sequences usually follows. Even then, long-context models tend to use information at the start and end of the context better than the middle (the "lost in the middle" effect), which is why long-context evaluations test retrieval at every depth.

:::exercise
id: tok-rope
title: Rotary position embeddings
--- prompt
Write `rope(x, pos, base=10000.0)` for a 1-D vector `x` of even length `d`. For each pair $(x_{2i}, x_{2i+1})$, rotate by the angle $\text{pos} \cdot \text{base}^{-2i/d}$: the pair becomes $(x_{2i}\cos\phi - x_{2i+1}\sin\phi,\; x_{2i}\sin\phi + x_{2i+1}\cos\phi)$. Return a new array. The tests check RoPE's key property: attention scores depend only on the distance between positions.
--- starter
import numpy as np

def rope(x, pos, base=10000.0):
    return np.asarray(x, dtype=float).copy()
--- solution
import numpy as np

def rope(x, pos, base=10000.0):
    x = np.asarray(x, dtype=float)
    d = x.shape[0]
    theta = base ** (-np.arange(0, d, 2) / d)
    phi = pos * theta
    c, s = np.cos(phi), np.sin(phi)
    out = np.empty_like(x)
    out[0::2] = x[0::2] * c - x[1::2] * s
    out[1::2] = x[0::2] * s + x[1::2] * c
    return out
--- tests
import numpy as np
assert np.allclose(rope([1.0, 0.0], 1), [np.cos(1), np.sin(1)]), "A single pair at position 1 rotates by 1 radian"
rng = np.random.default_rng(0)
q, k = rng.normal(size=16), rng.normal(size=16)
assert np.allclose(rope(q, 0), q), "Position 0 means no rotation"
assert np.isclose(np.linalg.norm(rope(q, 37)), np.linalg.norm(q)), "Rotations preserve the vector's length"
s1 = rope(q, 3) @ rope(k, 10)
s2 = rope(q, 103) @ rope(k, 110)
assert np.isclose(s1, s2), "The score must depend only on the offset (here 7), not the absolute positions"
assert not np.isclose(s1, rope(q, 3) @ rope(k, 4)), "Different offsets should give different scores"
assert np.allclose(rope([0.0, 0.0, 1.0, 0.0], 50), [0, 0, np.cos(0.5), np.sin(0.5)]), "With d = 4 the second pair turns by 10000^(-1/2) = 0.01 radians per position"
--- hint
Compute the angles for all pairs at once: `theta = base ** (-np.arange(0, d, 2) / d)`. Then work on the even and odd slices: `x[0::2]` and `x[1::2]`.
:::

:::quiz
Q: Why can byte-level BPE encode any input string?
+ Its base vocabulary contains all 256 byte values, so anything can fall back to bytes
- It has a token for every word in every language
- It ignores characters it doesn't recognise
E: Unknown text simply splits into byte tokens, so there's never an out-of-vocabulary token.

Q: What does increasing vocabulary size do, all else equal?
+ Shortens sequences, but enlarges the model's matrices
- Lengthens token sequences, because every word has more pieces to choose from
- Has no effect on model size
E: Each extra token adds a row to the embedding matrix and a column to the output layer.

Q: Without any position information, what happens to self-attention?
+ It can't tell one word order from another
- It becomes causal, so it only looks backwards
- It stops working entirely, and returns zeros
E: Attention is permutation-equivariant, so "dog bites man" and "man bites dog" would look the same.

Q: RoPE makes the attention score between positions m and n depend on…
+ Only the offset n − m
- Only the absolute position m
- Neither position
E: Rotating q by m and k by n is equivalent to rotating k by n − m relative to q.
:::
