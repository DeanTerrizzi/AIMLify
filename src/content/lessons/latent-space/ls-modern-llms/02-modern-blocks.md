---
id: modern-blocks
title: The Modern Transformer Block
summary: Every component of a 2025 language model block and why it is there. RMSNorm and where to normalise; QK-norm, soft-capping and z-loss for stability; gated MLPs and the 8/3 rule; sharing keys and values from multi-query attention to DeepSeek's latent attention; local and global layers; and counting parameters and FLOPs exactly.
minutes: 28
xp: 130
tags: transformer, rmsnorm, swiglu, grouped-query attention, multi-head latent attention, llm architecture
added: 0.5.0
---

The transformer lesson described the block that most open models share: pre-norm with RMSNorm, a SwiGLU MLP, rotary positions and grouped-query attention. This lesson takes each choice apart: what it does, why it beat the alternatives, and what it costs. Then you'll count a real model's parameters to the last one.

A Llama-style block maps the residual stream $x$ to:

$$h = x + \text{Attn}(\text{RMSNorm}(x))$$

$$y = h + \text{MLP}(\text{RMSNorm}(h))$$

After the last block comes one more RMSNorm and the output projection to the vocabulary.

## Normalisation

**RMSNorm** divides each token's vector by its root mean square and multiplies by a learned gain $g$:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\tfrac{1}{d}\sum_i x_i^2 + \epsilon}} \odot g$$

LayerNorm also subtracts the mean and adds a learned bias. Zhang and Sennrich (2019) found that the re-centring contributes little, and dropping it saves time on every token in every layer.

**Where to normalise** matters more. The original transformer normalised the residual stream itself, after each addition (post-norm). Gradients then pass through a normalisation in every layer, which makes deep models hard to train without long warm-ups. Pre-norm normalises only the *input* to each sublayer, so the residual stream is a clean sum that gradients flow straight through. The cost is that the stream grows as layers add to it, so later layers' contributions become relatively small. Newer models adjust this in various ways:
- **Gemma 2** normalises both the input and the output of each sublayer.
- **OLMo 2** normalises each sublayer's output before adding it to the stream, which its authors found more stable.
- **DeepNorm** keeps post-norm but scales the residual, and trained transformers with 1,000 layers.

**Keeping logits in check.** Several tricks stop attention scores or output logits from growing out of control, a common cause of loss spikes:
- **QK-norm** applies RMSNorm to queries and keys before their dot product, so attention scores can't grow without bound. OLMo 2, Gemma 3 and Qwen3 use it.
- **Soft-capping**, used in Gemma 2, squashes logits smoothly into $(-c, c)$ with $c \tanh(z/c)$. Small values pass almost unchanged, and huge ones saturate.
- **z-loss**, used in PaLM, adds a small penalty on $(\log Z)^2$, where $Z$ is the softmax's normaliser, so the output logits don't drift.

## The gated MLP

The original MLP was $\text{ReLU}(xW_1)W_2$ with a hidden size of $4d$. Most models now use a **gated** MLP. Its first layer has two halves: one passes through an activation and then multiplies the other elementwise. With SiLU, $\text{SiLU}(z) = z\,\sigma(z)$, this is **SwiGLU**:

$$\text{MLP}(x) = \big(\text{SiLU}(xW_1) \odot xW_3\big)\,W_2$$

Shazeer (2020) found that gated variants reach a lower loss at the same compute. The usual explanation is that the elementwise product lets each hidden unit switch another on or off, but the evidence is mostly empirical. With three matrices instead of two, the hidden size must shrink to keep the parameter count the same: $3\,d\,d_{\text{ff}} = 8d^2$ gives $d_{\text{ff}} = \tfrac{8}{3}d$. Many models then round up or enlarge it. Llama 3 8B uses 14,336 for $d = 4096$, which is $3.5d$.

## Sharing keys and values

During generation, every layer caches each token's keys and values. That cache, not the weights, often limits how many users a GPU can serve. The variants differ in how much they store per token:
- **Multi-head attention (MHA)** stores a key and a value for each of the $H$ heads.
- **Multi-query attention (MQA)** shares one key-value head across all query heads. That's $H$ times smaller, but quality can drop.
- **Grouped-query attention (GQA)** splits the query heads into $G$ groups, each sharing one key-value head. Llama 3 70B has 64 query heads and 8 key-value heads.

**Multi-head latent attention (MLA)**, from DeepSeek-V2, goes further. It projects each token down to a small latent vector $c$ and reconstructs every head's keys and values from $c$ with up-projection matrices. Only $c$ is cached. At inference, the up-projections can be multiplied into the query and output projections, so the full keys and values are never built. One wrinkle: RoPE rotates keys according to position, which would prevent that merging. MLA therefore adds a small separate key that carries the rotary position, shared across heads.

Per token, with $L$ layers and head dimension $d_h$, GQA caches $2\,L\,G\,d_h$ values, while MLA caches $L(d_c + d_r)$ values, for latent size $d_c$ and rotary key size $d_r$. DeepSeek-V3 has 61 layers, $d_c = 512$ and $d_r = 64$, so it caches about 70 KB per token in 16-bit precision. Full multi-head attention with its 128 heads of 128 dimensions would need almost 4 MB.

## Local and global layers

Not every layer needs the whole context. Gemma 2 alternates sliding-window layers, which see the last 4,096 tokens, with global layers. Gemma 3 uses five local layers, with a 1,024-token window, for every global one. The local layers' KV caches stay small however long the context grows, and information still travels across the whole context through the global layers.

## Smaller details that add up

- **No biases.** Most models drop the bias terms in linear layers. They add parameters and rarely help at scale, though Qwen2 kept biases on the query, key and value projections.
- **Rotary base.** Llama 3 raised RoPE's base from 10,000 to 500,000, slowing the rotation frequencies to suit longer contexts.
- **Tied embeddings.** Small models often reuse the input embedding matrix as the output projection, which saves a large share of their parameters. Large models usually keep the two separate.
- **Vocabulary size.** Vocabularies have grown from 32,000 tokens to 128,000 and more. Each text then needs fewer tokens, at the cost of larger embedding matrices.
- **Initialisation.** GPT-2 divided the initial weights of each sublayer's output projection by $\sqrt{2L}$, so that the sum of $2L$ sublayer outputs in the residual stream doesn't grow with depth.
- **Weight decay.** It is usually not applied to gains, biases or embeddings.

## Counting parameters and FLOPs

With $H$ query heads, $G$ key-value heads, head dimension $d_h$ and MLP width $d_{\text{ff}}$, each layer has:

$$P_{\text{layer}} = 2\,d\,(H + G)\,d_h + 3\,d\,d_{\text{ff}} + 2d$$

The first term is the query and output projections ($d \times H d_h$ each) plus the key and value projections ($d \times G d_h$ each). The second is the three MLP matrices, and the last is the two RMSNorm gains. Add the embeddings, the output projection unless it's tied, and the final norm's gain. For Llama 3 8B ($V$ = 128,256, $d$ = 4,096, 32 layers, $H$ = 32, $G$ = 8, $d_{\text{ff}}$ = 14,336) that comes to 8,030,261,248, the "8B" in the name. More than a tenth of it is the two embedding matrices.

A forward pass costs about **2 FLOPs per parameter per token**, a multiply and an add, plus attention. At position $t$, each layer's attention scores and weighted sum cost about $4\,t\,d$ FLOPs, which averages to about $2\,n_{\text{layers}}\,n_{\text{ctx}}\,d$ per token over a causal sequence of length $n_{\text{ctx}}$. For an 8-billion-parameter model at 8,000 tokens, attention adds about 13% to the $2N$. At 128,000 tokens, it costs twice as much as everything else.

:::exercise
id: llama-block
title: Build and count a modern block
--- prompt
Implement these in Python with NumPy. Vectors are rows, so a linear layer is `x @ W`.

- `rms_norm(x, g, eps=1e-6)`: RMSNorm over the last axis.
- `swiglu(x, W1, W3, W2)`: the gated MLP.
- `gqa_attention(x, Wq, Wk, Wv, Wo, n_heads, n_kv_heads)`: causal grouped-query attention for `x` of shape `(T, d)`. The head dimension is `Wq.shape[1] // n_heads`. Query head `h` uses key-value head `h // (n_heads // n_kv_heads)`. Scale scores by `1 / sqrt(head_dim)`, mask future positions, apply a softmax, concatenate the heads' outputs and multiply by `Wo`.
- `param_count(vocab, d, layers, heads, kv_heads, d_ff, tied=False)`: the lesson's count, including embeddings, the output projection (unless tied) and the final norm.
- `kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2)` and `mla_bytes_per_token(layers, d_latent, d_rope, bytes_per_value=2)`.
- `softcap(x, cap)`.
--- starter
import numpy as np


def rms_norm(x, g, eps=1e-6):
    x = np.asarray(x, dtype=float)
    return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True) * g


def swiglu(x, W1, W3, W2):
    return np.maximum(x @ W1, 0) @ W2


def gqa_attention(x, Wq, Wk, Wv, Wo, n_heads, n_kv_heads):
    return x @ Wq @ Wo


def param_count(vocab, d, layers, heads, kv_heads, d_ff, tied=False):
    return layers * 12 * d * d


def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2):
    return layers * kv_heads * head_dim * bytes_per_value


def mla_bytes_per_token(layers, d_latent, d_rope, bytes_per_value=2):
    return layers * d_latent * bytes_per_value


def softcap(x, cap):
    return np.clip(x, -cap, cap)
--- solution
import numpy as np


def rms_norm(x, g, eps=1e-6):
    x = np.asarray(x, dtype=float)
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps) * g


def swiglu(x, W1, W3, W2):
    a = x @ W1
    return (a / (1 + np.exp(-a)) * (x @ W3)) @ W2


def gqa_attention(x, Wq, Wk, Wv, Wo, n_heads, n_kv_heads):
    T = x.shape[0]
    dh = Wq.shape[1] // n_heads
    q = (x @ Wq).reshape(T, n_heads, dh)
    k = (x @ Wk).reshape(T, n_kv_heads, dh)
    v = (x @ Wv).reshape(T, n_kv_heads, dh)
    group = n_heads // n_kv_heads
    future = np.triu(np.ones((T, T), dtype=bool), 1)
    out = np.zeros((T, n_heads, dh))
    for h in range(n_heads):
        g = h // group
        scores = q[:, h] @ k[:, g].T / np.sqrt(dh)
        scores[future] = -np.inf
        w = np.exp(scores - scores.max(axis=1, keepdims=True))
        out[:, h] = (w / w.sum(axis=1, keepdims=True)) @ v[:, g]
    return out.reshape(T, n_heads * dh) @ Wo


def param_count(vocab, d, layers, heads, kv_heads, d_ff, tied=False):
    dh = d // heads
    per_layer = 2 * d * (heads + kv_heads) * dh + 3 * d * d_ff + 2 * d
    embeddings = vocab * d * (1 if tied else 2)
    return embeddings + layers * per_layer + d


def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_value


def mla_bytes_per_token(layers, d_latent, d_rope, bytes_per_value=2):
    return layers * (d_latent + d_rope) * bytes_per_value


def softcap(x, cap):
    return cap * np.tanh(np.asarray(x, dtype=float) / cap)
--- tests
import numpy as np

assert np.allclose(rms_norm([3.0, 4.0], 1.0), [0.848528, 1.131371], atol=1e-6), f"Divide by the root mean square, sqrt(12.5). Got {rms_norm([3.0, 4.0], 1.0)}"
assert np.allclose(rms_norm([30.0, 40.0], np.array([1.0, 2.0])), [0.848528, 2.262742], atol=1e-6), "RMSNorm ignores the scale of its input, then applies the gain"
assert np.allclose(rms_norm(np.array([[1.0, 1.0], [2.0, 0.0]]), 1.0), [[1, 1], [np.sqrt(2), 0]], atol=1e-5), "Normalise each row separately"

assert np.allclose(swiglu(np.array([1.0, -1.0]), np.eye(2), np.eye(2), np.eye(2)), [0.731059, 0.268941], atol=1e-6), "SiLU(xW1) times xW3, then W2"

single = gqa_attention(np.eye(2), np.eye(2), np.eye(2), np.eye(2), np.eye(2), 1, 1)
assert np.allclose(single, [[1, 0], [0.330238, 0.669762]], atol=1e-6), f"The first token sees only itself; the second weighs both by a softmax of scaled scores. Got {single}"
rng = np.random.default_rng(0)
T, d, H, G = 5, 8, 4, 2
dh = d // H
x = rng.normal(size=(T, d))
Wq, Wk, Wv = rng.normal(size=(d, H * dh)), rng.normal(size=(d, G * dh)), rng.normal(size=(d, G * dh))
Wo = rng.normal(size=(H * dh, d))
expand = lambda W: np.concatenate([W[:, (h // (H // G)) * dh:(h // (H // G) + 1) * dh] for h in range(H)], axis=1)
grouped = gqa_attention(x, Wq, Wk, Wv, Wo, H, G)
assert grouped.shape == (T, d)
assert np.allclose(grouped, gqa_attention(x, Wq, expand(Wk), expand(Wv), Wo, H, H)), "GQA equals full multi-head attention with each key-value head copied to its group"
changed = x.copy()
changed[-1] += 1.0
assert np.allclose(gqa_attention(changed, Wq, Wk, Wv, Wo, H, G)[:-1], grouped[:-1]), "Earlier positions must not see later ones"

assert param_count(128256, 4096, 32, 32, 8, 14336) == 8_030_261_248, f"Llama 3 8B. Got {param_count(128256, 4096, 32, 32, 8, 14336):,}"
assert param_count(128256, 8192, 80, 64, 8, 28672) == 70_553_706_496, "Llama 3 70B"
assert param_count(128256, 4096, 32, 32, 8, 14336, tied=True) == 8_030_261_248 - 128256 * 4096, "Tying removes one embedding matrix"

assert kv_bytes_per_token(80, 8, 128) == 327_680, "Llama 3 70B: 320 KiB per token"
assert mla_bytes_per_token(61, 512, 64) == 70_272, "DeepSeek-V3's latent cache"
assert kv_bytes_per_token(61, 128, 128) / mla_bytes_per_token(61, 512, 64) > 56, "MLA's cache is dozens of times smaller than full multi-head attention's"

assert abs(softcap(100.0, 30.0) - 29.9237) < 1e-4 and abs(softcap(1.0, 30.0) - 0.99963) < 1e-5, "Small values pass almost unchanged; huge ones saturate below the cap"
assert np.all(np.abs(softcap(np.array([-1e6, 1e6]), 30.0)) <= 30.0)
assert np.allclose(rms_norm([1.0, 2.0, 2.0], 1.0), [0.57735, 1.154701, 1.154701], atol=1e-6), "The mean of the squares 1, 4 and 4 is 3"
mixed = swiglu(np.array([1.0, 0.0]), np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([[2.0, 0.0], [1.0, 1.0]]), np.array([[1.0, 3.0], [0.0, 1.0]]))
assert np.allclose(mixed, [1.462117, 4.386351], atol=1e-6), f"x is a row vector, so each matrix multiplies it on the right: x @ W. Got {mixed}"
--- hint
RMSNorm: `x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps) * g`. SiLU is `a / (1 + np.exp(-a))`. For attention, reshape `x @ Wq` to `(T, n_heads, head_dim)` and the keys and values to `(T, n_kv_heads, head_dim)`, loop over query heads, and set scores above the diagonal (`np.triu(..., 1)`) to `-np.inf` before the softmax. Per layer, the parameters are `2*d*(heads + kv_heads)*head_dim + 3*d*d_ff + 2*d`.
:::

:::quiz
Q: A SwiGLU MLP should have the same number of parameters as a standard MLP with hidden size 4d. With d = 3,072, what hidden size does it need?
= 8192 ~ 0
E: 3 × d × d_ff = 8d² gives d_ff = 8d/3 = 8,192.

Q: What does RMSNorm leave out, compared with LayerNorm?
+ Subtracting the mean, and the learned bias
- Dividing by a measure of scale
- The learned gain
- Normalising each token separately
E: RMSNorm only rescales, which is cheaper and works about as well.

Q: Why is pre-norm easier to train at depth than post-norm?
+ Gradients flow straight through the residual stream
- It has fewer parameters, as the norms share their weights
- It removes the need for attention
- It normalises the gradients directly, before each update
E: Post-norm puts a normalisation on the main path in every layer, which makes deep models fragile without long warm-ups.

Q: Llama 3 70B has 80 layers and 8 key-value heads of dimension 128. How many kilobytes (1 KB = 1,000 bytes) does its KV cache take per token in 16-bit precision?
= 327.68 ~ 0.5
E: 2 × 80 × 8 × 128 × 2 bytes = 327,680 bytes.

Q: Why does multi-head latent attention need a separate small key for positions?
+ Rotating the key would stop matrices being merged
- Latent vectors can't store positions at all, only content
- To make the model larger, which improves its long contexts
- Because MLA doesn't use attention scores to find positions
E: RoPE rotates keys by position. Keeping the rotary part separate lets the rest of the key be reconstructed from the cached latent with merged matrices.

Q: What does soft-capping do to a logit of 1 with a cap of 30?
+ Leaves it almost unchanged
- Sets it to 30
- Sets it to 0
- Divides it by 30
E: 30 × tanh(1/30) ≈ 0.9996. Only very large logits are squashed.

Q: Roughly how many FLOPs does a forward pass take per parameter per token, ignoring attention?
= 2 ~ 0
E: One multiply and one add for each weight.
:::
