---
id: efficient-architectures
title: Efficient Architectures
summary: Getting more capability per FLOP and per byte. Mixture-of-experts routing and load balancing, local and linear attention, compressed KV caches, state space models like Mamba, and hybrids.
minutes: 24
xp: 120
tags: mixture of experts, mamba, state space models, efficient attention
---

A dense transformer spends the same compute on every token through every parameter, and its attention cost grows quadratically with context length. Research on efficient architectures attacks both: **sparsity** (use only part of the model per token) and **cheaper sequence mixing** (avoid comparing every token with every other).

## Mixture of experts

A **mixture-of-experts** (MoE) layer replaces the single MLP in a block with $E$ expert MLPs and a small **router**. For each token, the router scores the experts, keeps the top $k$, and combines their outputs weighted by a softmax over the selected scores.

- **Total versus active parameters**: Mixtral 8x7B has about 47B parameters in total but uses only about 13B per token (2 of 8 experts). You get the knowledge capacity of a large model at the compute cost of a smaller one.
- **Memory is not saved**: every expert must be in GPU memory, so MoE models need as much memory as dense models of the same total size. With **expert parallelism** different GPUs hold different experts, and tokens are shuffled between them with all-to-all communication.
- **Load balancing**: left alone, routers collapse onto a few favourite experts. An auxiliary loss rewards spreading tokens evenly, and a **capacity factor** caps how many tokens an expert accepts per batch (overflow tokens skip the layer).
- **Fine-grained experts**: DeepSeek's MoE models use many small experts plus always-on **shared experts**, which improves specialisation.

## Cheaper attention

- **Local (sliding-window) attention** limits each token to the previous $w$ tokens: linear cost, and stacked layers still pass information further. Mistral 7B used a 4,096-token window. Longformer-style models add a few global tokens that attend everywhere.
- **Linear attention** replaces the softmax with a kernel feature map so attention can be computed as a running sum: linear time and constant memory, but noticeably weaker at precise recall.
- **FlashAttention** isn't an approximation at all. It computes exact attention while avoiding writing the full $T \times T$ matrix to slow GPU memory, which cuts memory use and wall-clock time.
- **Smaller KV caches**: grouped-query attention shares keys and values across heads (see the KV-cache lesson), and DeepSeek's **multi-head latent attention** caches a compressed low-rank latent instead of full keys and values.

## State space models

A **state space model** (SSM) mixes the sequence with a linear recurrence:

$$h_t = A h_{t-1} + B x_t, \qquad y_t = C h_t.$$

The same computation can be unrolled as a long convolution, which trains in parallel like a transformer, or run as a recurrence, which generates each token with a **fixed-size state** instead of a growing KV cache. S4 (2021) made this work on long sequences. **Mamba** (2023) made $A$, $B$ and $C$ depend on the input (a **selective** SSM), so the model can choose what to remember or forget, and paired it with a hardware-aware parallel scan.

The catch is that a fixed-size state compresses the past, so pure SSMs are weaker than attention at copying or retrieving exact details from far back in the context. **Hybrids** such as Jamba keep a few attention layers among many Mamba layers (plus MoE) to get most of the efficiency with strong recall.

| | Dense attention | Sliding window | SSM (Mamba) |
|---|---|---|---|
| Training cost in sequence length | Quadratic | Linear | Linear |
| Memory per generated token | KV cache grows with context | Bounded by window | Fixed-size state |
| Exact recall from far back | Strong | Only within the window | Weaker |

:::exercise
id: eff-moe-routing
title: Top-k mixture-of-experts routing
--- prompt
Write `top_k_route(logits, k)` for router logits of shape `(T, E)`: return `idx` with shape `(T, k)` holding each token's top-`k` expert indices (highest logit first) and `weights` with shape `(T, k)`, a softmax over just those `k` logits. Then write `moe_layer(x, W_router, experts, k)`: compute `logits = x @ W_router`, route, and return the output where each row is $\sum_j w_j \cdot \text{expert}_{\text{idx}_j}(x_t)$. Each expert is a function that takes and returns a vector.
--- starter
import numpy as np

def top_k_route(logits, k):
    logits = np.asarray(logits, dtype=float)
    idx = np.argmax(logits, axis=1)[:, None]
    return idx, np.ones_like(idx, dtype=float)

def moe_layer(x, W_router, experts, k):
    return np.array([experts[0](row) for row in np.asarray(x, dtype=float)])
--- solution
import numpy as np

def top_k_route(logits, k):
    logits = np.asarray(logits, dtype=float)
    idx = np.argsort(-logits, axis=1, kind='stable')[:, :k]
    top = np.take_along_axis(logits, idx, axis=1)
    w = np.exp(top - top.max(axis=1, keepdims=True))
    return idx, w / w.sum(axis=1, keepdims=True)

def moe_layer(x, W_router, experts, k):
    x = np.asarray(x, dtype=float)
    idx, w = top_k_route(x @ W_router, k)
    out = np.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(k):
            out[t] += w[t, j] * experts[idx[t, j]](x[t])
    return out
--- tests
import numpy as np
logits = np.array([[2.0, 1.0, 0.0, -1.0], [0.0, 3.0, 2.9, 0.0]])
idx, w = top_k_route(logits, 2)
assert np.asarray(idx).tolist() == [[0, 1], [1, 2]], "Pick each token's two highest-scoring experts, best first"
assert np.allclose(w[0], [np.e / (np.e + 1), 1 / (np.e + 1)]), "Weights are a softmax over the selected logits only"
assert np.allclose(np.sum(w, axis=1), 1), "Each token's weights should sum to 1"
experts = [lambda v, s=s: s * v for s in (1.0, 2.0, 3.0, 4.0)]
x = np.eye(2)
out = moe_layer(x, logits, experts, 2)
assert np.allclose(out[0], (w[0, 0] * 1 + w[0, 1] * 2) * x[0]), "Token 0 should mix experts 0 and 1"
assert np.allclose(out[1], (w[1, 0] * 2 + w[1, 1] * 3) * x[1]), "Token 1 should mix experts 1 and 2"
out1 = moe_layer(x, logits, experts, 1)
assert np.allclose(out1, [[1.0, 0.0], [0.0, 2.0]]), "With k = 1, each token goes entirely to its best expert"
three = moe_layer(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), logits, experts, 1)
assert np.allclose(three, [[1.0, 0.0], [0.0, 2.0], [2.0, 2.0]]), "Route every token: there can be more tokens than dimensions"
--- hint
`np.argsort(-logits, axis=1)[:, :k]` gives the top-k indices in descending order, and `np.take_along_axis(logits, idx, axis=1)` fetches their logits. Subtract the row max before exponentiating.
:::

:::quiz
Q: An MoE model has 8 experts per layer and routes each token to 2. What fraction of the expert parameters does each token use?
= 2/8
E: Only the selected experts run, so compute per token scales with active, not total, parameters.

Q: What does mixture-of-experts not save, compared with a dense model of the same total size?
+ GPU memory: all experts must be loaded
- Compute per token
- Training FLOPs per token
E: MoE trades memory for compute: big capacity, small active compute.

Q: Why do MoE models add a load-balancing loss?
+ So that a few experts don't get all the tokens
- To make the experts identical by the end of training
- To reduce the vocabulary size that each expert has to learn
E: Balanced routing keeps every expert trained and avoids overflowing popular experts.

Q: What is a known weakness of pure state space models like Mamba compared with attention?
+ Recalling exact details from far back, because the past is compressed into a fixed-size state
- They can't be trained in parallel
- Their memory per token grows with context length
E: That's why hybrids keep some attention layers.
:::
