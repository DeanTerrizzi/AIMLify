---
id: kv-cache
title: The KV Cache and Decoding
summary: Why generation caches keys and values, how big the cache gets, multi-query and grouped-query attention, paged memory and prefix caching.
minutes: 22
xp: 100
tags: kv cache, inference, attention, llm serving
---

Generating token 1,001 requires attending over the 1,000 tokens before it. Recomputing the keys and values for all of them at every step would repeat almost all the work of the previous step. The **KV cache** stores them instead, and managing it is one of the central problems of LLM serving.

## What gets cached

In each attention layer, every token produces a key and a value vector. With a causal mask, a token's key and value never change once computed, because they depend only on that token and the ones before it. So at each decode step the model:

1. computes the query, key and value for the **new** token only;
2. appends the new key and value to the cache;
3. attends from the new query over **all** cached keys and values.

Each step's attention work becomes linear in the context length instead of quadratic, at the cost of memory.

## How big is the cache?

For every layer, every KV head and every token, you store a key and a value:

$$\begin{aligned} \text{KV bytes} &= 2 \times \text{layers} \times \text{KV heads} \\ &\quad \times \text{head dim} \times \text{bytes per value} \\ &\quad \times \text{tokens} \times \text{batch} \end{aligned}$$

For a model with 32 layers, 32 heads of dimension 128 and bf16 values, that's about 0.5 MB **per token**: a single 32,000-token conversation needs about 17 GB, more than the 14 GB that the weights of a 7B model take in the same precision. The cache, not the weights, often limits how many users a GPU can serve and how long their contexts can be.

:::widget gpu-memory
{"mode": "infer", "model": 1}
:::

## Shrinking the cache

- **Multi-query attention (MQA)**: all query heads share a single key/value head.
- **Grouped-query attention (GQA)**: query heads share KV heads in groups, for example 32 query heads and 8 KV heads, which makes the cache 4× smaller with little quality loss. It's common in recent open models.
- **KV-cache quantisation**: store cached keys and values in 8 or 4 bits.
- **Sliding-window attention**: some layers only attend to the most recent tokens, so their cache is bounded.

## Managing cache memory

Requests have unpredictable lengths. Pre-allocating each request's maximum possible length wastes most of the memory. **PagedAttention** (introduced by vLLM) stores the cache in fixed-size blocks allocated on demand, like an operating system's virtual memory, which greatly increases how many requests fit at once.

**Prefix caching** reuses the cache for shared prompt prefixes (a long system prompt, a common document) across requests, cutting both memory and prefill time.

:::exercise
id: kv-cache-decode
title: Decode with a KV cache
--- prompt
Write a class `KVCache` with `append(k, v)` (each a 1-D array of length `d`) and `attend(q)` returning the softmax attention output of query `q` over all cached keys and values (scores scaled by $1/\sqrt{d}$). Then write `decode_all(Q, K, V)` that processes the rows one at a time (append row $t$'s key and value, then attend with row $t$'s query) and returns the stacked outputs. It must equal full causal attention over the whole sequence.
--- starter
import numpy as np

class KVCache:
    def __init__(self):
        self.keys, self.values = [], []
    def append(self, k, v):
        pass
    def attend(self, q):
        return np.zeros_like(q)

def decode_all(Q, K, V):
    return np.zeros_like(V)
--- solution
import numpy as np

class KVCache:
    def __init__(self):
        self.keys, self.values = [], []
    def append(self, k, v):
        self.keys.append(np.asarray(k, dtype=float))
        self.values.append(np.asarray(v, dtype=float))
    def attend(self, q):
        K = np.stack(self.keys)
        V = np.stack(self.values)
        s = K @ q / np.sqrt(len(q))
        w = np.exp(s - s.max())
        w /= w.sum()
        return w @ V

def decode_all(Q, K, V):
    cache = KVCache()
    out = []
    for q, k, v in zip(Q, K, V):
        cache.append(k, v)
        out.append(cache.attend(q))
    return np.array(out)
--- tests
import numpy as np
rng = np.random.default_rng(0)
T, d = 7, 8
Q, K, V = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, d))
scores = Q @ K.T / np.sqrt(d)
scores[np.triu(np.ones((T, T), dtype=bool), 1)] = -np.inf
W = np.exp(scores - scores.max(axis=1, keepdims=True))
W /= W.sum(axis=1, keepdims=True)
full = W @ V
out = decode_all(Q, K, V)
assert out.shape == (T, d), "One output per step"
assert np.allclose(out, full), "Token-by-token decoding with a cache must equal full causal attention"
c = KVCache()
c.append(K[0], V[0])
assert np.allclose(c.attend(Q[0]), V[0]), "With one cached token, attention returns its value"
--- hint
Keep lists of keys and values; in `attend`, stack them, compute `K @ q / sqrt(d)`, softmax, and return the weighted sum of values.
:::

:::quiz
Q: Why can keys and values of earlier tokens be cached during generation?
+ With a causal mask, a token's key and value depend only on it and earlier tokens, so they never change
- Because the weights are frozen at inference
- Because queries are cached too
E: Later tokens never influence earlier positions in a causal model.

Q: A model has 40 layers, 8 KV heads of dimension 128, and stores bf16 values. How many bytes does its KV cache use per token?
= 163840
E: 2 × 40 × 8 × 128 × 2 bytes = 163,840 bytes ≈ 160 KB per token.

Q: A model has 32 query heads and 8 KV heads (grouped-query attention). How much smaller is its KV cache than with 32 KV heads?
= 4
E: The cache scales with the number of KV heads: 32/8 = 4× smaller.

Q: What problem does PagedAttention solve?
+ Wasted memory from pre-allocating each request's maximum cache length
- Slow matrix multiplication
- Tokenisation errors
E: Allocating the cache in blocks on demand packs many more concurrent requests into GPU memory.
:::
