---
topic: gpu-efficiency
---

:::problem
id: gpu-matmul-intensity
title: Arithmetic Intensity of a Big Matmul
difficulty: 2
tags: roofline, arithmetic intensity, matmul
answer: 4096/3
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
Two 4096 × 4096 matrices in bf16 (2 bytes per number) are multiplied. Counting $2N^3$ FLOPs and assuming each input is read once and the output written once, what is the arithmetic intensity in FLOPs per byte?
--- hint
Bytes moved: three $N \times N$ matrices of 2 bytes each.
--- solution
$2N^3 / (3 \times 2N^2) = N/3 \approx 1365$ FLOPs per byte, far above the ridge point of today's GPUs (roughly 100 to 300 in 16-bit), so a large matmul is limited by compute. Intensity grows with $N$, which is why small or skinny matmuls, such as those in decoding with a batch of one, are memory-bound instead.
:::

:::problem
id: gpu-layernorm-intensity
title: Is Layer Norm Compute-Bound?
difficulty: 2
tags: roofline, memory-bound, normalisation
answer: 10/4
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A layer norm over bf16 activations reads each value once, writes it once, and does about 10 FLOPs per value. What is its arithmetic intensity, in FLOPs per byte?
--- hint
Each value costs 2 bytes to read and 2 to write.
--- solution
$10 / 4 = 2.5$ FLOPs per byte, around a hundred times below a modern GPU's ridge point. Normalisations, activations and other element-wise operations are entirely limited by memory bandwidth, so the way to speed them up is to fuse them with neighbouring operations and avoid extra trips to memory, not to reduce their arithmetic.
:::

:::problem
id: gpu-batched-decoding
title: Why Batching Speeds Up Decoding
difficulty: 2
tags: inference, batching, memory-bound
source: AIMLify
added: 0.5.0
--- prompt
Generating one token for one user takes about as long as generating one token each for 32 users in a batch. Why?
--- choices
+ Each decoding step must read all the weights from memory, which dominates the time; a batch shares that one read, so extra sequences cost little compute until the step becomes compute-bound
- The GPU runs 32 copies of the model in parallel at no cost
- Batched sequences skip the attention computation
- Small batches are slowed down by the CPU
--- hint
How many times are the weights read from memory per step, with and without batching?
--- solution
At batch size 1, each weight read from memory is used for 2 FLOPs, far too few to keep the arithmetic units busy. With 32 sequences, each weight is used 32 times per read. Throughput rises almost linearly with batch size until the arithmetic intensity reaches the GPU's ridge point or the KV caches fill memory, which is why serving systems batch aggressively.
:::

:::problem
id: gpu-register-occupancy
title: Registers Limit Occupancy
difficulty: 3
tags: cuda, occupancy, registers
answer: 0.25
tolerance: 0.01
source: AIMLify
added: 0.5.0
--- prompt
An SM has 65,536 registers and can hold at most 2,048 resident threads. A kernel uses 128 registers per thread. What occupancy (resident threads divided by the maximum) can it reach?
--- hint
How many threads' worth of registers fit on the SM?
--- solution
$65{,}536 / 128 = 512$ threads, so occupancy is $512 / 2048 = 0.25$. Lower occupancy means fewer warps to switch between while waiting for memory. That doesn't always hurt (tiled matmuls use many registers on purpose and hide latency within each thread), but for memory-bound kernels it often does. Compilers can be told to cap registers per thread, at the risk of spilling.
:::

:::problem
id: gpu-struct-of-arrays
title: Arrays of Structs on a GPU
difficulty: 2
tags: cuda, memory coalescing, data layout
source: AIMLify
added: 0.5.0
--- prompt
Particles are stored as an array of structs `{x, y, z, mass}` in 4-byte floats. A kernel where each thread reads only its particle's `x` is slow. What layout helps?
--- choices
+ A struct of arrays: separate arrays for `x`, `y`, `z` and `mass`, so consecutive threads read consecutive `x` values
- Larger thread blocks
- Storing each particle in shared memory first
- Using double precision
--- hint
With an array of structs, how far apart in memory are consecutive particles' `x` values?
--- solution
With an array of structs, consecutive threads read addresses 16 bytes apart, so each memory transaction carries only a quarter useful data. With a struct of arrays, a warp's 32 reads of `x` are contiguous and coalesce into one wide transaction. The same reasoning explains why tensors are laid out so the innermost dimension is the one threads walk along.
:::

:::problem
id: gpu-score-matrix-memory
title: The Attention Score Matrix
difficulty: 2
tags: attention, memory, flashattention
answer: 32768^2*2/1e9
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
Standard attention materialises the $N \times N$ score matrix for each head. For one head of one sequence with $N = 32{,}768$ tokens, in fp16, how many gigabytes is that matrix?
--- hint
$N^2$ entries of 2 bytes.
--- solution
$32{,}768^2 \times 2 \approx 2.15$ GB, for a single head of a single sequence, and a model has dozens of heads per layer. That's why FlashAttention's tiling, which never stores the full matrix, made long contexts practical: its memory grows linearly with $N$, not quadratically.
:::

:::problem
id: gpu-timeline-gaps
title: Gaps in the Profiler Timeline
difficulty: 2
tags: profiling, data loading, training performance
source: AIMLify
added: 0.5.0
--- prompt
A profiler timeline of training shows the GPU busy for 60 ms, then idle for 40 ms, every step. During the idle gaps, the CPU is busy in the data loader. What should you try first?
--- choices
+ Load data in parallel and ahead of time: more data-loader workers, pinned memory and prefetching, or move expensive preprocessing offline
- Buy a faster GPU
- Use a larger learning rate
- Compile the model
--- hint
The GPU is waiting for something.
--- solution
The GPU is starved: it finishes each step and waits for the next batch. A faster GPU would only make the gaps longer. Overlapping loading with computation (several workers preparing future batches) or doing decoding and augmentation ahead of time removes the gaps. Always check the timeline for idle time before optimising kernels.
:::

:::problem
id: gpu-item-sync
title: The Innocent `.item()` Call
difficulty: 2
tags: profiling, synchronisation, pytorch
source: AIMLify
added: 0.5.0
--- prompt
A training loop calls `loss.item()` every step to log the loss. Why can that slow training noticeably?
--- choices
+ Reading a GPU value on the CPU forces the CPU to wait until the GPU finishes all queued work, so the CPU can no longer queue the next step's kernels ahead of time
- `.item()` copies the whole model to the CPU
- `.item()` recomputes the loss
- Logging is slow because of string formatting
--- hint
Normally, the CPU races ahead of the GPU, launching kernels into a queue.
--- solution
Kernel launches are asynchronous, which lets the CPU stay ahead and keep the GPU's queue full. Any operation that needs a GPU result on the CPU (`.item()`, printing a tensor, converting to NumPy, data-dependent control flow) forces a synchronisation and empties the queue. Log every few steps, or accumulate on the GPU and read occasionally.
:::

:::problem
id: eff-distill-t-squared
title: Why Multiply by T Squared?
difficulty: 3
tags: distillation, temperature, gradients
source: Hinton et al. (2015)
added: 0.5.0
--- prompt
In distillation with temperature $T$, the student is trained on the teacher's softened probabilities, and the soft-target loss is multiplied by $T^2$. Why?
--- choices
+ Softening both distributions by $T$ shrinks the soft loss's gradients by about $1/T^2$, so multiplying by $T^2$ keeps its weight relative to the hard-label loss roughly constant as $T$ changes
- To make the loss positive
- Because the student has $T^2$ times fewer parameters
- To cancel the effect of the learning rate
--- hint
Differentiate the cross-entropy between softmaxes at temperature $T$ with respect to the student's logits.
--- solution
The gradient of the soft cross-entropy with respect to a logit is $(q_i - p_i)/T$, and for high temperatures $q_i - p_i$ itself shrinks like $1/T$, so the gradient scales like $1/T^2$. Without the correction, raising the temperature would quietly turn down the distillation term, and the best mixing weight would depend on $T$.
:::

:::problem
id: eff-rounding-noise
title: The Noise from Rounding
difficulty: 3
tags: quantisation, rounding error, uniform noise
answer: 0.01/sqrt(12)
tolerance: 1%
source: Classic
added: 0.5.0
--- prompt
A quantiser rounds values to a grid with step $\Delta = 0.01$. Treating the rounding error as uniform on $[-\Delta/2, \Delta/2]$, what is its root-mean-square size?
--- hint
The variance of a uniform distribution of width $\Delta$ is $\Delta^2/12$.
--- solution
$\Delta / \sqrt{12} \approx 0.0029$. Each bit of precision halves $\Delta$, adding about 6 dB of signal-to-noise ratio. This model of rounding as small independent noise is why quantisation of well-behaved weights works so well, and why outliers, which stretch $\Delta$ for everything else, hurt so much.
:::

:::problem
id: eff-smoothquant
title: Moving Outliers into the Weights
difficulty: 3
tags: quantisation, smoothquant, outliers
source: Xiao et al. (2023)
added: 0.5.0
--- prompt
Activations $X$ have a few channels with huge values, which makes them hard to quantise, while the weights $W$ are easy. SmoothQuant rewrites $XW$ as $(X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$. What does that achieve?
--- choices
+ Dividing each activation channel by $s_j$ shrinks the outlier channels, and the same factor is multiplied into the matching row of $W$, so the product is unchanged but both factors become easier to quantise
- It removes the outlier channels entirely
- It converts the activations to floating point
- It makes the weights sparse
--- hint
The product is mathematically identical. What changes is the range of each factor.
--- solution
Choosing $s_j$ around $\sqrt{\max|X_j| / \max|W_j|}$ balances the difficulty between the two. The scaling can be folded into the previous layer's weights or normalisation, so it costs nothing at inference. It's what made 8-bit activations workable for large language models without keeping outliers in 16-bit.
:::

:::problem
id: eff-fp8-formats
title: Two Kinds of FP8
difficulty: 3
tags: fp8, number formats, training
source: AIMLify
added: 0.5.0
--- prompt
FP8 training commonly uses E4M3 (4 exponent bits, 3 mantissa bits) for weights and activations in the forward pass, and E5M2 (5 exponent bits, 2 mantissa bits) for gradients. Why the difference?
--- choices
+ Gradients span a much wider range of magnitudes, so they need the extra exponent bit; forward values need the extra precision more
- E5M2 is faster on every GPU
- Gradients must be stored with more precision than weights
- E4M3 can't represent negative numbers
--- hint
Exponent bits buy range; mantissa bits buy precision.
--- solution
With only 8 bits, every format trades range against precision. Gradients vary over many orders of magnitude across layers and steps, so range matters most; activations and weights need finer steps. Even so, FP8 training needs per-tensor or per-block scaling factors to keep values inside the representable range.
:::

:::problem
id: eff-peak-activation
title: Peak Memory on a Microcontroller
difficulty: 3
tags: tinyml, activation memory, microcontrollers
answer: 96*96*16 + 48*48*32
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
On a microcontroller, a convolution reads an int8 input of $96 \times 96 \times 16$ and writes an int8 output of $48 \times 48 \times 32$. Both must be in RAM at the same time while the layer runs. How many bytes of RAM does this layer need for activations?
--- hint
One byte per int8 value.
--- solution
$147{,}456 + 73{,}728 = 221{,}184$ bytes, about 216 KB, most of a 256 KB budget. The early high-resolution layers set the peak, so designs for microcontrollers shrink them, or compute them patch by patch so only part of the feature map is in memory at once.
:::

:::problem
id: dist-zero3-memory
title: Model States per GPU with ZeRO-3
difficulty: 2
tags: zero, fsdp, memory
answer: 13e9*16/16/1e9
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A 13-billion-parameter model is trained with Adam in mixed precision, at about 16 bytes per parameter for weights, gradients and optimizer states. With ZeRO stage 3 (or FSDP) across 16 GPUs, how many gigabytes of model states does each GPU hold?
--- hint
Stage 3 shards all three kinds of state evenly.
--- solution
$13 \times 10^9 \times 16 = 208$ GB in total, divided by 16 GPUs is 13 GB each, which fits easily, leaving room for activations. Without sharding, 208 GB is more than most GPUs hold, before counting any activations. The cost is communication: every layer's parameters are gathered before use.
:::

:::problem
id: dist-bubble-microbatches
title: Enough Micro-Batches
difficulty: 3
tags: pipeline parallelism, bubble, scheduling
answer: 63
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
A pipeline has 8 stages. The bubble takes a fraction $(p - 1)/(m + p - 1)$ of each step, where $m$ is the number of micro-batches. What is the smallest $m$ that keeps the bubble at or below 10%?
--- hint
Solve $7 / (m + 7) \le 0.1$.
--- solution
$m + 7 \ge 70$, so $m \ge 63$. More micro-batches mean a larger global batch or smaller micro-batches, and very small micro-batches make each stage's matmuls inefficient. Interleaved schedules, which give each GPU several smaller stages, shrink the bubble further.
:::

:::problem
id: dist-grad-accumulation
title: Reaching the Global Batch
difficulty: 1
tags: gradient accumulation, batch size, data parallelism
answer: 1024/(8*32)
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
You want a global batch of 1,024 sequences. Each of 32 GPUs fits a micro-batch of 8 sequences. How many gradient-accumulation steps do you need per optimizer step?
--- hint
Global batch = micro-batch × GPUs × accumulation steps.
--- solution
$1024 / (8 \times 32) = 4$. Each GPU runs 4 forward and backward passes, adding up gradients, before the all-reduce and optimizer step. The result matches a true batch of 1,024, except for layers like batch normalisation that compute statistics within each micro-batch.
:::

:::problem
id: serve-littles-law
title: How Many Requests in Flight?
difficulty: 1
tags: little's law, serving, capacity planning
answer: 200
tolerance: 0
source: Classic
added: 0.5.0
--- prompt
A chat service receives 100 requests per second, and each takes 2 seconds on average from arrival to the last token. On average, how many requests are being served at once?
--- hint
Little's law: $L = \lambda W$.
--- solution
$100 \times 2 = 200$ requests in flight. That's the concurrency the fleet must hold, including each request's KV cache, so it sets memory needs as much as compute does. Little's law holds for any stable system, whatever the distributions involved.
:::

:::problem
id: serve-prefix-routing
title: Routing for the Prefix Cache
difficulty: 3
tags: serving, prefix caching, load balancing
source: AIMLify
added: 0.5.0
--- prompt
Many requests to an LLM service share the same long system prompt and few-shot examples. Each replica caches the KV entries of prefixes it has recently processed. How should the load balancer route requests?
--- choices
+ Send requests with the same prefix to the same replica where possible, balancing that against load, so most requests reuse a cached prefix instead of recomputing it
- Route purely at random to spread load
- Route every request to the least-loaded replica, ignoring prefixes
- Disable the prefix cache to keep replicas identical
--- hint
A cache only helps if the request lands where the prefix is cached.
--- solution
Random routing spreads each prefix over all replicas, so each recomputes it. Hashing on the prefix concentrates it where it's cached, cutting prefill compute and time to first token. Pure prefix affinity can overload a replica with a popular prefix, so practical routers combine the expected cache hit with each replica's current load.
:::

:::problem
id: serve-continuous-batching
title: Continuous Batching
difficulty: 2
tags: serving, batching, throughput
source: AIMLify
added: 0.5.0
--- prompt
With static batching, a batch of requests runs until its longest response finishes. What does continuous batching change?
--- choices
+ The batch is updated every decoding step: finished sequences leave and waiting requests join, so the GPU isn't held up by the longest response
- Every request gets its own GPU
- Requests are padded to the same length before starting
- The batch size is fixed at 1 to cut latency
--- hint
In a static batch, what are the GPU slots of finished sequences doing?
--- solution
Response lengths vary widely, so with static batching most slots sit idle waiting for the longest sequence, and new requests wait for the whole batch. Scheduling at the level of single steps keeps the batch full, which raises throughput several times over and cuts queueing delay. Paged KV-cache memory makes it practical by letting sequences grow without reserving space up front.
:::

:::problem
id: gpu-code-prune-24
title: 2:4 Structured Pruning
difficulty: 2
tags: pruning, sparsity, numpy
source: AIMLify
added: 0.5.0
--- prompt
Write `prune_2_4(W)`. `W` is a 2-D NumPy array whose number of columns is a multiple of 4. In every row, split the columns into consecutive groups of 4 and set the 2 entries with the smallest absolute values in each group to zero. Return a new array and leave `W` unchanged.
--- starter
import numpy as np

def prune_2_4(W):
    # TODO: this prunes by a global threshold, not per group of 4
    out = W.copy()
    out[np.abs(out) < np.median(np.abs(out))] = 0
    return out
--- reference
import numpy as np

def prune_2_4(W):
    rows, cols = W.shape
    groups = W.reshape(rows, cols // 4, 4)
    order = np.argsort(np.abs(groups), axis=-1)
    mask = np.ones_like(groups, dtype=bool)
    np.put_along_axis(mask, order[..., :2], False, axis=-1)
    return (groups * mask).reshape(rows, cols)
--- tests
import numpy as np
W = np.array([[0.1, -0.9, 0.3, 0.05, 1.0, 2.0, -3.0, 4.0],
              [5.0, 0.2, 0.1, 0.3, -0.4, 0.6, 0.5, -0.7]])
P = prune_2_4(W)
assert np.array_equal(P, [[0, -0.9, 0.3, 0, 0, 0, -3.0, 4.0], [5.0, 0, 0, 0.3, 0, 0.6, 0, -0.7]]), "Keep the 2 largest magnitudes in each group of 4"
assert W[0, 0] == 0.1, "Don't modify the input"
rng = np.random.default_rng(0)
R = rng.normal(size=(16, 64))
nz = (prune_2_4(R) != 0).reshape(16, 16, 4).sum(axis=-1)
assert np.all(nz == 2), "Exactly 2 non-zeros per group"
--- hint
Reshape to `(rows, cols // 4, 4)` so each group is one row of the last axis.
--- hint
`np.argsort` along the last axis gives the positions of the two smallest magnitudes in each group.
--- solution
Grouping by reshaping makes the rule a per-group sort. A global threshold gives about the right overall sparsity but an irregular pattern the hardware can't use: sparse tensor cores need at most two non-zeros in every group of four. In practice, pruning to 2:4 is followed by a short fine-tune to recover the accuracy lost.
:::

:::problem
id: gpu-code-blocked-attention
title: Attention in Blocks with an Online Softmax
difficulty: 3
tags: attention, online softmax, flashattention, numpy
source: AIMLify
added: 0.5.0
--- prompt
Write `attend(q, K, V, block)` for a single query vector `q` (length $d$), keys `K` ($N \times d$) and values `V` ($N \times d_v$). It returns $\mathrm{softmax}(Kq/\sqrt{d})^\top V$, but processes the keys and values `block` rows at a time, never holding all $N$ scores at once.

Keep a running maximum $m$, a running sum $\ell$ of $e^{s - m}$ and a running weighted sum of values. When a block raises the maximum, rescale $\ell$ and the running sum by $e^{m_{\text{old}} - m_{\text{new}}}$. Divide by $\ell$ at the end.
--- starter
import numpy as np

def attend(q, K, V, block):
    # TODO: process the keys in blocks with an online softmax
    s = K @ q / np.sqrt(len(q))
    p = np.exp(s) / np.exp(s).sum()
    return p @ V
--- reference
import numpy as np

def attend(q, K, V, block):
    d = len(q)
    m = -np.inf
    l = 0.0
    acc = np.zeros(V.shape[1])
    for start in range(0, len(K), block):
        s = K[start:start + block] @ q / np.sqrt(d)
        m_new = max(m, s.max())
        scale = np.exp(m - m_new)
        p = np.exp(s - m_new)
        l = l * scale + p.sum()
        acc = acc * scale + p @ V[start:start + block]
        m = m_new
    return acc / l
--- tests
import numpy as np
rng = np.random.default_rng(0)
q = rng.normal(size=8)
K = rng.normal(size=(37, 8))
V = rng.normal(size=(37, 5))
s = K @ q / np.sqrt(8)
p = np.exp(s - s.max())
ref = (p / p.sum()) @ V
for b in (1, 5, 37, 100):
    assert np.allclose(attend(q, K, V, b), ref), f"Wrong result with block size {b}"
big = attend(q * 3000, K, V, 7)
s2 = K @ (q * 3000) / np.sqrt(8)
p2 = np.exp(s2 - s2.max())
assert np.all(np.isfinite(big)) and np.allclose(big, (p2 / p2.sum()) @ V), "Large scores must not overflow"
--- hint
Start with $m = -\infty$, $\ell = 0$ and a zero accumulator; $e^{-\infty} = 0$, so the first block needs no special case.
--- hint
After each block, both $\ell$ and the accumulator are expressed relative to the current maximum.
--- solution
This is the inner loop of FlashAttention for one query. Because every partial result is stored relative to the running maximum, it can be corrected cheaply when a larger score appears, and the final division gives exactly the softmax-weighted sum. On a GPU, the same idea lets a block of queries stream through blocks of keys and values in fast on-chip memory without ever writing the $N \times N$ score matrix to main memory.
:::

:::problem
id: gpu-assist-quantize-rows
title: The Assistant's Per-Channel Quantiser
difficulty: 3
tags: quantisation, int8, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for symmetric int8 quantisation of a weight matrix `W` of shape `(out_features, in_features)`, with **one scale per output channel** (per row): `scale = max(|row|) / 127`, codes `round(W / scale)` clipped to $[-127, 127]$. `quantize(W)` returns `(q, scale)` with `scale` of shape `(out_features,)`, and `dequantize(q, scale)` returns the approximate weights. A row of all zeros must not produce NaNs.

The draft runs on the example it was tested with, but it has two bugs. Find and fix them.
--- assistant
import numpy as np

def quantize(W):
    scale = np.abs(W).max(axis=0) / 127
    q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
    return q, scale

def dequantize(q, scale):
    return q.astype(np.float32) * scale
--- reference
import numpy as np

def quantize(W):
    scale = np.abs(W).max(axis=1) / 127
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.round(W / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale

def dequantize(q, scale):
    return q.astype(np.float32) * scale[:, None]
--- tests
import numpy as np
rng = np.random.default_rng(0)
W = rng.normal(size=(6, 10)) * np.array([[0.01], [0.1], [1.0], [10.0], [0.5], [3.0]])
q, scale = quantize(W)
assert scale.shape == (6,), "One scale per output channel (row)"
assert np.allclose(scale, np.abs(W).max(axis=1) / 127)
assert q.dtype == np.int8 and np.abs(q).max() <= 127
err = np.abs(dequantize(q, scale) - W)
assert np.all(err <= scale[:, None] / 2 + 1e-6), "Each row comes back within half of its own step"
Z = np.vstack([np.zeros(4), np.array([1.0, -2.0, 0.5, 0.25])])
try:
    with np.errstate(divide="raise", invalid="raise"):
        qz, sz = quantize(Z)
except FloatingPointError:
    raise AssertionError("An all-zero row divides 0 by 0, which gives NaN: use a scale of 1 for such a row") from None
assert np.all(np.isfinite(dequantize(qz, sz))) and np.all(dequantize(qz, sz)[0] == 0), "An all-zero row stays zero, without NaNs"
--- hint
Which axis of `np.abs(W).max(...)` gives one value per row? And how must the scale be shaped to divide each row by its own scale?
--- hint
What happens in `W / scale` when a row's maximum is 0?
--- solution
Two bugs:

1. **The scales are per column, not per row.** `max(axis=0)` gives one scale per input feature. For a square matrix this even has the right shape, so it can pass a quick test while quantising the wrong groups. Use `max(axis=1)` and broadcast with `scale[:, None]`.
2. **Zero rows divide by zero.** A pruned or dead output channel has maximum 0, so `W / scale` gives NaN, which `astype(np.int8)` turns into garbage. Replace zero scales with 1.

Per-output-channel scales are the standard for weights because the scale can be applied after the integer matmul, row by row, and channels with very different ranges each get their own resolution.
:::
