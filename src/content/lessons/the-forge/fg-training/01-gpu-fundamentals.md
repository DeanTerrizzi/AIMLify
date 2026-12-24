---
id: gpu-fundamentals
title: How GPUs Run Deep Learning
summary: Why GPUs beat CPUs for neural networks, tensor cores and memory bandwidth, arithmetic intensity and the roofline model, and why some operations can't use the hardware's full speed.
minutes: 22
xp: 90
tags: gpu, performance, roofline, infrastructure
---

Deep learning took off when researchers moved neural networks onto graphics cards. Understanding *why* GPUs are fast, and when they aren't, is the foundation of ML infrastructure work, and it explains much of the design of modern models and serving systems.

## Many simple cores

A CPU has a handful of powerful cores optimised for complex, branching, sequential code. A GPU has thousands of simpler cores, arranged in groups that run the same instruction on different data in lockstep. Neural networks are mostly huge matrix multiplications, exactly the regular, parallel arithmetic GPUs were built for.

Modern data-centre GPUs add **tensor cores**: units that multiply small matrix tiles in one step, in reduced precision (bf16, fp16, fp8). They provide most of the GPU's headline FLOP/s, which is why the 16-bit formats matter so much.

## Two speed limits

Every operation is limited by one of two things:

- **Compute**: how many floating-point operations per second the chip can do. Dense bf16 peaks are roughly 1,000 to 2,000 teraFLOP/s on recent data-centre GPUs.
- **Memory bandwidth**: how many bytes per second move between the GPU's main memory (HBM) and its cores, roughly 3 to 8 terabytes per second on the same GPUs.

Which limit applies depends on the operation's **arithmetic intensity**: FLOPs performed per byte moved.

$$I = \frac{\text{FLOPs}}{\text{bytes moved}}$$

## The roofline model

The attainable speed is

$$\text{FLOP/s} = \min\big(\text{peak compute},\; I \times \text{bandwidth}\big).$$

Below the **ridge point** ($I^* = \text{peak} / \text{bandwidth}$, roughly 150–300 FLOPs per byte on recent GPUs) an operation is **memory-bound**: the cores sit idle waiting for data. Above it, it's **compute-bound**.

:::widget roofline
:::

- **Large matrix multiplies** reuse each loaded number many times: a square $n \times n$ multiply does $2n^3$ FLOPs on about $3n^2$ values, so its intensity grows with $n$. These are compute-bound, the good case.
- **Element-wise operations** (adding tensors, activations, layer norm) do a FLOP or two per value loaded. They're badly memory-bound.
- **Generating text one token at a time** at batch size 1 reads every weight to do two FLOPs with it: an intensity near 1. That's why LLM decoding is memory-bound, and why serving systems batch many requests together.

## What engineers do about it

- **Kernel fusion**: combine several element-wise operations into one kernel so data is loaded once (what `torch.compile` and hand-written kernels do).
- **FlashAttention**: computes attention in tiles that stay in fast on-chip memory, never writing the huge attention matrix to HBM, which makes a memory-bound operation much faster.
- **Bigger batches**, to raise the arithmetic intensity of inference.
- **Lower precision** to move fewer bytes and use faster tensor cores.

The same reasoning applies at every scale: find which resource is saturated (compute, memory bandwidth, memory capacity, network) and attack that one.

:::callout tip Measure a real GPU
The [**GPU Speed** Colab notebook](https://colab.research.google.com/github/DeanTerrizzi/AIMLify/blob/main/notebooks/gpu-speed.ipynb) runs these experiments on a free cloud GPU: matrix-multiply throughput at different sizes and precisions, memory bandwidth, your GPU's machine balance, mixed-precision speed-ups and batching.
:::

:::exercise
id: gpu-roofline-time
title: Is it compute-bound or memory-bound?
--- prompt
Write `matmul_time(M, K, N, tflops, bw_tbs, bytes_per=2)` that estimates the time in seconds for an `(M×K) @ (K×N)` matrix multiply on a GPU with peak `tflops` TFLOP/s and memory bandwidth `bw_tbs` TB/s, assuming each operand is read once and the result written once. Count $2MKN$ FLOPs and $\text{bytes\_per}\,(MK + KN + MN)$ bytes. Return `(seconds, bound)` where seconds is the larger of the compute time and the memory time, and bound is `"compute"` or `"memory"` accordingly.
--- starter
def matmul_time(M, K, N, tflops, bw_tbs, bytes_per=2):
    return 0.0, "compute"
--- solution
def matmul_time(M, K, N, tflops, bw_tbs, bytes_per=2):
    flops = 2 * M * K * N
    bytes_moved = bytes_per * (M * K + K * N + M * N)
    t_compute = flops / (tflops * 1e12)
    t_memory = bytes_moved / (bw_tbs * 1e12)
    return (t_compute, "compute") if t_compute >= t_memory else (t_memory, "memory")
--- tests
t, bound = matmul_time(8192, 8192, 8192, tflops=989, bw_tbs=3.35)
assert bound == "compute", "A big square matmul is compute-bound"
assert abs(t - 2 * 8192 ** 3 / 989e12) < 1e-9, "Its time is FLOPs / peak"
t2, bound2 = matmul_time(1, 8192, 8192, tflops=989, bw_tbs=3.35)
assert bound2 == "memory", "A matrix-vector product (batch 1 decoding) is memory-bound"
assert abs(t2 - 2 * (8192 + 8192 * 8192 + 8192) / 3.35e12) < 1e-12, "Its time is bytes / bandwidth"
t3, _ = matmul_time(64, 8192, 8192, tflops=989, bw_tbs=3.35)
assert t3 < 1.05 * t2, "Processing 64 rows costs barely more than 1, because the weights are loaded once: that's why batching helps"
--- hint
Compute both times; the operation takes as long as the slower of the two.
:::

:::quiz
Q: A GPU has 1,000 TFLOP/s of compute and 4 TB/s of memory bandwidth. What is its ridge point in FLOPs per byte?
= 250
E: Ridge = peak / bandwidth = 10¹⁵ / (4 × 10¹²) = 250.

Q: Why is generating one token at a time with batch size 1 memory-bound?
+ Each weight it reads is used only once
- The GPU's compute is too slow to keep up with it
- Tokens are large data structures that fill the memory
E: That's only about two FLOPs per weight. An arithmetic intensity near 1 is far below the ridge point.

Q: What does FlashAttention mainly reduce?
+ Traffic to the GPU's main memory
- The number of attention heads, by merging those that learn similar patterns
- The number of model parameters
E: It works on tiles that stay in fast on-chip memory. It turns a memory-bound computation into one that uses the hardware far better.

Q: Which operations are typically memory-bound? (Select all that apply.)
+ Element-wise activations
+ Layer normalisation
- Large square matrix multiplications
+ Batch-1 LLM decoding
E: Big matmuls reuse data heavily and are compute-bound.
:::
