---
id: cuda-model
title: The CUDA Programming Model
summary: How you program a GPU. Host and device, kernels launched as grids of thread blocks, global indices and bounds checks, warps and what branching costs, streaming multiprocessors, occupancy and latency hiding, a parallel reduction, asynchronous execution and its pitfalls, and Triton's block-level alternative.
minutes: 27
xp: 110
tags: gpu, cuda, kernels, triton, parallel-programming
added: 0.5.0
---

The Forge explained why GPUs suit neural networks: thousands of simple cores and enormous memory bandwidth. This module is about how to program them, which you need for writing a custom kernel, understanding why one is slow, or just reading the papers that keep making attention faster. We use NVIDIA's CUDA model, because it dominates ML. AMD's HIP is nearly identical, and Apple's Metal and the cross-vendor SYCL share the same ideas.

## Host and device

A CUDA program runs on two processors. The **host** is the CPU, which runs your Python or C++. The **device** is the GPU, with its own memory. The host copies data to the device, **launches** functions called **kernels** to run there, and copies results back.

Launches are **asynchronous**. The host puts the kernel in a queue, called a **stream**, and carries on at once. Work in one stream runs in order, while separate streams can overlap, for example copying the next batch while the current one computes. Copies from ordinary host memory can't overlap with computation. They need **pinned** (page-locked) memory, which is what `pin_memory=True` in a PyTorch DataLoader provides.

## Kernels, threads and blocks

A kernel is a function that runs many times in parallel, once per **thread**. Threads are grouped into **blocks**, of up to 1,024 threads each, and the blocks form a **grid**. When you launch a kernel, you choose the number of blocks and threads per block. Each thread computes its position from built-in variables. For a one-dimensional launch, thread $t$ of block $b$, with $B$ threads per block, handles element:

$$i = b \cdot B + t$$

Here is a kernel that adds two vectors, in CUDA C:

```cpp
__global__ void add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + y[i];
}
// Launch enough blocks of 256 threads to cover n elements:
add<<<(n + 255) / 256, 256>>>(x, y, out, n);
```

The `if (i < n)` matters. The grid is rounded up to whole blocks, so the last block usually has threads with nothing to do, and without the check they would write past the end of the array.

The model's most important rule is that **blocks are independent**. They may run in any order, on any part of the GPU, all at once or a few at a time. That is what lets one compiled kernel run on a small GPU or a huge one. Threads *within* a block can cooperate: they share a fast scratchpad called **shared memory**, and can wait for each other at a barrier, `__syncthreads()`. Blocks can only communicate through the GPU's main memory, with atomic operations, or by finishing so that a later kernel can read their results. Recent GPUs relax this a little: on H100, small **clusters** of blocks can read each other's shared memory.

## Streaming multiprocessors and warps

The GPU is built from **streaming multiprocessors** (SMs): 108 on an A100, and 132 on an H100 SXM. Each SM runs several blocks at once and has its own registers, shared memory and arithmetic units, including the tensor cores that do small matrix multiplications.

Inside an SM, threads run in groups of 32 called **warps**. A warp issues one instruction at a time for all 32 threads together, so NVIDIA calls the model SIMT, for single instruction, multiple threads. Two consequences follow:

- **Divergence.** If threads in one warp take different sides of an `if`, the warp runs both sides one after the other, with the threads that didn't take a side switched off. A branch that splits every warp roughly doubles its cost. Branches that split *between* warps cost nothing extra.
- **Latency hiding.** A load from main memory takes hundreds of cycles. Instead of waiting, the SM switches to another warp that is ready, at no cost, every cycle. GPUs hide latency with **parallelism**: they need many warps resident, each with work in flight. CPUs, by contrast, rely mostly on caches and on running instructions out of order.

## Occupancy

**Occupancy** is the number of warps resident on an SM, as a share of its maximum: 64 warps, or 2,048 threads, on an A100 or H100 (many consumer GPUs have room for fewer). Each block needs registers for its threads and its share of shared memory, and the SM has fixed amounts of both, so the scarcest resource limits how many blocks fit. On an H100, an SM has 65,536 registers, up to 228 KB of shared memory, and room for at most 32 blocks.

For example, take blocks of 256 threads that use 64 registers per thread. Each block needs 16,384 registers, so only 4 blocks fit. That is 32 warps, an occupancy of 50%. Using more registers per thread, or more shared memory per block, lowers occupancy. That isn't always bad, though: the fastest matrix-multiplication kernels run at low occupancy and hide latency by having each warp keep many independent loads in flight. Occupancy is a means to an end, not a score to maximise.

## A parallel reduction

Adding up an array shows the typical pattern. Each block loads a chunk into shared memory. In the first step, each thread in the first half of the block adds the value one half-block along into its own. The second step does the same over a quarter of the block, and so on:

1. Thread $t$ adds element $t + B/2$ into element $t$, for $t < B/2$.
2. Thread $t$ adds element $t + B/4$, for $t < B/4$.
3. Continue until thread 0 holds the block's total.

That takes $\log_2 B$ steps, with a barrier after each, so that nobody reads a value before it is written. The last few steps happen within a single warp, where threads can exchange registers directly with **warp shuffle** instructions and need no shared memory or barrier. Each block then writes its partial sum. A second, tiny kernel, or atomic additions, combines them.

A reduction does one addition per value loaded, so, like other element-wise work, it runs at the speed of memory. A good one reads every value exactly once, with every load fully used.

## Asynchrony and its traps

Because launches return immediately:

- **Timing needs care.** A timer around a kernel launch measures only the launch. Call `torch.cuda.synchronize()` before stopping the clock, or use CUDA events. The profiling lesson covers this.
- **Some calls quietly force a wait.** `.item()`, `.cpu()`, printing a tensor, or a Python `if` on a GPU value all make the CPU wait for the GPU to catch up. One of them in a training loop can starve the GPU of work.
- **Errors arrive late.** An out-of-bounds access in a kernel is reported at some later call that waits for the GPU, which can be far from its cause. Setting `CUDA_LAUNCH_BLOCKING=1` runs every launch synchronously while you debug.

## Triton: programming blocks, not threads

Writing fast CUDA by hand means managing individual threads, shared memory and memory layouts, which is hard. **Triton** raises the level. You write a program for one *block of data*, using operations on whole tiles, and its compiler decides how threads map onto the tile, how to make memory accesses efficient, and when to use shared memory. Vector addition in Triton:

```python
@triton.jit
def add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)
```

The `mask` plays the role of the bounds check. `torch.compile` generates Triton kernels, and many custom kernels in research code are written in it. For the last few per cent on matrix multiplication and attention, engineers still drop down to CUDA, often with NVIDIA's CUTLASS and CuTe template libraries, or to languages built specifically for kernels.

:::exercise
id: cuda-sim
title: Simulating the CUDA model
--- prompt
Simulate the pieces of the CUDA model in plain Python.

- `grid_size(n, block)`: the number of blocks needed to cover `n` elements with `block` threads each.
- `vector_add(block_idx, thread_idx, block_dim, x, y, out)`: the body of the kernel for one thread. Compute its global index, check bounds, and write `x[i] + y[i]` into `out[i]`. (`launch` is written for you.)
- `block_reduce(values)`: a tree reduction over a block whose size is a power of two. At each step, with `stride` starting at half the size, every `t < stride` adds `values[t + stride]` into `values[t]`; then the stride halves. Return `(total, steps)`.
- `warp_passes(conditions, warp=32)`: each thread evaluates `if cond: A else: B`. A warp runs path A if any of its threads takes it, and path B if any of its threads doesn't. Return the total number of paths run, summed over all warps.
- `occupancy(threads, regs_per_thread, smem_per_block)`: blocks of `threads` threads, a multiple of 32, that fit on one SM with 2,048 thread slots, 65,536 registers, 233,472 bytes of shared memory and at most 32 blocks. Return the fraction of the SM's 64 warps that are resident.
--- starter
def grid_size(n, block):
    return n // block


def launch(kernel, grid, block, *args):
    for b in range(grid):
        for t in range(block):
            kernel(b, t, block, *args)


def vector_add(block_idx, thread_idx, block_dim, x, y, out):
    i = thread_idx
    out[i] = x[i] + y[i]


def block_reduce(values):
    return sum(values), 0


def warp_passes(conditions, warp=32):
    return len(conditions) // warp


def occupancy(threads, regs_per_thread, smem_per_block):
    return 1.0
--- solution
def grid_size(n, block):
    return (n + block - 1) // block


def launch(kernel, grid, block, *args):
    for b in range(grid):
        for t in range(block):
            kernel(b, t, block, *args)


def vector_add(block_idx, thread_idx, block_dim, x, y, out):
    i = block_idx * block_dim + thread_idx
    if i < len(out):
        out[i] = x[i] + y[i]


def block_reduce(values):
    v = list(values)
    stride, steps = len(v) // 2, 0
    while stride >= 1:
        for t in range(stride):
            v[t] += v[t + stride]
        stride //= 2
        steps += 1
    return v[0], steps


def warp_passes(conditions, warp=32):
    passes = 0
    for start in range(0, len(conditions), warp):
        group = conditions[start:start + warp]
        passes += any(group) + (not all(group))
    return passes


def occupancy(threads, regs_per_thread, smem_per_block):
    limits = [2048 // threads, 65536 // (threads * regs_per_thread), 32]
    if smem_per_block:
        limits.append(233472 // smem_per_block)
    blocks = min(limits)
    return blocks * (threads // 32) / 64
--- tests
import random

assert grid_size(1000, 256) == 4 and grid_size(1024, 256) == 4 and grid_size(1, 256) == 1, "Round up to whole blocks"

rng = random.Random(2)
n = 1000
x = [rng.random() for _ in range(n)]
y = [rng.random() for _ in range(n)]
out = [0.0] * n
launch(vector_add, grid_size(n, 256), 256, x, y, out)
assert out == [a + b for a, b in zip(x, y)], "Every element should be x[i] + y[i]; check the global index and the bounds check"

vals = [rng.randint(0, 100) for _ in range(256)]
total, steps = block_reduce(vals)
assert total == sum(vals), f"The tree should add up to {sum(vals)}, got {total}"
assert steps == 8, f"256 values take log2(256) = 8 steps, got {steps}"
assert block_reduce([5]) == (5, 0), "A block of one is already reduced"

assert warp_passes([True] * 64) == 2, "Two warps that agree run one path each"
assert warp_passes([t % 2 == 0 for t in range(64)]) == 4, "Alternating threads make every warp run both paths"
assert warp_passes([t < 32 for t in range(64)]) == 2, "A branch that splits between warps costs nothing extra"
assert warp_passes([t < 40 for t in range(64)]) == 3, "Only the second warp is split"

assert occupancy(256, 64, 0) == 0.5, f"Registers allow 4 blocks of 8 warps: 32 of 64. Got {occupancy(256, 64, 0)}"
assert occupancy(128, 32, 49152) == 0.25, f"Shared memory allows 4 blocks of 4 warps. Got {occupancy(128, 32, 49152)}"
assert occupancy(1024, 32, 0) == 1.0, "Two blocks of 1,024 threads fill the SM"
assert occupancy(32, 16, 0) == 0.5, "At most 32 blocks fit, however small they are"
one = [0.0] * 10
vector_add(1, 2, 4, list(range(10)), [10] * 10, one)
assert one == [0, 0, 0, 0, 0, 0, 16, 0, 0, 0], f"With 4 threads a block, thread 2 of block 1 handles element 1 × 4 + 2 = 6 and no other. Got {one}"
assert occupancy(96, 16, 0) == 63 / 64, "Only whole blocks fit: 2,048 // 96 = 21 blocks of 3 warps"
assert occupancy(256, 100, 0) == 0.25, "Only whole blocks fit: the registers allow 2 blocks of 8 warps, not 2.56"
--- hint
The global index is `block_idx * block_dim + thread_idx`. For warps, `any(group)` says whether path A runs and `not all(group)` whether path B runs. For occupancy, compute how many blocks each resource allows and take the smallest.
:::

:::quiz
Q: A kernel uses blocks of 256 threads to process 10,000 elements. How many blocks does the launch need?
= 40 ~ 0
E: 10,000 / 256 = 39.06, rounded up to 40. The last block's spare threads must be stopped by the bounds check.

Q: Why must CUDA blocks be independent of each other?
+ So they can run in any order, on any SM
- Blocks have no access to the GPU's global memory
- Each block runs on a different GPU in the cluster
- Blocks must finish in the order they were launched
E: That lets one kernel scale across GPUs of different sizes. Threads within a block can cooperate through shared memory and barriers. Blocks can only communicate through global memory, or through a later kernel.

Q: In a warp, half the threads take the `if` branch and half take the `else`. What happens?
+ The warp runs both branches, one after the other
- Each half runs on a different SM, so that both of the branches finish at the same time
- The compiler rejects the kernel
- Only the `if` branch runs
E: The inactive threads are switched off in the meantime. The warp issues one instruction for all 32 threads, so a split warp pays for both paths. Branches that split between warps are free.

Q: How does a GPU mostly hide the long latency of loads from main memory?
+ By keeping many warps resident and switching to one that is ready every cycle
- With a very large L1 cache for each thread
- By running instructions out of order within each thread
- By predicting which branch will be taken
E: That is why occupancy, or enough independent loads in flight per warp, matters.

Q: Blocks of 256 threads each use 128 registers per thread, on an SM with 65,536 registers and room for 64 warps. What is the occupancy, as a percentage?
= 25 ~ 0
E: Each block needs 32,768 registers, so 2 blocks fit: 16 warps of 64.

Q: You time a training step with Python's `time.time()` and it looks impossibly fast. What is the likely mistake?
+ The GPU work was only queued, not finished
- Python's timer is wrong whenever a GPU is in use
- The GPU skipped the kernels
- The data was cached from the step before this one
E: Launches return at once. `torch.cuda.synchronize()` or CUDA events give real times.
:::
