---
id: gpu-profiling
title: Profiling GPU Workloads
summary: Finding out where the time really goes. Timing asynchronous work properly, why "GPU utilisation" misleads, model FLOPs utilisation, reading a profiler timeline, the usual culprits from data loading to synchronisation, judging a kernel against the roofline, and a workflow for making training and inference faster.
minutes: 25
xp: 110
tags: gpu, profiling, performance, mfu, debugging
added: 0.5.0
---

Every lesson in this module has been about making GPU work faster, and none of it helps unless you know where the time goes. Intuition is a poor guide: the operation you suspect is rarely the one that matters. This lesson covers how to measure, how to read what the tools show, and the problems you'll find most often.

## Timing correctly

GPU work is asynchronous, so a naive timer measures how long it took to *queue* the work. To time properly:

- **Warm up.** Leave out the first steps, which include compilation, library autotuning and the memory allocator growing its cache.
- **Synchronise.** Call `torch.cuda.synchronize()` before reading the clock, or record **CUDA events** on the stream, which timestamp the GPU's own progress.
- **Repeat.** Time many steps, and report the median and the spread, not a single run.
- **Keep conditions steady.** Other processes on the GPU, thermal throttling and changing input shapes all add noise.

Beware the "GPU utilisation" figure in `nvidia-smi`. It is the share of time during which *any* kernel was running, not how much of the GPU that kernel used. A single tiny kernel running at all times shows 100%, while doing perhaps 1% of what the GPU could.

## Model FLOPs utilisation

A better headline number for training is **model FLOPs utilisation** (MFU): the arithmetic the model needs, divided by what the hardware could have done in the same time. A transformer with $N$ parameters needs about $6N$ FLOPs per training token, $2N$ for the forward pass and $4N$ for the backward pass, so:

$$\text{MFU} = \frac{6N \times \text{tokens/s}}{\text{GPUs} \times \text{peak FLOP/s}}$$

Recomputation for activation checkpointing doesn't count, because the model didn't *need* it. A variant that does count it is called hardware FLOPs utilisation. Well-run large training jobs reach roughly 35–55% MFU. Reaching 20% on a single GPU is common, and anything far below that is worth investigating.

## Reading a timeline

Three tools cover most needs:

- **The PyTorch profiler** records CPU operations and GPU kernels for a few steps, and exports a timeline you can open in a trace viewer.
- **Nsight Systems** shows the whole system on one timeline: CPU threads, CUDA calls, kernels, memory copies, and communication between GPUs.
- **Nsight Compute** dissects one kernel at a time, in depth.

On a timeline, look first at the **GPU stream**. In a healthy training step, kernels run back to back. **Gaps** mean the GPU is waiting for something, and what happens on the CPU during a gap usually tells you what:

- **Python and launch overhead.** The CPU is busy launching many small operations, and the GPU finishes each one before the next arrives. Fewer, larger kernels help: compile the model, use CUDA graphs, or use larger batches.
- **Synchronisation.** `.item()`, `.cpu()`, printing a tensor, or a Python `if` on a GPU value makes the CPU wait for the GPU to finish, after which the GPU waits for the CPU to launch more work. Look for `cudaStreamSynchronize` or memory copies in the middle of the step.
- **Data loading.** The step can't start until the next batch is ready. Check this by training on one fixed batch repeatedly. If that is much faster, the input pipeline is the bottleneck: add DataLoader workers, use pinned memory and prefetching, move preprocessing offline, or use a faster storage format.
- **Copies that don't overlap.** Transfers from the host that use ordinary memory, rather than pinned memory, block the computation instead of running alongside it.
- **Communication.** In distributed training, a gradient all-reduce that doesn't overlap with the backward pass leaves the GPUs idle. The final module of this track covers this.

Then look at which kernels take the most *total* time. Matrix multiplications and attention dominating is a good sign. Many small element-wise kernels, casts, copies, or an optimiser step made of thousands of tiny per-parameter kernels all suggest something to fix. Fused or "foreach" optimisers, which update all parameters in a few kernels, often help.

## Judging a kernel

For a kernel that takes a large share of the time, compare it with the roofline. Work out its FLOPs and the bytes it must move, then calculate the best time either limit allows:

$$t_{\min} = \max\left(\frac{\text{FLOPs}}{\text{peak FLOP/s}},\ \frac{\text{bytes}}{\text{bandwidth}}\right)$$

Its efficiency is $t_{\min}$ divided by the time it actually takes:

- **Close to the memory roof:** the kernel is memory-bound and already doing well. Only moving fewer bytes will help, through fusion, lower precision or a better algorithm.
- **Close to the compute roof:** it is compute-bound and doing well. Make sure the fastest arithmetic is in use, such as bf16, or TF32 for fp32 matrix multiplications.
- **Far below both:** something else is wrong. The usual causes are too few blocks to fill the GPU, poor memory access patterns, bank conflicts, low occupancy, or launch overhead on tiny inputs. Nsight Compute's "speed of light" summary shows achieved memory and compute throughput as shares of peak, which makes this diagnosis quick.

Matrix multiplications that run well below the compute roof often have awkward shapes. Dimensions that aren't multiples of 64, or very skinny products, are the usual suspects, as the tiling lesson showed.

## Memory profiling

Out-of-memory errors and memory leaks need the memory tools from the memory-planning lesson:

- `torch.cuda.max_memory_allocated()` reports the peak.
- A **memory snapshot** shows what was alive at that moment, and which code allocated it.

Measure the peak after a few steps. The optimiser's state is allocated on its first step, so the peak usually comes later than you'd expect.

## A workflow

1. **Set a baseline.** Record throughput, in tokens or samples per second, along with MFU and peak memory.
2. **Profile a few steps**, after warming up.
3. **Fix the largest problem first.** That is usually idle time on the GPU, before slow kernels.
4. **Measure again.** Check that the loss curve still matches the baseline, since some optimisations change the numerics.
5. **Repeat,** keeping a log of what each change did.

Most training jobs that underperform do so for one of a few reasons, roughly in order of how often they occur:

- an input pipeline that can't keep up;
- synchronisation or Python overhead inside the loop;
- running in fp32 instead of bf16;
- unfused memory-bound operations;
- poorly shaped matrices;
- communication that doesn't overlap with computation.

:::exercise
id: profile-trace
title: Analyse a profiler trace
--- prompt
Kernels on one GPU stream are given as `(name, start, end)` tuples, in microseconds.

- `busy_time(intervals)`: given `(start, end)` pairs that may overlap, return the total time covered by at least one of them.
- `idle_share(kernels, start, end)`: the share of the window `[start, end]` during which no kernel ran.
- `top_kernels(kernels, n)`: total the time per kernel name, and return the `n` largest as `(name, total)` pairs, largest first.
- `mfu(params, tokens_per_second, gpus, peak)`: model FLOPs utilisation, using 6 FLOPs per parameter per token.
- `roofline_efficiency(flops, nbytes, seconds, peak, bandwidth)`: return `(kind, efficiency)`, where `kind` is `"memory-bound"` if the kernel's FLOPs per byte are below the ridge point (`peak / bandwidth`) and `"compute-bound"` otherwise, and `efficiency` is the roofline's best time divided by the actual time.
--- starter
def busy_time(intervals):
    return sum(end - start for start, end in intervals)


def idle_share(kernels, start, end):
    return 0.0


def top_kernels(kernels, n):
    return [(name, end - start) for name, start, end in kernels[:n]]


def mfu(params, tokens_per_second, gpus, peak):
    return params * tokens_per_second / peak


def roofline_efficiency(flops, nbytes, seconds, peak, bandwidth):
    return "compute-bound", flops / seconds / peak
--- solution
def busy_time(intervals):
    total, current_start, current_end = 0, None, None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        total += current_end - current_start
    return total


def idle_share(kernels, start, end):
    clipped = [(max(s, start), min(e, end)) for _, s, e in kernels if e > start and s < end]
    return 1 - busy_time(clipped) / (end - start)


def top_kernels(kernels, n):
    totals = {}
    for name, start, end in kernels:
        totals[name] = totals.get(name, 0) + (end - start)
    return sorted(totals.items(), key=lambda kv: -kv[1])[:n]


def mfu(params, tokens_per_second, gpus, peak):
    return 6 * params * tokens_per_second / (gpus * peak)


def roofline_efficiency(flops, nbytes, seconds, peak, bandwidth):
    kind = "memory-bound" if flops / nbytes < peak / bandwidth else "compute-bound"
    best = max(flops / peak, nbytes / bandwidth)
    return kind, best / seconds
--- tests
assert busy_time([(0, 10), (5, 15), (20, 25)]) == 20, f"Overlaps count once: 0–15 and 20–25. Got {busy_time([(0, 10), (5, 15), (20, 25)])}"
assert busy_time([(0, 10), (2, 3), (10, 12)]) == 12, "Nested and touching intervals"
assert busy_time([]) == 0

trace = [
    ("gemm", 0, 400), ("gelu", 400, 430), ("gemm", 430, 830), ("layernorm", 830, 900),
    ("copy", 1200, 1250), ("gemm", 1250, 1650), ("adam_step", 1700, 1720), ("adam_step", 1720, 1740),
]
idle = idle_share(trace, 0, 2000)
assert abs(idle - 610 / 2000) < 1e-9, f"The GPU is idle 900–1200, 1650–1700 and 1740–2000: 610 of 2,000 µs. Got {idle}"
assert abs(idle_share(trace, 800, 1300) - 300 / 500) < 1e-9, "Clip kernels to the window"
assert top_kernels(trace, 2) == [("gemm", 1200), ("layernorm", 70)], f"Got {top_kernels(trace, 2)}"

assert abs(mfu(7e9, 3000, 1, 989e12) - 6 * 7e9 * 3000 / 989e12) < 1e-12
assert abs(mfu(70e9, 400_000, 512, 989e12) - 0.3318) < 1e-3, f"Got {mfu(70e9, 400_000, 512, 989e12)}"

kind, eff = roofline_efficiency(2e9, 1e9, 1e-3, 300e12, 2e12)
assert kind == "memory-bound" and abs(eff - 0.5) < 1e-9, f"1 GB at 2 TB/s takes 0.5 ms at best, so 1 ms is 50% efficient. Got {kind}, {eff}"
kind, eff = roofline_efficiency(3e12, 1e9, 20e-3, 300e12, 2e12)
assert kind == "compute-bound" and abs(eff - 0.5) < 1e-9, f"3 TFLOP at 300 TFLOP/s takes 10 ms at best. Got {kind}, {eff}"
assert busy_time([(20, 25), (0, 10), (5, 15)]) == 20, "The intervals may come in any order"
assert roofline_efficiency(150, 1, 1.0, 300, 2) == ("compute-bound", 0.5), "Exactly at the ridge point counts as compute-bound"
--- hint
To merge intervals, sort them by start and sweep, extending the current interval while the next one starts before it ends. For the idle share, clip each kernel to the window before merging. The roofline's best time is the larger of FLOPs divided by peak and bytes divided by bandwidth.
:::

:::quiz
Q: `nvidia-smi` shows 100% GPU utilisation throughout training. What does that tell you?
+ Some kernel was always running, however little of the GPU it used
- The GPU is running at its peak FLOP rate, so nothing more can be gained from faster kernels
- The GPU's memory is full
- The model can't be made any faster
E: A tiny kernel running continuously shows 100%. MFU or per-kernel efficiency tells you how well the GPU is used.

Q: A 7-billion-parameter model trains at 3,000 tokens per second on one GPU with a peak of 989 TFLOP/s. What is the MFU, as a percentage?
= 12.7 ~ 0.2
E: 6 × 7 × 10⁹ × 3,000 = 1.26 × 10¹⁴ FLOP/s, which is 12.7% of 989 × 10¹².

Q: The profiler timeline shows gaps between kernels, and during them the CPU is busy in Python launching small operations. What is the best first fix?
+ Launch fewer, larger kernels
- Buy a faster GPU, which shortens every kernel
- Add more DataLoader workers
- Switch to fp32, which avoids conversions
E: Compiling the model, using CUDA graphs or increasing the batch size all do that. The GPU is waiting for the CPU. A faster GPU would just wait longer.

Q: Training gets much faster when you feed the same synthetic batch every step. What does that show?
+ The input pipeline can't keep up with the GPU
- The model is overfitting
- Synthetic data is easier to learn
- The GPU's memory is too small
E: Add workers, use pinned memory and prefetching, or move preprocessing offline.

Q: A kernel moves 1 GB, with an intensity of 2 FLOPs per byte, on a GPU with 2 TB/s of bandwidth and a 300 TFLOP/s peak. It takes 1 ms. What is its efficiency against the roofline, as a percentage?
= 50 ~ 1
E: It is memory-bound, and moving 1 GB at 2 TB/s takes 0.5 ms at best.

Q: A logging line calls `loss.item()` every step. Why can that slow training?
+ The CPU has to wait for the GPU to finish
- `.item()` copies the whole model to the CPU's memory
- It disables the compiler for the rest of the run
- It recomputes the loss from the start of the batch
E: The GPU then sits idle while the CPU launches the next step. Log every N steps, or keep running totals on the GPU and read them occasionally.
:::
