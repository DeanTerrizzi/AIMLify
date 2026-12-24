---
id: gpus-efficiency-scale
title: GPUs, Efficiency & Scale
description: Memory-bound kernels, compression, parallelism and LLM serving.
icon: Microchip
---

Q: Arithmetic intensity
A: FLOPs per byte moved to and from memory. Below the hardware's ratio of compute to bandwidth (the roofline's ridge point), a kernel is memory-bound; above it, compute-bound.

Q: Why are elementwise ops and layer norm memory-bound?
A: They do a handful of operations per element read and written, far below the hundreds of FLOPs per byte a modern GPU needs to keep its compute busy.

Q: Kernel fusion
A: Combine several operations into one kernel so intermediate results stay in registers or shared memory instead of round-tripping through GPU memory. The main win of compilers such as torch.compile.

Q: GPU memory hierarchy
A: Registers and shared memory (on-chip, fast, small) in each streaming multiprocessor, then an L2 cache, then high-bandwidth memory (large and much slower). Fast kernels tile their work to reuse on-chip data.

Q: Occupancy
A: Active warps per streaming multiprocessor as a share of the maximum. Too many registers or too much shared memory per thread lowers it, leaving fewer warps to hide memory latency.

Q: Memory coalescing
A: When the threads of a warp read consecutive addresses, the hardware serves them in a few wide transactions; scattered reads need many. Layouts such as structure-of-arrays help.

Q: FlashAttention's idea
A: Compute attention tile by tile with an online softmax, never writing the full score matrix to GPU memory. Same result, far less memory traffic, and memory use linear in sequence length.

Q: Online softmax
A: Keep a running maximum and a running sum of exponentials, rescaling the sum whenever the maximum changes, so softmax can be computed in one pass over blocks.

Q: Knowledge distillation loss
A: Train a student to match the teacher's probabilities softened by a temperature $T$, mixed with the usual label loss. Multiply the soft term by $T^2$ so its gradients keep their size.

Q: Post-training quantisation versus quantisation-aware training
A: PTQ converts a trained model to low precision using a little calibration data: cheap, with small losses at 8 bits. QAT simulates quantisation during training and holds up better at 4 bits and below.

Q: Why activation outliers make int8 hard
A: A few channels with huge activations force a coarse scale on everything else. Per-channel scales, keeping outliers in higher precision, or SmoothQuant (shifting the difficulty into the weights) fix it.

Q: 2:4 structured sparsity
A: In every group of 4 consecutive weights, at most 2 are non-zero. Recent NVIDIA GPUs can multiply matrices with this pattern up to twice as fast; zeros scattered at random rarely give any speed-up.

Q: Data, tensor and pipeline parallelism
A: Data: copies of the model on different batches, with gradients averaged. Tensor: each layer's matrices split across GPUs. Pipeline: layers split into stages. Large runs combine all three.

Q: ZeRO stages
A: Shard the optimiser states (stage 1), then the gradients too (stage 2), then the parameters (stage 3) across data-parallel GPUs. At stage 3, memory per GPU falls roughly by the number of GPUs, at the cost of more communication.

Q: Ring all-reduce cost
A: Each GPU sends and receives about $2(n - 1)/n$ times the data size, almost independent of the number of GPUs $n$, so bandwidth per GPU stays flat as you scale.

Q: Pipeline bubble
A: With $p$ stages and $m$ micro-batches, roughly $(p - 1)/(m + p - 1)$ of the time is idle. More micro-batches shrink it.

Q: Gradient accumulation
A: Run several micro-batches, add up their gradients and take one optimiser step, imitating a larger batch on limited memory. Scale the loss so it matches a true large batch.

Q: Activation checkpointing
A: Keep only some activations during the forward pass and recompute the rest during backward. It costs about one extra forward pass and saves a lot of memory.

Q: Continuous batching
A: An LLM server adds new requests to the running batch as soon as others finish, instead of waiting for the whole batch to end. It keeps the GPU busy despite outputs of very different lengths.

Q: Paged KV cache
A: Store each sequence's KV cache in fixed-size blocks allocated on demand, like pages of virtual memory. Little memory is wasted, and requests with a shared prefix can share blocks.
