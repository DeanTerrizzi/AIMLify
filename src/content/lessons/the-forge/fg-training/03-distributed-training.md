---
id: distributed-training
title: Distributed Training
summary: Data, tensor and pipeline parallelism, all-reduce and its cost, ZeRO and FSDP sharding, and how real runs combine them on thousands of GPUs.
minutes: 24
xp: 100
tags: distributed training, parallelism, zero, fsdp
---

Large models don't fit on one GPU, and even models that do would take months to train on one. Distributed training splits the work across many GPUs, and the three ways of splitting it are standard interview material for ML infrastructure roles.

## Data parallelism

Every GPU holds a full copy of the model and processes a different slice of the batch. After the backward pass, the GPUs **average their gradients** so every copy takes the same step and stays identical. The averaged gradient is exactly the gradient of the full batch, so the maths of training doesn't change.

The averaging is an **all-reduce**. The efficient **ring all-reduce** passes chunks around a ring of $n$ GPUs; each GPU sends and receives about

$$2\,\frac{n - 1}{n} \times \text{gradient size}$$

bytes per step, almost independent of $n$. For a 7B model in bf16 that's about 28 GB per GPU per step, which is why fast interconnects (NVLink within a node, InfiniBand between nodes) matter, and why frameworks overlap communication with the backward pass.

Data parallelism scales throughput but not memory: every GPU still holds the whole model and its optimiser states.

## Sharding: ZeRO and FSDP

Holding a full copy of the optimiser states on every GPU is wasteful. **ZeRO** (and PyTorch's **FSDP**) shard them across the data-parallel GPUs:

| Stage | Sharded across GPUs | Memory for model states, per GPU |
|---|---|---|
| ZeRO-1 | Optimiser states | Biggest single saving |
| ZeRO-2 | + gradients | Smaller still |
| ZeRO-3 / FSDP | + parameters (gathered just in time for each layer) | About 16P / n bytes |

ZeRO-3 trades extra communication (gathering each layer's weights when needed) for the ability to train models far larger than one GPU's memory.

## Tensor parallelism

Split individual weight matrices across GPUs: each GPU computes part of every matrix multiply, and partial results are combined with collective operations **inside every layer**. That needs very fast links, so tensor parallelism usually stays among GPUs joined by the fastest links: one node of 8, or a rack of 72 in some newer systems.

## Pipeline parallelism

Split the **layers** into stages on different GPUs: GPU 1 runs layers 1–10, GPU 2 runs layers 11–20, and so on. To keep every stage busy, the batch is cut into **micro-batches** that flow through the pipeline. Stages still sit idle while the pipeline fills and drains, a **bubble** costing about

$$\frac{p - 1}{m + p - 1}$$

of the time, for $p$ stages and $m$ micro-batches. More micro-batches shrink the bubble.

:::widget parallelism
:::

## Putting it together: 3-D parallelism

Frontier training runs combine all three: tensor parallelism within a node, pipeline parallelism across a few nodes, and data parallelism (with sharding) across everything else. Choosing the mix is an optimisation over memory, communication and bubbles. Beyond the maths, large runs must survive hardware failures: frequent **checkpointing**, automatic restarts and monitoring for slow or faulty GPUs are part of the job.

:::exercise
id: dist-allreduce
title: Data parallelism equals one big batch
--- prompt
Write `allreduce_mean(worker_grads)` that averages a list of gradient arrays (one per worker) element-wise, and `ring_allreduce_bytes(n_params, bytes_per, n_workers)` that returns the bytes each worker sends in a ring all-reduce, $2\frac{n-1}{n} \times \text{n\_params} \times \text{bytes\_per}$ (0 for a single worker). The tests check that averaging per-worker gradients of a mean-squared-error loss on equal-sized shards gives exactly the full-batch gradient.
--- starter
import numpy as np

def allreduce_mean(worker_grads):
    return worker_grads[0]

def ring_allreduce_bytes(n_params, bytes_per, n_workers):
    return n_params * bytes_per
--- solution
import numpy as np

def allreduce_mean(worker_grads):
    return np.mean(np.stack([np.asarray(g, dtype=float) for g in worker_grads]), axis=0)

def ring_allreduce_bytes(n_params, bytes_per, n_workers):
    if n_workers <= 1:
        return 0
    return 2 * (n_workers - 1) / n_workers * n_params * bytes_per
--- tests
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(64, 5))
y = rng.normal(size=64)
w = rng.normal(size=5)
grad = lambda Xs, ys: 2 / len(ys) * Xs.T @ (Xs @ w - ys)
full = grad(X, y)
shards = [grad(X[i::4], y[i::4]) for i in range(4)]
assert np.allclose(allreduce_mean(shards), full), "Averaging the shard gradients gives the full-batch gradient"
assert ring_allreduce_bytes(7e9, 2, 1) == 0, "One worker needs no communication"
assert abs(ring_allreduce_bytes(7e9, 2, 8) - 2 * 7 / 8 * 14e9) < 1, "8 workers: 2 × 7/8 × 14 GB = 24.5 GB each"
assert ring_allreduce_bytes(7e9, 2, 1024) < 2 * 14e9, "Per-worker traffic stays below 2× the gradient size, however many workers"
--- hint
Stack the arrays and take the mean over axis 0. For the ring, multiply the gradient size in bytes by 2(n − 1)/n.
:::

:::quiz
Q: In data-parallel training, why do the model copies stay identical?
+ Every GPU applies the same averaged gradient to identical weights
- The GPUs copy weights to each other every step
- Each GPU trains a different model and they're averaged at the end
E: The all-reduce makes every replica take exactly the same step.

Q: A 4-stage pipeline processes 12 micro-batches per step. What fraction of time is lost to the bubble? (fraction or decimal)
= 3/15
E: (p − 1)/(m + p − 1) = 3/15 = 0.2.

Q: Why is tensor parallelism usually kept within a single node?
+ It communicates inside every layer
- It doesn't work across nodes, as memory is separate
- It needs exactly 8 GPUs, which is one node
E: Frequent intra-layer collectives are too slow over slower inter-node links. Links inside a node, such as NVLink, are much faster.

Q: Which techniques let you train a model whose weights don't fit on any single GPU? (Select all that apply.)
+ ZeRO-3 / FSDP sharding of parameters
+ Pipeline parallelism
+ Tensor parallelism
- Plain data parallelism
E: Plain data parallelism keeps a full model copy on every GPU.
:::
