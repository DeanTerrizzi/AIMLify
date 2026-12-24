---
id: memory-planning
title: "Memory Planning: Lifetimes, Allocators and Checkpointing"
summary: How systems keep a training step's peak memory down. Tensor lifetimes and liveness, the peak as the most memory alive at once, packing tensors into one block of memory, in-place operations and views, PyTorch's caching allocator and fragmentation, activation checkpointing and the square-root rule, selective recomputation, offloading, and the order of operations.
minutes: 27
xp: 110
tags: memory, checkpointing, allocator, training, performance
added: 0.5.0
---

"CUDA out of memory" is probably the error ML engineers see most. The Forge added up where training memory goes: weights, gradients, optimiser states and activations. This lesson is about *when* it goes. Memory use rises and falls during a training step, and what matters is the **peak**, the most memory in use at any one moment. Frameworks and compilers work hard to lower the peak, and knowing how they do it tells you which fixes to try when a model doesn't fit.

## Memory over a training step

Some memory stays put for the whole run: the weights, the gradients and the optimiser's state. The rest comes and goes within each step:

- **Activations** saved during the forward pass, for the backward pass to use.
- **Temporaries** that exist only for one operation or two.
- **Workspace**, scratch memory that libraries such as cuBLAS use internally.

Activations usually dominate, and they grow with the batch size, the sequence length and the depth. A transformer layer saves about 17 values per token per hidden unit, or 34 bytes in 16-bit precision. Attention adds scores that grow with the square of the sequence length, unless a fused kernel such as FlashAttention avoids storing them.

## Lifetimes and liveness

Every tensor is **live** from the operation that creates it until the last operation that reads it. Once a model has been captured as a graph with a fixed order of operations, every lifetime is known before the step runs. Working them out is called **liveness analysis**.

The memory in use at any moment is the total size of the tensors live at that moment, so no plan can do better than the busiest moment:

$$\text{peak} \geq \max_t \sum_{\text{live at } t} \text{size}$$

A **memory planner** assigns each tensor an offset in one large block of memory, an *arena*, such that tensors whose lifetimes overlap never overlap in memory. Picture each tensor as a rectangle, its lifetime along one axis and its addresses along the other: planning means packing the rectangles without overlaps into the smallest possible height. Finding the best packing is NP-hard, but simple greedy rules come close. One places the largest tensors first, each at the lowest offset that doesn't clash with any tensor already placed whose lifetime overlaps its own. Inference runtimes on phones plan this way, because a single arena that is allocated once beats thousands of separate allocations.

The order of operations matters too. When a graph has independent branches, running one branch to completion before starting the next can free its tensors sooner than interleaving them would. So some compilers reorder operations to lower the peak.

## In-place operations and views

An **in-place** operation, such as `x.relu_()` or `x.add_(y)` in PyTorch, writes its result over its input and allocates nothing. The risk is that autograd may need the old value for the backward pass. PyTorch keeps a version counter on every tensor, and raises an error if a value saved for the backward pass has been modified in place since it was saved.

A **view**, such as a slice, a transpose, or most reshapes, shares its storage with the original tensor and copies nothing. But a view keeps the *whole* original storage alive: a tiny slice of a huge tensor holds on to all of it.

Two common memory leaks follow from this:

- Evaluating without `torch.no_grad()` or `torch.inference_mode()` saves activations for a backward pass that never comes. They are freed only when nothing refers to that batch's output or loss any more.
- Storing `loss` rather than `loss.item()` keeps its whole graph alive. For a training loss, `backward()` has already freed the saved activations, so the leak is slow. For a validation loss, it holds on to every activation of every batch. Store Python numbers, or detached tensors.

## The caching allocator

Asking the GPU driver for memory, and giving it back, is slow, and can force the GPU to wait. So PyTorch's **caching allocator** keeps freed blocks and reuses them for later requests of a similar size, instead of returning them to the driver. As a result:

- Tools such as `nvidia-smi` show the memory the allocator has *reserved*, which is more than the memory tensors are *using*. Compare `torch.cuda.memory_allocated()` with `torch.cuda.memory_reserved()`.
- **Fragmentation** can cause an out-of-memory error even when the total free memory is enough: it is split into pieces, and none is big enough for the request. Shapes that change from step to step make this worse. Padding them to a few fixed sizes helps, and so does the allocator's `expandable_segments` option, which lets one block grow rather than allocating new ones.
- A **memory snapshot** records every allocation and free with its call stack, and shows a timeline of what was alive at the peak. It is the best tool for finding out what is using the memory.

JAX takes the opposite approach. By default it reserves most of the GPU's memory at start-up, and XLA plans buffers in advance for each compiled program.

## Activation checkpointing

Reverse mode needs the forward pass's activations in reverse order, so by default it keeps all of them, and memory grows with depth. **Activation checkpointing**, also called rematerialisation, keeps only some of them, called checkpoints. When the backward pass reaches a part of the network whose activations were thrown away, it reruns the forward pass for that part, starting from the nearest checkpoint.

Split $n$ layers into segments of $k$ layers each and keep each segment's input. At any time, memory then holds about $n/k$ checkpoints plus the $k$ activations of the segment being recomputed:

$$\text{memory} \approx \frac{n}{k} + k$$

This is smallest when $k \approx \sqrt{n}$, which gives memory that grows with $\sqrt{n}$ instead of $n$. The cost is at most one extra forward pass. A backward pass costs about twice a forward pass, so the step does about a third more arithmetic. Applying the idea recursively, with checkpoints inside segments, brings memory down to about $\log n$, for about $\log n$ times the compute.

:::widget checkpointing
:::

In practice:

- **Per-block checkpointing** keeps only each transformer block's input, and recomputes the rest of the block during the backward pass. It is a one-line option in most training libraries.
- **Selective recomputation** is subtler. A few operations, such as element-wise activations, attention's softmax and dropout masks, are cheap to compute but produce large outputs. Recomputing only those, while keeping the outputs of the expensive matrix multiplications, saves much of the memory for a few per cent more compute.
- **Compilers do it automatically.** As the previous lesson described, `torch.compile` analyses the forward and backward graphs together, and recomputes cheap element-wise results instead of saving them.

## Other ways to fit

- **Gradient accumulation** runs several small micro-batches and adds up their gradients before each update. Only one micro-batch's activations exist at a time, and the effective batch size stays the same.
- **Lower precision** halves the size of activations stored in bf16 rather than fp32.
- **Offloading** moves activations or optimiser states to the CPU's memory while they aren't needed, and copies them back in time, overlapping the copies with computation. It is limited by the link between CPU and GPU, which is perhaps 50 times slower than the GPU's own memory.
- **Sharding** spreads the weights, gradients and optimiser state across GPUs, as ZeRO and FSDP do. Sequence and context parallelism split the activations too. Later in this track, the distributed-training module covers these.

When a run doesn't fit, a good order to try is:

1. Make sure nothing is leaking.
2. Use mixed precision.
3. Use a smaller micro-batch with gradient accumulation.
4. Turn on activation checkpointing.
5. Shard the model across GPUs.
6. Offload to the CPU.

Each step costs more speed or complexity than the one before.

:::exercise
id: memory-plan
title: Liveness and a greedy memory plan
--- prompt
A schedule is a list of steps run at times 0, 1, 2, …. Each step is `(name, size, inputs)`: it creates the tensor `name` of `size` bytes, reading the tensors in `inputs`.

- `lifetimes(schedule, outputs)`: return a dict from each tensor's name to `(start, end, size)`. A tensor starts at the step that creates it and ends at the last step that reads it. Tensors listed in `outputs` stay live until the last step. A tensor that nothing reads ends where it starts.
- `peak_memory(lives)`: the largest total size of the tensors live at any one time. A tensor is live at every time from `start` to `end`, inclusive.
- `plan_offsets(lives)`: assign each tensor an offset in one arena. Place the tensors in order of size, largest first, breaking ties by name. Put each one at the lowest offset where its bytes `[offset, offset + size)` don't overlap those of any tensor already placed whose lifetime overlaps its own. Return a dict from name to offset.
--- starter
def lifetimes(schedule, outputs):
    return {name: (t, t, size) for t, (name, size, inputs) in enumerate(schedule)}


def peak_memory(lives):
    return sum(size for start, end, size in lives.values())


def plan_offsets(lives):
    offsets, top = {}, 0
    for name, (start, end, size) in lives.items():
        offsets[name] = top
        top += size
    return offsets
--- solution
def lifetimes(schedule, outputs):
    last = len(schedule) - 1
    lives = {}
    for t, (name, size, inputs) in enumerate(schedule):
        lives[name] = [t, t, size]
        for i in inputs:
            lives[i][1] = t
    for name in outputs:
        lives[name][1] = last
    return {name: tuple(v) for name, v in lives.items()}


def peak_memory(lives):
    if not lives:
        return 0
    horizon = max(end for start, end, size in lives.values())
    return max(sum(size for start, end, size in lives.values() if start <= t <= end) for t in range(horizon + 1))


def plan_offsets(lives):
    order = sorted(lives, key=lambda n: (-lives[n][2], n))
    offsets = {}
    for name in order:
        start, end, size = lives[name]
        clashes = [(offsets[o], offsets[o] + lives[o][2]) for o in offsets if lives[o][0] <= end and start <= lives[o][1]]
        for candidate in sorted({0} | {hi for lo, hi in clashes}):
            if all(candidate + size <= lo or candidate >= hi for lo, hi in clashes):
                offsets[name] = candidate
                break
    return offsets
--- tests
import random

chain = [("a", 4, []), ("b", 4, ["a"]), ("c", 4, ["b"]), ("d", 4, ["c"])]
lives = lifetimes(chain, ["d"])
assert lives == {"a": (0, 1, 4), "b": (1, 2, 4), "c": (2, 3, 4), "d": (3, 3, 4)}, f"Got {lives}"
assert peak_memory(lives) == 8, f"At most two tensors of a chain are live at once. Got {peak_memory(lives)}"
plan = plan_offsets(lives)
assert plan == {"a": 0, "b": 4, "c": 0, "d": 4}, f"A chain can ping-pong between two buffers. Got {plan}"

step = [
    ("x", 8, []), ("h1", 8, ["x"]), ("h2", 8, ["h1"]), ("loss", 1, ["h2"]),
    ("g2", 8, ["loss", "h2"]), ("g1", 8, ["g2", "h1"]), ("gx", 8, ["g1", "x"]), ("tmp", 5, ["x"]),
]
lives = lifetimes(step, ["gx"])
assert lives["x"] == (0, 7, 8) and lives["h1"] == (1, 5, 8) and lives["h2"] == (2, 4, 8), f"Saved activations live until the backward step that reads them. Got {lives}"
assert lives["gx"] == (6, 7, 8), "Outputs stay live until the last step"
assert lives["tmp"] == (7, 7, 5), "A tensor nothing reads ends where it starts"
assert peak_memory(lives) == 33, f"The busiest moment is step 4: x, h1, h2, loss and g2. Got {peak_memory(lives)}"


def check(lives, plan):
    assert set(plan) == set(lives), "Every tensor needs an offset"
    names = list(lives)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa, ea, za = lives[a]
            sb, eb, zb = lives[b]
            if sa <= eb and sb <= ea:
                assert plan[a] + za <= plan[b] or plan[b] + zb <= plan[a], f"{a} and {b} are live together but overlap in memory"
    return max(plan[n] + lives[n][2] for n in lives)


arena = check(lives, plan_offsets(lives))
assert arena == 33, f"Greedy placement reaches the lower bound here. Arena {arena}"

rng = random.Random(5)
for trial in range(30):
    sched = []
    for t in range(25):
        inputs = rng.sample([s[0] for s in sched], min(len(sched), rng.randint(0, 2)))
        sched.append((f"t{t}", rng.choice([1, 2, 4, 8, 16]), inputs))
    lv = lifetimes(sched, [sched[-1][0]])
    arena = check(lv, plan_offsets(lv))
    assert peak_memory(lv) <= arena <= sum(s for _, _, s in lv.values()), "The arena can't beat the peak, and should never need more than everything at once"
assert peak_memory({"a": (0, 1, 1), "b": (1, 3, 2), "c": (3, 3, 5)}) == 7, "The peak can come at the very last step, where b and c are both live"
assert peak_memory({}) == 0, "With no tensors, the peak is 0"


def lowest_offsets(lives):
    # The same rule by trial and error: try 0, 1, 2, … until nothing overlaps.
    placed = {}
    for name in sorted(lives, key=lambda n: (-lives[n][2], n)):
        start, end, size = lives[name]
        offset = 0
        while any(lives[o][0] <= end and start <= lives[o][1] and offset < placed[o] + lives[o][2] and placed[o] < offset + size for o in placed):
            offset += 1
        placed[name] = offset
    return placed


for trial in range(30):
    lv = {f"t{i}": (s := rng.randint(0, 9), s + rng.randint(0, 5), rng.randint(1, 40)) for i in range(14)}
    assert plan_offsets(lv) == lowest_offsets(lv), "Place the largest tensors first, breaking ties by name, each at the lowest offset that is free"
--- hint
For lifetimes, walk the schedule once: each step sets its own start and end, and pushes the end of each input out to the current time. In the planner, collect the byte ranges of already-placed tensors whose lifetimes overlap, then try 0 and the end of each of those ranges, lowest first, until one fits.
:::

:::quiz
Q: Tensor A (4 MB) is live at steps 0–2, B (6 MB) at steps 1–3, and C (5 MB) at steps 3–4. What is the lowest possible peak, in MB?
= 11 ~ 0
E: Step 3 has B and C live together: 6 + 5 = 11. Steps 1 and 2 have A and B: 10.

Q: `nvidia-smi` shows far more GPU memory in use than your tensors add up to. What is the usual reason?
+ PyTorch keeps freed blocks for reuse
- The GPU duplicates every tensor in case of errors
- Gradients are always stored twice
- The driver leaks a little memory on every step
E: Its caching allocator holds on to them. Compare `memory_allocated()`, which counts tensors, with `memory_reserved()`, which counts the cache too.

Q: A validation loop, run without `torch.no_grad()`, appends `loss` (not `loss.item()`) to a list for every batch, and memory grows until it crashes. Why?
+ Each loss tensor keeps its graph alive
- Python lists can't hold tensors without copying them
- The optimiser stores every loss that it has seen
- Appending to a list allocates memory on the GPU
E: The graph holds that batch's saved activations. Nothing calls `backward()` here, so nothing frees the saved activations while the loss is still in the list. Turn gradients off for evaluation, and store Python numbers.

Q: With 64 layers, which checkpoint interval does the square-root rule suggest?
= 8 ~ 0
E: √64 = 8: 8 checkpoints, and at most about 8 recomputed activations at a time, instead of 64 saved activations.

Q: What does selective recomputation recompute?
+ Cheap operations with large outputs, such as activations
- Every layer, starting from the input, so that nothing at all has to be stored on the way
- Only the matrix multiplications
- The optimiser step
E: Attention's softmax is another example, while the outputs of matrix multiplications are kept. It saves much of the memory of full checkpointing for a small fraction of the extra compute.

Q: A request for 2 GB fails with out-of-memory, although 3 GB is free in total. What is the likely cause?
+ No single free piece is as large as 2 GB
- The GPU reserves 1 GB of its memory for itself
- Memory can't be reused within a step
- The request was rounded up to 4 GB by the allocator
E: This is called fragmentation. Fixed shapes and the allocator's expandable segments reduce fragmentation.
:::
