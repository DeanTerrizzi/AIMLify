---
id: compilers-fusion
title: ML Compilers and Kernel Fusion
summary: What happens between a captured graph and the GPU. Why chains of element-wise operations are limited by memory, operator fusion and what blocks it, the compiler stack from graph rewrites to loop schedules and generated kernels, tiling and autotuning, layouts and numerics, CUDA graphs, and how to tell whether compiling pays off.
minutes: 26
xp: 110
tags: compilers, fusion, xla, triton, torch-compile, performance
added: 0.5.0
---

The previous lesson captured a model as a graph. This one follows that graph down to the hardware: what an ML compiler does with it, why the biggest win usually comes from moving less data rather than doing less arithmetic, and how to tell whether compiling is paying off.

## Why compile

Recall the roofline model from The Forge. A GPU can do a few hundred floating-point operations in the time it takes to fetch one 2-byte value from its main memory, the high-bandwidth memory (HBM). A large matrix multiplication reuses each value it loads many times, so it can keep the arithmetic units busy. An element-wise operation, such as an addition, a GELU or a scaling, does about one operation per value loaded. It spends nearly all its time waiting for memory, which makes it **memory-bound**.

In eager mode, each operation is a separate kernel: it reads its inputs from HBM and writes its output back. Take a chain such as `y = gelu(x + b) * s`. Run eagerly, it launches three kernels, writes two intermediate tensors that are only read straight back, and moves the data about three times as often as it needs to. A transformer is full of such chains: residual additions, normalisations, activations, dropout, and the scaling and masking around attention. Together they can take a large share of a training step, even though they do a tiny share of its arithmetic.

There is also a fixed cost per kernel launch, a few microseconds each. That is negligible for a large matrix multiplication, but it dominates small ones, as when decoding one token at a time.

## Operator fusion

**Fusion** combines several operations into one kernel, which loads its inputs once, keeps the intermediate results in registers or on-chip memory, and writes only what is needed outside. Fusing the chain above leaves one kernel, which reads `x`, `b` and `s` and writes `y`. For a chain of memory-bound operations, the speed-up is roughly the ratio of bytes moved:

$$\text{speed-up} \approx \frac{\text{bytes moved unfused}}{\text{bytes moved fused}}$$

Fusion comes in several kinds:

- **Element-wise fusion** merges chains of operations applied element by element. It is almost always worth doing.
- **Reduction fusion** folds element-wise operations into a reduction that consumes them. For example, squaring and summing for a normalisation layer can be done in one pass over the data.
- **Epilogue fusion** applies element-wise operations to a matrix multiplication's output while each tile of it is still on chip: adding a bias, an activation, a residual connection, a scale, or a conversion to a lower precision. The intermediate result never reaches HBM.
- **Prologue fusion** works on the inputs instead. A matrix multiplication with int4 weights, for example, can unpack and dequantise them as it loads them.

## What blocks fusion

Three things get in the way:

- **A result needed in several places.** If an intermediate result feeds two later operations that can't share a kernel, the compiler must either write it to memory or compute it twice. For cheap element-wise work, computing it twice is often faster.
- **A dependency on the whole tensor.** Softmax needs the maximum and the sum of a row before it can normalise any element of that row. That fuses well when a whole row fits on chip, and needs a cleverer algorithm when it doesn't. FlashAttention, in the GPU module, is the famous example.
- **Different loop structures.** A matrix multiplication and a transpose iterate over their data in different orders and shapes, so they can't simply share a loop.

The same trade between storing and recomputing appears in training. PyTorch's compiler analyses the forward and backward graphs together. For cheap element-wise results, it often decides that recomputing them in the backward pass costs less than saving them, because saving them means one write and one read of HBM. That saves memory and time at once, a cousin of the activation checkpointing in the memory-planning lesson.

## The compiler stack

An ML compiler lowers the graph in stages:

1. **Graph level.** High-level operations are broken down into a small set of primitives. The graph is cleaned up with the standard passes from the previous lesson: dead code and duplicates are removed, and constants are folded. Then the compiler decides what to fuse.
2. **Loop level.** Each fused group becomes a nest of loops over its output. A **schedule** decides how those loops are split into tiles, ordered, vectorised and mapped onto the GPU's blocks and threads. Keeping *what* is computed separate from *how* the loops run is an idea from the Halide image-processing language, and it lets a compiler try many schedules for the same computation.
3. **Code generation.** The scheduled loops are turned into GPU code, often through Triton, a Python-based language for writing kernels in terms of blocks of data, or through LLVM. Matrix multiplications and convolutions often go to vendor libraries such as cuBLAS and cuDNN, or to templates such as CUTLASS, because hand-tuned kernels for them are hard to beat.

The main systems in use are:

- **XLA**, the compiler behind JAX and TensorFlow. Its input is HLO and, increasingly, StableHLO.
- **TorchInductor**, the default back end of `torch.compile`. It generates Triton kernels for GPUs and C++ for CPUs.
- **TVM**, an open compiler that searches for good schedules.
- **TensorRT**, NVIDIA's optimiser for inference, which fuses layers, lowers precision and tunes kernels for a specific GPU.
- **MLIR**, a framework for building compilers out of layers of IRs called dialects. Triton is built on it, and so are parts of XLA.

## Tiling and autotuning

The same fused kernel can run several times faster or slower depending on its tile sizes, how many threads work on each tile, and how many loads it keeps in flight. The best choice depends on the exact GPU and the exact shapes. Rather than predict it, compilers often measure: **autotuning** compiles a set of candidate configurations, times each on the real hardware, and keeps the fastest. Triton's autotuner and the `max-autotune` mode of `torch.compile` both do this. It makes compiling slower, so the results are cached. The GPU module builds a tiled matrix multiplication by hand, to show why tiles matter.

## Layouts and numerics

**Layout** is the order in which a tensor's elements sit in memory. Images can be stored channels-first (NCHW) or channels-last (NHWC), and tensor cores often prefer channels-last. Dimensions that are multiples of 8, 16 or 64 map onto the hardware cleanly, so compilers choose layouts, insert transposes where they're needed, and remove transposes that cancel out.

**Numerics** shift slightly. Fusing and reordering operations changes the order in which floating-point numbers are added, and floating-point addition isn't associative. A compiled model's outputs can therefore differ from eager mode's in the last few digits. That is normal, so tests should compare with a tolerance rather than expect exact equality.

## CUDA graphs

When a model is a long sequence of small kernels, the launches themselves become the bottleneck. A **CUDA graph** records a whole sequence of kernel launches once, then replays it with a single call. This needs fixed shapes, and tensors that stay at the same memory addresses between replays. The `reduce-overhead` mode of `torch.compile` uses CUDA graphs, and it helps most where kernels are small, as in decoding at small batch sizes.

## Is it paying off?

Measure before and after:

- Time a step only after the warm-up calls that trigger compilation.
- Note how long compilation takes, and check that it doesn't happen again on every new input shape.
- Count kernel launches and graph breaks.
- Look at a profile, to see which kernels take the time.

Gains vary a lot. Fusion often speeds up transformer training by a factor of 1.3 to 2, and cuts the overhead of small-batch inference sharply. A model dominated by a few large matrix multiplications gains little, because those already run at the speed of the vendor's libraries.

:::exercise
id: fusion-planner
title: Plan fusion and count the bytes
--- prompt
A graph is a list of ops in topological order. Each op is a dict with a `name`, a `kind` (`"pointwise"`, `"reduction"` or `"matmul"`), a list of `inputs` (graph inputs or earlier ops) and a `size`, the number of elements in its output. `input_sizes` gives the size of each graph input, and `outputs` lists the graph's outputs.

- `consumers(ops)`: return a dict from each op's name to the list of names of the ops that read it, in order. Ops that no op reads map to an empty list.
- `fuse(ops)`: greedily group the ops, in order. An op joins the current group if all of these hold: its kind is `"pointwise"` or `"reduction"`; its first input is the last op of the current group; that producer is not a reduction; and that producer has exactly one consumer. Otherwise it starts a new group. Return the groups as lists of names.
- `traffic(ops, groups, input_sizes, outputs, bytes_per=2)`: the bytes moved to and from memory if each group runs as one kernel. A group reads each tensor it uses that comes from outside the group once, and writes each tensor it produces that is used outside the group or is a graph output.
--- starter
def consumers(ops):
    return {op["name"]: [] for op in ops}


def fuse(ops):
    return [[op["name"]] for op in ops]


def traffic(ops, groups, input_sizes, outputs, bytes_per=2):
    return sum(op["size"] for op in ops) * bytes_per
--- solution
def consumers(ops):
    users = {op["name"]: [] for op in ops}
    for op in ops:
        for name in op["inputs"]:
            if name in users:
                users[name].append(op["name"])
    return users


def fuse(ops):
    users = consumers(ops)
    kind = {op["name"]: op["kind"] for op in ops}
    groups = []
    for op in ops:
        producer = op["inputs"][0] if op["inputs"] else None
        if (
            groups
            and op["kind"] in ("pointwise", "reduction")
            and producer == groups[-1][-1]
            and kind[producer] != "reduction"
            and len(users[producer]) == 1
        ):
            groups[-1].append(op["name"])
        else:
            groups.append([op["name"]])
    return groups


def traffic(ops, groups, input_sizes, outputs, bytes_per=2):
    users = consumers(ops)
    by_name = {op["name"]: op for op in ops}
    size = dict(input_sizes)
    size.update({op["name"]: op["size"] for op in ops})
    group_of = {name: i for i, group in enumerate(groups) for name in group}
    total = 0
    for i, group in enumerate(groups):
        reads = {name for member in group for name in by_name[member]["inputs"] if group_of.get(name) != i}
        writes = {name for name in group if name in outputs or any(group_of[u] != i for u in users[name])}
        total += sum(size[t] for t in reads | writes)
    return total * bytes_per
--- tests
N = 1_000_000
chain = [
    {"name": "t1", "kind": "pointwise", "inputs": ["x", "b"], "size": N},
    {"name": "t2", "kind": "pointwise", "inputs": ["t1"], "size": N},
    {"name": "t3", "kind": "pointwise", "inputs": ["t2", "s"], "size": N},
    {"name": "t4", "kind": "reduction", "inputs": ["t3"], "size": 1},
]
sizes = {"x": N, "b": N, "s": N}
assert consumers(chain) == {"t1": ["t2"], "t2": ["t3"], "t3": ["t4"], "t4": []}, f"Got {consumers(chain)}"
assert fuse(chain) == [["t1", "t2", "t3", "t4"]], f"A single chain ending in a reduction is one kernel. Got {fuse(chain)}"
unfused = traffic(chain, [[op["name"]] for op in chain], sizes, ["t4"])
fused = traffic(chain, fuse(chain), sizes, ["t4"])
assert unfused == (9 * N + 1) * 2, f"Unfused: t1 moves 3N, t2 2N, t3 3N and t4 N + 1 elements, at 2 bytes each. Expected {(9 * N + 1) * 2}, got {unfused}"
assert fused == (3 * N + 1) * 2, f"Fused: read x, b and s once and write one number. Expected {(3 * N + 1) * 2}, got {fused}"

M, D = 4096 * 512, 4096 * 128
mlp = [
    {"name": "h", "kind": "matmul", "inputs": ["x", "w1"], "size": M},
    {"name": "a", "kind": "pointwise", "inputs": ["h", "bias"], "size": M},
    {"name": "g", "kind": "pointwise", "inputs": ["a"], "size": M},
    {"name": "r", "kind": "pointwise", "inputs": ["g", "a"], "size": M},
    {"name": "o", "kind": "matmul", "inputs": ["r", "w2"], "size": D},
    {"name": "y", "kind": "pointwise", "inputs": ["o", "x"], "size": D},
]
assert fuse(mlp) == [["h", "a"], ["g", "r"], ["o", "y"]], f"a has two consumers, so g can't join its group; matmuls start new groups and take epilogues. Got {fuse(mlp)}"
io = {"x": D, "w1": 512 * 128, "bias": 512, "w2": 512 * 128}
groups = fuse(mlp)
expected = (D + 512 * 128 + 512 + M) + (M + M) + (M + 512 * 128 + D + D)
assert traffic(mlp, groups, io, ["y"]) == 2 * expected, f"Expected {2 * expected}, got {traffic(mlp, groups, io, ['y'])}"

after_reduce = [
    {"name": "m", "kind": "reduction", "inputs": ["x"], "size": 1},
    {"name": "z", "kind": "pointwise", "inputs": ["m"], "size": 1},
    {"name": "c", "kind": "pointwise", "inputs": ["x", "m"], "size": N},
]
assert fuse(after_reduce) == [["m"], ["z"], ["c"]], f"Nothing fuses after a reduction here. Got {fuse(after_reduce)}"
assert fuse([{"name": "ones", "kind": "pointwise", "inputs": [], "size": 4}, {"name": "u", "kind": "pointwise", "inputs": ["ones"], "size": 4}]) == [["ones", "u"]], "An op with no inputs, such as a constant, starts a new group"
shared = [
    {"name": "p", "kind": "pointwise", "inputs": ["x"], "size": 10},
    {"name": "q", "kind": "pointwise", "inputs": ["p"], "size": 10},
    {"name": "r", "kind": "pointwise", "inputs": ["p", "q"], "size": 10},
]
got = traffic(shared, [["p", "q"], ["r"]], {"x": 10}, ["r"], bytes_per=4)
assert got == 60 * 4, f"p is read inside its group and outside it, so it must be written as well: the first kernel reads x and writes p and q, the second reads p and q and writes r. Expected 240, got {got}"
--- hint
Build the consumer lists first, since `fuse` needs to know whether a producer has exactly one reader. In `traffic`, map every op to the index of its group; then a group reads the inputs of its members that live in another group or are graph inputs, and writes the members that some other group reads or that are graph outputs.
:::

:::quiz
Q: A chain of 4 element-wise operations each read one tensor of N elements and write one. Fused, the chain reads N elements and writes N. How many times more bytes does the unfused chain move?
= 4 ~ 0
E: Unfused: 4 × 2N = 8N. Fused: 2N. Memory-bound chains speed up by about the same factor.

Q: Why are element-wise operations memory-bound on a GPU?
+ They do about one operation per value loaded
- They need double precision, which takes twice the memory
- GPUs have no element-wise instructions, so each one is emulated
- They can't run in parallel
E: Their arithmetic intensity is tiny, so they run at the speed of memory, not of the arithmetic units.

Q: What is epilogue fusion?
+ Doing small follow-up steps while a tile is on chip
- Fusing the last layer of a model with the loss that follows it
- Running the backward pass straight after the forward pass
- Combining two matrix multiplications into a larger one
E: The steps are operations on a matrix multiplication's output, such as a bias, activation or scale. The intermediate result never makes a round trip through HBM.

Q: Why might a compiler recompute a cheap element-wise result in the backward pass rather than save it?
+ That can cost less than writing it out and reading it back
- Saved values lose precision, because they're rounded each time they move between memories
- The backward pass can't read saved values
- It makes the gradients more accurate
E: For memory-bound work, the bytes moved set the cost, and recomputation moves fewer. It saves memory as well.

Q: What does autotuning do?
+ It times several kernels on the hardware, and keeps the best
- It tunes the model's hyperparameters for speed, such as its batch size
- It picks the learning rate automatically
- It predicts each kernel's speed from its source code, without running it
E: The best tile sizes depend on both the GPU and the shapes, so measuring beats guessing. The results are cached.

Q: A compiled model's outputs differ from eager mode's in the fifth significant digit. What is the most likely reason?
+ Fusion changed the order of some additions
- The compiler has a bug that hasn't been reported
- The compiled model uses a different set of weights
- The GPU's memory is failing, and needs replacing
E: Floating-point addition isn't associative, so the order changes the last digits. Tiny differences are expected, so compare with a tolerance. Large ones deserve a closer look.

Q: When do CUDA graphs help most?
+ When a step launches many small kernels, as small batches do
- When one huge matrix multiplication dominates, because its launch can be split into parts
- When input shapes change on every call
- When training on CPUs
E: Recording the launches once and replaying them removes most of the per-launch cost.
:::
