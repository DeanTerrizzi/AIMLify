---
id: sharded-training
title: Sharded Training in Depth
summary: Exactly what each GPU stores and sends when a model is split across thousands of them. The memory for model states and activations, and what recomputation saves; FSDP step by step; tensor and sequence parallelism derived; context parallelism for long sequences; pipeline schedules; expert parallelism; and how to choose a layout.
minutes: 30
xp: 130
tags: fsdp, zero, tensor parallelism, pipeline parallelism, context parallelism, distributed training
added: 0.5.0
---

The distributed training lesson in The Forge introduced data, tensor and pipeline parallelism and the ZeRO stages. This lesson opens each of them up: what every GPU holds, what it sends and when, and what that costs. With that, you can plan a layout for a model and a cluster, and predict whether it will fit and how fast it will run.

## Where the memory goes

**Model states.** Training with mixed precision and Adam keeps, for each of the $\Psi$ parameters, bf16 weights and gradients (2 bytes each), plus an fp32 master copy of the weights and Adam's two moment estimates (4 bytes each):

$$M_{\text{states}} = 2\Psi + 2\Psi + 12\Psi = 16\Psi$$

A 7-billion-parameter model needs 112 GB before it computes anything. The ZeRO stages shard these across the $d$ data-parallel GPUs: stage 1 shards the 12 bytes of optimiser state, stage 2 the gradients too, and stage 3 everything, leaving $16\Psi/d$ per GPU.

**Activations.** The backward pass needs values saved during the forward pass. For a standard transformer layer with sequence length $s$, micro-batch size $b$, hidden size $h$ and $a$ attention heads, 16-bit activations take about this many bytes per layer (Korthikanti and colleagues, 2022):

$$M_{\text{act}} \approx s\,b\,h\left(34 + \frac{5\,a\,s}{h}\right)$$

The second term is the attention matrices, and it grows with the square of the sequence length. Take a 70-billion-parameter model ($h = 8192$, $a = 64$, 80 layers) at 4,096 tokens per micro-batch:
- **Everything stored:** about 521 GB of activations.
- **Without the attention matrices:** about 91 GB. FlashAttention never stores those matrices, and *selective recomputation* recomputes them in the backward pass instead, both removing the second term.
- **Full recomputation:** about 5.4 GB. This keeps only each layer's input, $2sbh$ bytes per layer, and reruns the whole layer during the backward pass, at the cost of about a third more compute.
- **With tensor and sequence parallelism over $t$ GPUs** (below), each GPU holds $1/t$ of whichever of these applies.

On top of these come temporary buffers, communication buffers and memory fragmentation, typically several gigabytes. Plan to fill no more than about 90% of the GPU.

## FSDP step by step

Fully sharded data parallelism (FSDP, and ZeRO stage 3) splits the model into **units**, typically one transformer block each. Each GPU permanently stores only its $1/d$ shard of every unit's parameters, gradients and optimiser state. One training step goes like this:
1. **Forward.** Before a unit runs, all-gather its parameters so that every GPU has the full unit; run it; then free the gathered copy.
2. **Backward.** All-gather the unit's parameters again, compute the gradients, then **reduce-scatter** them, so that each GPU keeps the summed gradient for just its own shard. Free the rest.
3. **Optimiser.** Each GPU updates only its own shard. No communication is needed.

At any moment a GPU holds its shards, the full parameters of one or two units, and the activations. Per step, each GPU sends two all-gathers and one reduce-scatter of the parameters, so the traffic is $3(d-1)/d$ times the parameter bytes. Ordinary data parallelism sends one all-reduce, $2(d-1)/d$ times. FSDP costs **1.5×** the communication of data parallelism and saves almost all the memory. Prefetching hides most of it: the next unit's all-gather runs while the current unit computes.

Two variants trade memory for communication:
- **Keep the parameters between passes.** Don't free each unit's gathered parameters after the forward pass, so the backward pass needs no second all-gather. That costs more memory but less traffic, and is close to ZeRO stage 2.
- **Hybrid sharding (HSDP).** Shard within a group of GPUs, usually a node, and keep a full copy in every group. The all-gathers then stay on the fast links inside the node, and only one gradient all-reduce per step crosses between groups.

## Tensor parallelism, derived

FSDP still runs each layer on one GPU with the full weights, which fails when one layer's activations are too large, or when per-GPU batches get too small to be efficient. **Tensor parallelism** splits each layer's matrices instead. Take a transformer MLP, $Y = \sigma(XA)\,B$, with an elementwise activation $\sigma$, split over $t$ GPUs.

Split $A$ by **columns** into $A_1, \dots, A_t$. Then $XA = [XA_1, \dots, XA_t]$, and because $\sigma$ acts on each element separately, every GPU can compute its own $\sigma(XA_i)$ with no communication. Now split $B$ by **rows** into matching blocks $B_i$. A block matrix product gives:

$$Y = \sigma(XA)\,B = \sum_{i=1}^{t} \sigma(XA_i)\,B_i$$

Each GPU computes one term, and a single all-reduce adds them. Splitting $A$ by rows instead would need communication *before* the activation, because $\sigma$ of a partial sum isn't the partial sum of $\sigma$s. Attention is split the same way, by heads. The query, key and value projections are split by columns, so each GPU runs its own heads, and the output projection by rows, so one all-reduce finishes the block. In all, each transformer layer needs two all-reduces in the forward pass and two in the backward pass, each of $b \times s \times h$ activations. They sit on the critical path, which is why tensor parallelism stays inside a node.

**Sequence parallelism** fixes a waste. Between the parallel blocks, layer norm, dropout and the residual additions run on the full activations, duplicated on every GPU. Split those regions along the *sequence* instead. The all-reduce becomes a reduce-scatter into the sequence-split region and an all-gather out of it: the same bytes, but now every activation is divided by $t$.

Tensor parallelism has limits beyond bandwidth. Each GPU's matrices become $t$ times narrower, and narrow matrix multiplies run less efficiently. In practice, $t$ is the size of the NVLink domain or less.

## Long sequences: context parallelism

With sequences of hundreds of thousands of tokens, even one sequence's activations overwhelm a GPU. **Context parallelism** splits the sequence across GPUs. Most layers act on each token separately, so they split trivially. Attention doesn't, because every query must see every earlier key.

**Ring attention** arranges the GPUs in a ring. Each GPU keeps its block of queries and passes blocks of keys and values around the ring. At each step it computes attention between its queries and the block it currently holds, and merges the result into a running total with the online softmax from FlashAttention. If the blocks are large enough, sending the next block takes less time than computing with the current one, so the communication is hidden. With a causal mask, the GPUs holding later tokens have more work. Giving each GPU one chunk from the start of the sequence and a matching one from the end balances it.

## Pipeline schedules

A pipeline with $p$ stages and $m$ micro-batches leaves GPUs idle while it fills and drains, which is the **bubble**. The schedule decides how big the bubble is and how much memory the activations need:
- **GPipe** runs all the forward passes, then all the backward passes. Every micro-batch's activations are held at once.
- **1F1B** starts backward passes as soon as possible and then alternates one forward with one backward. The bubble is the same, but at most $p$ micro-batches are in flight, so the memory is bounded.
- **Interleaved 1F1B** gives each GPU $v$ separate chunks of layers, called virtual stages. Each pipeline step is then $v$ times shorter, and so is the bubble, at the cost of $v$ times as many messages:

$$\text{bubble share} = \frac{p - 1}{v\,m + p - 1}$$

- **Zero-bubble schedules** split each backward pass into the gradient for the layer's *input*, which the previous stage is waiting for, and the gradient for its *weights*, which can wait. The weight gradients then fill the gaps. DeepSeek's DualPipe also overlaps the communication of one micro-batch with the computation of another.

The bubble shrinks only as micro-batches are added. Even with four micro-batches per stage, an un-interleaved bubble is close to a fifth of the time, and every extra micro-batch adds to the global batch size. Uneven stages hurt as well: the embedding and output layers are often much heavier than a transformer block, and the slowest stage sets the pace.

## Expert parallelism

A mixture-of-experts layer can hold far more parameters than any GPU. **Expert parallelism** places different experts on different GPUs and routes each token to its experts with an all-to-all, then back with another. That's two in the forward pass and two in the backward pass, for every MoE layer. The other layers stay data parallel. The risks are load imbalance, where one popular expert keeps its GPU busy while others wait, and all-to-all traffic crossing slow links. Practical systems cap how many tokens each expert accepts, add a balancing loss or bias, and keep the expert group within the NVLink domain or limit how many nodes each token may visit.

## Choosing a layout

The degrees multiply to the number of GPUs: tensor $t$, context $c$, pipeline $p$ and data $d$:

$$N = t \times c \times p \times d$$

with expert parallelism usually carved out of the data-parallel dimension. A common recipe:
1. **Fit one layer's work.** Use tensor parallelism with sequence parallelism up to the NVLink domain (often 8), and context parallelism if sequences are very long.
2. **Fit the model.** If the model states still don't fit even with FSDP, or FSDP's traffic across the network is too slow, add pipeline stages across nodes.
3. **Scale out.** Use data parallelism, with FSDP or ZeRO sharding, for everything else.
4. **Check the batch.** The global batch is $d$ times the micro-batch size times the number of micro-batches. If it exceeds what the optimisation tolerates, the critical batch size, adding GPUs stops helping.

For example, Llama 3 405B was pre-trained on up to 16,384 H100 GPUs with tensor parallelism 8, pipeline parallelism 16 and data parallelism 128, switching to context parallelism 16 (and data parallelism 8) for its long-context stage. It used 38–43% of the GPUs' peak arithmetic. Automatic planners exist, but most teams start from known-good layouts and measure.

:::exercise
id: sharding-plan
title: Plan a sharded training run
--- prompt
Implement these in Python with NumPy.

- `model_state_bytes(params, zero_stage, dp)`: bytes per GPU of weights, gradients and Adam state in mixed precision (2 + 2 + 12 bytes per parameter), with ZeRO stage 0, 1, 2 or 3 sharding across `dp` GPUs.
- `activation_bytes(seq, micro_batch, hidden, heads, layers, tp, recompute)`: activation bytes per GPU, using the per-layer formula from the lesson when `recompute` is `"none"`, keeping only the 34 term for `"selective"`, and `2 × seq × micro_batch × hidden` per layer for `"full"`. Tensor parallelism with sequence parallelism divides the total by `tp`.
- `megatron_mlp(X, A, B, t)`: compute `relu(X @ A) @ B` the tensor-parallel way. Split `A` by columns and `B` by rows into `t` parts with `np.array_split`, compute one partial output per part, and add them (the all-reduce). Return `(Y, partials)`.
- `bubble_share(p, m, v)`: the share of a pipeline's time lost to the bubble, with `v` virtual stages per GPU.
- `step_traffic(param_bytes, n)`: return `(ddp, fsdp)`, the bytes each GPU sends per step for data parallelism and for fully sharded data parallelism over `n` GPUs.
--- starter
import numpy as np


def model_state_bytes(params, zero_stage, dp):
    return 16 * params / dp


def activation_bytes(seq, micro_batch, hidden, heads, layers, tp=1, recompute="none"):
    return layers * seq * micro_batch * hidden * 34


def megatron_mlp(X, A, B, t):
    # Splitting A by rows needs communication before the activation, so this is wrong.
    A_parts = np.array_split(A, t, axis=0)
    X_parts = np.array_split(X, t, axis=1)
    partials = [np.maximum(Xi @ Ai, 0) @ B for Xi, Ai in zip(X_parts, A_parts)]
    return sum(partials), partials


def bubble_share(p, m, v=1):
    return (p - 1) / m


def step_traffic(param_bytes, n):
    return param_bytes, param_bytes
--- solution
import numpy as np


def model_state_bytes(params, zero_stage, dp):
    weights, grads, optimizer = 2 * params, 2 * params, 12 * params
    if zero_stage >= 1:
        optimizer /= dp
    if zero_stage >= 2:
        grads /= dp
    if zero_stage >= 3:
        weights /= dp
    return weights + grads + optimizer


def activation_bytes(seq, micro_batch, hidden, heads, layers, tp=1, recompute="none"):
    sbh = seq * micro_batch * hidden
    if recompute == "full":
        per_layer = 2 * sbh
    elif recompute == "selective":
        per_layer = 34 * sbh
    else:
        per_layer = sbh * (34 + 5 * heads * seq / hidden)
    return layers * per_layer / tp


def megatron_mlp(X, A, B, t):
    A_parts = np.array_split(A, t, axis=1)
    B_parts = np.array_split(B, t, axis=0)
    partials = [np.maximum(X @ Ai, 0) @ Bi for Ai, Bi in zip(A_parts, B_parts)]
    return sum(partials), partials


def bubble_share(p, m, v=1):
    return (p - 1) / (v * m + p - 1)


def step_traffic(param_bytes, n):
    share = (n - 1) / n
    return 2 * share * param_bytes, 3 * share * param_bytes
--- tests
import numpy as np

P = 7e9
assert model_state_bytes(P, 0, 8) == 112e9, "No sharding: 16 bytes per parameter"
assert abs(model_state_bytes(P, 1, 8) - 38.5e9) < 1, f"Stage 1 shards only the 12 bytes of optimiser state. Got {model_state_bytes(P, 1, 8):.3e}"
assert abs(model_state_bytes(P, 2, 8) - 26.25e9) < 1, f"Stage 2 shards the gradients too. Got {model_state_bytes(P, 2, 8):.3e}"
assert abs(model_state_bytes(P, 3, 8) - 14e9) < 1

args = dict(seq=4096, micro_batch=1, hidden=8192, heads=64, layers=80)
none = activation_bytes(**args, tp=1, recompute="none")
assert abs(none - 520.76e9) < 0.1e9, f"About 521 GB with everything stored. Got {none / 1e9:.1f} GB"
assert abs(activation_bytes(**args, tp=1, recompute="selective") - 91.27e9) < 0.1e9
assert abs(activation_bytes(**args, tp=1, recompute="full") - 5.37e9) < 0.01e9
assert abs(activation_bytes(**args, tp=8, recompute="none") - none / 8) < 1, "Sequence parallelism divides every activation by tp"

rng = np.random.default_rng(0)
X = rng.normal(size=(6, 8))
A = rng.normal(size=(8, 32))
B = rng.normal(size=(32, 8))
Y, partials = megatron_mlp(X, A, B, 4)
assert np.allclose(Y, np.maximum(X @ A, 0) @ B), "The sum of the partial outputs must equal the full MLP"
assert len(partials) == 4 and all(p.shape == (6, 8) for p in partials), "Each GPU produces a full-size partial output"
assert not np.allclose(partials[0], Y), "One GPU's partial output is not the answer on its own"
Y3, _ = megatron_mlp(X, A, B, 3)
assert np.allclose(Y3, Y), "Uneven splits must work too"

assert abs(bubble_share(8, 32) - 7 / 39) < 1e-12, f"Got {bubble_share(8, 32)}"
assert abs(bubble_share(8, 32, 4) - 7 / 135) < 1e-12, "Virtual stages shrink the bubble"
assert bubble_share(1, 10) == 0

ddp, fsdp = step_traffic(14e9, 64)
assert abs(ddp - 2 * 63 / 64 * 14e9) < 1 and abs(fsdp / ddp - 1.5) < 1e-12, "FSDP sends 1.5 times as much"
assert abs(activation_bytes(**{**args, "micro_batch": 2}, tp=1, recompute="none") - 2 * none) < 1, "Twice the micro-batch stores twice the activations"
--- hint
Apply the ZeRO stages cumulatively: stage 1 divides the optimiser state by `dp`, stage 2 also the gradients, stage 3 also the weights. For the MLP, `np.array_split(A, t, axis=1)` splits columns and `np.array_split(B, t, axis=0)` splits rows; partial `i` is `relu(X @ A_i) @ B_i`. Data parallelism sends one all-reduce of the parameters per step; FSDP sends two all-gathers and one reduce-scatter, each `(n − 1)/n` of the bytes.
:::

:::quiz
Q: With ZeRO stage 3 across 8 GPUs, how many gigabytes of model states does each GPU hold for a 7-billion-parameter model?
= 14 ~ 0.1
E: 16 bytes × 7 × 10⁹ / 8 = 14 GB.

Q: Per training step, how many times the communication of ordinary data parallelism does FSDP send?
= 1.5 ~ 0
E: Two all-gathers and one reduce-scatter (3 × (n − 1)/n of the parameter bytes) against one all-reduce (2 × (n − 1)/n).

Q: In a tensor-parallel MLP, why is the first matrix split by columns and the second by rows?
+ Each GPU can then apply the activation by itself
- Columns are always faster to multiply than rows are on a GPU
- It halves the number of parameters that each layer needs
- It avoids the need for any communication at all in the MLP
E: The activation acts elementwise, so a column split keeps it local. Splitting the first matrix by rows would leave partial sums that must be combined before the activation. With the column split first, one all-reduce at the end sums the partial outputs.

Q: A pipeline has 8 stages and 32 micro-batches, with no interleaving. What percentage of the time is the bubble?
= 17.9 ~ 0.2
E: (p − 1)/(m + p − 1) = 7/39 ≈ 17.9%.

Q: Which part of a transformer's activation memory does FlashAttention remove?
+ The attention matrices
- The weights of the MLP, which it reads again in the backward pass
- The layer inputs
- The optimiser state
E: These grow with the square of the sequence length. FlashAttention recomputes attention scores in the backward pass instead of storing them, which removes the 5as/h term.

Q: In ring attention, what is passed from GPU to GPU around the ring?
+ Blocks of keys and values
- Blocks of queries
- The attention outputs
- The gradients of the weights
E: Each GPU keeps its own queries and sees every block of keys and values in turn, merging partial results with an online softmax.

Q: A run uses tensor parallelism 8, context parallelism 1, pipeline parallelism 16 and data parallelism 128. How many GPUs is that?
= 16384 ~ 0
E: 8 × 1 × 16 × 128 = 16,384, the layout used to pre-train Llama 3 405B.
:::
