---
id: collectives
title: Collective Communication
summary: The handful of operations every distributed training job is built from. Broadcast, reduce, all-reduce, reduce-scatter, all-gather and all-to-all; the lower bounds on their cost; ring, tree, recursive doubling and hierarchical algorithms; NCCL in practice; hiding communication behind computation; and sending less in the first place.
minutes: 28
xp: 120
tags: collectives, all-reduce, nccl, communication, distributed training
added: 0.5.0
---

When every GPU in a group takes part in one communication, it's called a **collective** operation. There are only a handful of them, and every strategy for distributed training is a particular combination. Knowing what each one does, what it must cost, and how libraries implement it lets you predict how a training job will scale before you run it.

## The operations

Think of $n$ ranks (GPUs), each holding a buffer of $S$ bytes.

| Operation | What happens | Used for |
|---|---|---|
| Broadcast | one rank's buffer is copied to all | initial weights, configuration |
| Reduce | all buffers are summed onto one rank | gathering metrics |
| All-reduce | all buffers are summed, and every rank gets the sum | data-parallel gradients; tensor-parallel activations |
| Reduce-scatter | all buffers are summed, and each rank gets one $1/n$ slice of the sum | sharded gradients (ZeRO, FSDP) |
| All-gather | each rank holds one slice, and every rank gets all of them | sharded parameters, just before use |
| All-to-all | each rank sends a different piece to every other rank | routing tokens to experts; changing the parallel layout |
| Send and receive | point to point between two ranks | activations between pipeline stages |

One identity matters more than the rest: **an all-reduce is a reduce-scatter followed by an all-gather**. Sum the slices so that each rank owns one finished slice, then share the finished slices. That is exactly how the fastest all-reduce algorithms work, and it's why sharded training (next lesson) costs about the same in communication as ordinary data parallelism.

## How fast can they possibly be?

Two lower bounds hold for any algorithm, in the latency–bandwidth model of the previous lesson.

**Bandwidth.** In an all-gather, each rank must receive the $n - 1$ slices it doesn't have, so at least $(n-1)/n$ of $S$ must arrive at every rank. A reduce-scatter needs the same, in the other direction. So an all-reduce, which is both, needs each rank to send and receive at least:

$$2\,\frac{n - 1}{n}\, S$$

bytes, which is close to twice the buffer, however many ranks there are.

**Latency.** In each round of messages, the number of ranks whose data could have reached a given rank can at most double. So combining data from all $n$ ranks takes at least $\lceil \log_2 n \rceil$ rounds, each paying the latency $\alpha$.

No algorithm meets both bounds on every network, so libraries choose between algorithms by message size.

## The algorithms

**Ring.** Arrange the ranks in a ring and split each buffer into $n$ chunks. In the reduce-scatter half, each rank passes a chunk to its neighbour, which adds it to its own; after $n - 1$ steps each rank owns one fully summed chunk. In the all-gather half, the finished chunks travel round the ring for another $n - 1$ steps. Each step moves $S/n$ bytes:

$$T_{\text{ring}} = 2(n - 1)\,\alpha + 2\,\frac{n - 1}{n}\,\frac{S}{\beta}$$

That meets the bandwidth bound exactly, but its latency grows linearly with $n$. Every link carries traffic in one direction to its neighbour, so rings map cleanly onto almost any network.

**Recursive doubling.** In round $k$, rank $r$ exchanges its whole buffer with rank $r \oplus 2^k$ (flipping bit $k$ of its number), and both add. After $\log_2 n$ rounds every rank has the total. It meets the latency bound but moves the whole buffer every round, so it suits small messages:

$$T_{\text{rd}} = \log_2 n\,\left(\alpha + \frac{S}{\beta}\right)$$

**Recursive halving and doubling.** This does the reduce-scatter by halving the data in each exchange, then the all-gather by doubling it back. It takes $2\log_2 n$ rounds, so in the model it meets the bandwidth bound exactly and comes within a factor of two of the latency bound. In real networks, its later rounds pair distant ranks whose traffic competes for the same links, which the simple model ignores.

**Trees.** A reduction up a binary tree followed by a broadcast down it takes about $2\log_2 n$ hops, and pipelining the data in small pieces keeps all levels busy. With a single tree, though, each inner rank sends to two children while the leaves send nothing, so the inner ranks' links carry twice the data. NCCL uses a **double binary tree**: two trees, each carrying half the data, arranged so that every rank is a leaf in one and an inner node in the other. That balances the work, and large messages move at close to full bandwidth.

**Hierarchical.** Real clusters have fast links inside a node and slower ones between nodes. A hierarchical all-reduce first reduce-scatters inside each node over NVLink. Then each GPU all-reduces its own $1/8$ slice with the matching GPUs in other nodes, all eight in parallel on their own rails. Finally it all-gathers inside the node. The slow network carries each byte as few times as possible.

**In the network.** Some switches can add the data themselves: NVIDIA's SHARP does this in InfiniBand switches and in NVSwitch. Each GPU sends its buffer once and receives the result once, roughly halving the traffic of a ring.

The lab steps through a ring all-reduce, then compares a ring, a tree and the naive approach of collecting everything on one GPU, as the message, the cluster and the network change.

:::widget all-reduce
:::

## NCCL in practice

On NVIDIA GPUs, collectives run through **NCCL**. A few of its ideas explain what you see when you profile:
- **Communicators** define the groups. A job creates many: one for the data-parallel ranks, one per tensor-parallel group, and so on.
- **Channels** run several rings or trees at once, each over different links and network cards, so the whole node's bandwidth is used.
- **Protocols** trade latency for bandwidth. The low-latency protocols put a flag beside every small block of data so the receiver can start immediately, at the cost of some bandwidth; the default protocol uses all the bandwidth but has more fixed cost.
- **Automatic selection** picks the algorithm and protocol for each call from a cost model of the hardware, much like the lab's.

To benchmark, NCCL's test programs report two numbers. The **algorithm bandwidth** is the buffer size divided by the time. The **bus bandwidth** scales it by the factor in the lower bound, so that it can be compared directly with the speed of the links:

$$\text{bus bandwidth} = \frac{S}{T} \cdot \frac{2(n - 1)}{n}$$

If an all-reduce's bus bandwidth is far below the link speed, something is wrong: a slow link, the wrong network interface, or messages too small to fill the pipe.

## Hiding communication

Communication that runs while the GPU computes costs nothing. PyTorch's data-parallel wrapper groups gradients into **buckets** of about 25 MB. During the backward pass, as soon as every gradient in a bucket is ready, it launches the bucket's all-reduce on a separate stream while the backward pass continues with earlier layers. Only the last bucket's communication is left exposed at the end. Buckets also keep each all-reduce well above the half-bandwidth size.

Sharded training does the same with all-gathers. While one layer computes, the next layer's parameters are already being gathered. Overlap isn't completely free: NCCL's kernels occupy some of the GPU's cores and memory bandwidth, slowing the computation they overlap a little.

## Sending less

When the network is the limit, send fewer bytes:
- **Lower precision.** Communicate gradients in bf16 rather than fp32, or gather parameters in fp8.
- **Compression.** Low-rank approximations of gradients (PowerSGD), or only their signs, with **error feedback**: each worker keeps what compression dropped and adds it to the next step's gradient, so nothing is lost for good.
- **Communicate less often.** In local SGD, each group of workers takes many steps on its own before the groups average their parameters. DiLoCo does this with an inner optimiser for the local steps and an outer optimiser applied to the averaged change. It cut communication by hundreds of times with little loss, enough to train across distant data centres.

## All-to-all

In a mixture-of-experts layer, each token goes to the GPUs holding its chosen experts, then comes back. Each of those is an **all-to-all**: every rank sends a different piece of its buffer to every other rank. With a non-blocking network, each rank must send and receive about $(n-1)/n$ of its buffer, at full speed only if the bisection bandwidth allows. All-to-all has two weaknesses. The slowest receiver sets the pace, so an expert that attracts too many tokens slows everyone. And its traffic crosses the whole network. Systems limit both. DeepSeek-V3, for example, sends each token to experts on at most four nodes, and forwards it within each node over NVLink.

:::exercise
id: collectives-sim
title: Simulate collectives
--- prompt
Simulate collective algorithms on lists of NumPy arrays, one per rank, by explicit message passing. Count the bytes each rank sends (a float64 value is 8 bytes; use `.nbytes`).

- `ring_all_reduce(buffers)`: a ring all-reduce. Split each buffer into `n` chunks with `np.array_split`. In each step, every rank sends one chunk to the next rank at the same time; first `n − 1` reduce-scatter steps, in which the receiver adds, then `n − 1` all-gather steps, in which it copies. Return `(results, sent)`: each rank's summed buffer, and the bytes each rank sent.
- `recursive_doubling_all_reduce(buffers)`: for a power-of-two number of ranks, in round `k` each rank exchanges its whole buffer with rank `r ^ 2**k` and both add. Return `(results, sent)`.
- `all_to_all(send)`: `send[r][j]` is the array rank `r` sends to rank `j`. Return `(recv, sent)`, where `recv[j][r]` is what rank `j` received from rank `r`. A rank's piece for itself costs nothing to send.
- `collective_time(algorithm, n, nbytes, alpha, beta)`: the latency–bandwidth time of an all-reduce for `"ring"`, `"tree"` (use `2⌈log₂ n⌉α + 2S/β`) and `"recursive_doubling"`. One rank costs nothing.
- `best_algorithm(n, nbytes, alpha, beta)`: the fastest of the three.
--- starter
import math
import numpy as np


def ring_all_reduce(buffers):
    total = sum(np.asarray(b, dtype=float) for b in buffers)
    return [total.copy() for _ in buffers], [0] * len(buffers)


def recursive_doubling_all_reduce(buffers):
    return ring_all_reduce(buffers)


def all_to_all(send):
    return send, [0] * len(send)


def collective_time(algorithm, n, nbytes, alpha, beta):
    return alpha + nbytes / beta


def best_algorithm(n, nbytes, alpha, beta):
    return "ring"
--- solution
import math
import numpy as np


def ring_all_reduce(buffers):
    n = len(buffers)
    chunks = [np.array_split(np.asarray(b, dtype=float).copy(), n) for b in buffers]
    sent = [0] * n
    for t in range(n - 1):
        messages = [(r, (r - t) % n, chunks[r][(r - t) % n].copy()) for r in range(n)]
        for r, c, data in messages:
            chunks[(r + 1) % n][c] = chunks[(r + 1) % n][c] + data
            sent[r] += data.nbytes
    for t in range(n - 1):
        messages = [(r, (r + 1 - t) % n, chunks[r][(r + 1 - t) % n].copy()) for r in range(n)]
        for r, c, data in messages:
            chunks[(r + 1) % n][c] = data
            sent[r] += data.nbytes
    return [np.concatenate(c) for c in chunks], sent


def recursive_doubling_all_reduce(buffers):
    n = len(buffers)
    data = [np.asarray(b, dtype=float).copy() for b in buffers]
    sent = [0] * n
    k = 1
    while k < n:
        for r in range(n):
            sent[r] += data[r].nbytes
        data = [data[r] + data[r ^ k] for r in range(n)]
        k *= 2
    return data, sent


def all_to_all(send):
    n = len(send)
    recv = [[send[r][j] for r in range(n)] for j in range(n)]
    sent = [sum(np.asarray(send[r][j]).nbytes for j in range(n) if j != r) for r in range(n)]
    return recv, sent


def collective_time(algorithm, n, nbytes, alpha, beta):
    if n == 1:
        return 0.0
    if algorithm == "ring":
        return 2 * (n - 1) * alpha + 2 * (n - 1) / n * nbytes / beta
    if algorithm == "tree":
        return 2 * math.ceil(math.log2(n)) * alpha + 2 * nbytes / beta
    if algorithm == "recursive_doubling":
        return math.log2(n) * (alpha + nbytes / beta)
    raise ValueError(algorithm)


def best_algorithm(n, nbytes, alpha, beta):
    return min(["ring", "tree", "recursive_doubling"], key=lambda a: collective_time(a, n, nbytes, alpha, beta))
--- tests
import numpy as np

rng = np.random.default_rng(0)
buffers = [rng.normal(size=23) for _ in range(5)]
originals = [b.copy() for b in buffers]
total = np.sum(buffers, axis=0)
results, sent = ring_all_reduce(buffers)
assert all(np.array_equal(b, o) for b, o in zip(buffers, originals)), "Don't modify the input buffers"
assert len(results) == 5 and all(np.allclose(r, total) for r in results), "Every rank should end with the sum"
assert sum(sent) == 2 * 4 * 23 * 8, f"Each chunk is sent n − 1 times in each half: 2 × 4 × 184 bytes in total. Got {sum(sent)}"
assert max(sent) <= 2 * 4 * 5 * 8, f"No rank should send more than 2(n − 1) of the largest chunks. Got {sent}"
assert sent[0] > 0, "Count the bytes sent"
one, sent_one = ring_all_reduce([np.arange(4.0)])
assert np.allclose(one[0], np.arange(4.0)) and sent_one == [0], "One rank has nothing to do"

buffers8 = [rng.normal(size=16) for _ in range(8)]
results8, sent8 = recursive_doubling_all_reduce(buffers8)
assert all(np.allclose(r, np.sum(buffers8, axis=0)) for r in results8)
assert sent8 == [3 * 16 * 8] * 8, f"Three rounds, each sending the whole buffer. Got {sent8}"
ring8 = ring_all_reduce(buffers8)[1]
assert sum(ring8) < sum(sent8), "The ring sends fewer bytes; recursive doubling takes fewer rounds"

send = [[np.full(3, 10 * r + j, dtype=float) for j in range(4)] for r in range(4)]
recv, sent_a2a = all_to_all(send)
assert all(np.allclose(recv[j][r], 10 * r + j) for j in range(4) for r in range(4)), "recv[j][r] must be what r sent to j"
assert sent_a2a == [3 * 3 * 8] * 4, f"Each rank sends its three other pieces of 24 bytes. Got {sent_a2a}"

alpha, beta = 5e-6, 50e9
assert abs(collective_time("ring", 64, 1e6, alpha, beta) - (126 * alpha + 2 * 63 / 64 * 1e6 / beta)) < 1e-12
assert abs(collective_time("recursive_doubling", 64, 1e6, alpha, beta) - 6 * (alpha + 1e6 / beta)) < 1e-12
assert abs(collective_time("tree", 64, 1e6, alpha, beta) - (12 * alpha + 2e6 / beta)) < 1e-12
assert collective_time("ring", 1, 1e9, alpha, beta) == 0
assert best_algorithm(64, 1e3, alpha, beta) == "recursive_doubling", "Tiny messages: fewest rounds wins"
assert best_algorithm(64, 1e6, alpha, beta) == "tree", "Medium messages: few rounds and near-full bandwidth"
assert best_algorithm(64, 1e9, alpha, beta) == "ring", "Huge messages: the fewest bytes wins"
assert abs(collective_time("tree", 5, 0, 1.0, 1.0) - 6) < 1e-12, "Five ranks need ⌈log₂ 5⌉ = 3 rounds up the tree and 3 down"
assert abs(collective_time("ring", 2, 1e6, 1.0, 1e6) - 3) < 1e-12, "Two ranks: two rounds of latency, and 2 × 1/2 of the data"
assert all(collective_time(a, 1, 1e9, alpha, beta) == 0 for a in ("ring", "tree", "recursive_doubling")), "One rank costs nothing, whatever the algorithm"
--- hint
Collect all of a step's messages before delivering any of them, because the ranks send at the same time; copy each chunk as you send it. In the reduce-scatter, rank `r` sends chunk `(r − t) % n` at step `t`; in the all-gather, it sends chunk `(r + 1 − t) % n`. For recursive doubling, every rank sends its current buffer each round, then everyone adds its partner's.
:::

:::quiz
Q: Which collective does sharded training use to give every GPU a layer's full parameters just before that layer runs?
- Reduce-scatter
+ All-gather
- Broadcast
- All-to-all
E: Each GPU holds one slice of the parameters; an all-gather gives every GPU all the slices.

Q: An all-reduce can be built from which two collectives, one after the other?
+ A reduce-scatter, then an all-gather
- A broadcast, then a reduce
- An all-to-all, then a broadcast
- A gather, then an all-to-all
E: Sum so that each rank owns one finished slice, then share the slices. The ring algorithm does exactly this.

Q: In recursive doubling with 16 ranks, how many times its buffer size does each rank send in total?
= 4 ~ 0
E: log₂ 16 = 4 rounds, each sending the whole buffer. A ring sends only 2 × 15/16 ≈ 1.9 times the buffer, but in 30 steps.

Q: What is the least amount of data each of 8 ranks must send in an all-reduce, as a multiple of the buffer size?
= 1.75 ~ 0.01
E: 2(n − 1)/n = 2 × 7/8 = 1.75.

Q: An all-reduce of 1 GB across 8 GPUs takes 5 ms. What is its bus bandwidth, in GB/s?
= 350 ~ 1
E: The algorithm bandwidth is 1 GB / 5 ms = 200 GB/s, and the bus bandwidth is 200 × 2 × 7/8 = 350 GB/s.

Q: Why do training frameworks send gradients in buckets of tens of megabytes rather than one tensor at a time?
+ Many small all-reduces would each pay the fixed latency, while buckets stay well above the half-bandwidth size and can overlap with the backward pass
- NCCL can't send tensors smaller than 25 MB
- Buckets use less GPU memory
- It makes the gradients more accurate
E: Latency dominates small messages. Bucketing amortises it and still starts communication early.

Q: What is the main idea of DiLoCo and other local-SGD methods?
+ Groups of workers take many steps independently and only occasionally average their parameters, cutting communication by orders of magnitude
- Compress every gradient to one bit
- Run every collective in the network switches
- Replace all-reduce with all-to-all
E: Communicating every H steps instead of every step divides the traffic by H. An outer optimiser applied to the averaged change keeps quality close to fully synchronous training.
:::
