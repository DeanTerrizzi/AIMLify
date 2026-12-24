---
id: cluster-hardware
title: Cluster Hardware and Networks
summary: The machine that trains a frontier model is thousands of GPUs wired together, and the wiring matters as much as the GPUs. What's inside a node, how nodes connect, the latency–bandwidth model of a link, topologies and bisection bandwidth, power and cooling, storage, and which kind of parallelism belongs on which link.
minutes: 24
xp: 110
tags: clusters, networking, nvlink, infiniband, hardware
added: 0.5.0
---

A large training run uses thousands of GPUs as if they were one computer, and from the inside that computer looks very unlike a single machine. Two GPUs in the same server can exchange data about ten times faster than two GPUs in different servers, and a GPU reads its own memory several times faster still. Every design decision in distributed training follows from that hierarchy. This lesson builds it up from a single node.

## Inside a node

A typical training server holds **8 GPUs**. Take an NVIDIA H100 node as the example:
- **GPU memory.** Each GPU has 80 GB of HBM, readable at about 3.35 TB/s.
- **NVLink.** The GPUs talk to each other through NVLink, about 450 GB/s in each direction per GPU, routed through **NVSwitch** chips so that every GPU can reach every other at full speed at once.
- **PCIe.** The GPUs connect to the CPUs and network cards over PCIe Gen5, about 64 GB/s each way.
- **Network.** There is usually one network card per GPU, at 400 Gb/s, which is 50 GB/s.
- **Host.** Two CPUs, a terabyte or two of ordinary memory, and fast local SSDs.

The first two steps down that list are each about seven times slower than the one before, and the network is a little slower than PCIe:

| Path | Bandwidth per GPU, one direction |
|---|---|
| HBM, inside the GPU | ~3,350 GB/s |
| NVLink, to a GPU in the same node | ~450 GB/s |
| PCIe, to the CPU or network card | ~64 GB/s |
| Network, to a GPU in another node | ~50 GB/s |

That ladder is the most important fact about a cluster. Communication that happens constantly has to stay high on it.

## Between nodes

Each GPU's network card connects to a switched network, usually **InfiniBand** or Ethernet running RDMA (**RoCE**). Remote direct memory access lets a network card read and write another machine's memory without involving either CPU. With **GPUDirect RDMA**, it reads and writes GPU memory directly, so data goes from one GPU to the network to another GPU without stopping in host memory.

The switches are arranged in a **fat tree**, also called a Clos network. Nodes connect to *leaf* switches, leaves connect to *spine* switches, and large clusters add a third tier. A fat tree is **non-blocking** if each tier has as much bandwidth going up as coming in from below; then any half of the cluster can talk to the other half at full speed. Building it to save money with less bandwidth higher up is called **oversubscription**: at 2:1, traffic that crosses the spine gets half speed.

AI clusters are usually **rail-optimised**. GPU 0 of every node connects to one leaf switch, GPU 1 of every node to another, and so on, with each such set called a rail. Collective operations mostly pair GPU *k* in one node with GPU *k* in others, so most traffic crosses a single switch.

Two other designs are worth knowing:
- **Larger NVLink domains.** NVIDIA's GB200 NVL72 joins 72 GPUs in one rack into a single NVLink domain, at 1.8 TB/s per GPU in both directions combined. That moves the "inside a node" boundary from 8 GPUs to 72, which matters for the kinds of parallelism that need the fastest links.
- **Tori.** Google's TPU pods connect thousands of chips directly to their neighbours in a three-dimensional **torus**, with optical switches that can rewire the topology between jobs.

## The latency–bandwidth model

The simplest useful model of a link charges a fixed **latency** $\alpha$ for every message, plus the time to push its bytes through the **bandwidth** $\beta$:

$$T(S) = \alpha + \frac{S}{\beta}$$

For a network between nodes, $\alpha$ is a few microseconds and $\beta$ tens of GB/s. The message size at which the two terms are equal is the **half-bandwidth size**:

$$S_{1/2} = \alpha\,\beta$$

At that size, a transfer achieves exactly half the link's bandwidth. With $\alpha = 5$ µs and $\beta = 50$ GB/s, $S_{1/2}$ is 250 KB. Messages much smaller than that are dominated by latency, no matter how fast the link is. That's why frameworks bundle many small gradient tensors into buckets of tens of megabytes before communicating them, and why collective libraries switch algorithms for small messages. You will use this model throughout the module, and the all-reduce lab in the next lesson is built on it.

## Topology and bisection bandwidth

Cut a network into two equal halves in the worst possible place. The total bandwidth of the links you had to cut is its **bisection bandwidth**, and it bounds any pattern in which everyone talks to everyone, such as the **all-to-all** exchange that routes tokens to experts in mixture-of-experts models.

- **A non-blocking fat tree** has full bisection: with $N$ nodes, $N/2$ node links' worth of bandwidth crosses any cut.
- **A 3-D torus** of $k \times k \times k$ chips can be cut across one dimension, severing two planes of $k^2$ links each (two, because of the wrap-around links). That's $2k^2$ links for $k^3$ chips. For 4,096 chips ($k = 16$), 512 links cross the cut, against 2,048 for a fat tree of the same size.

Tori are cheaper and excellent for traffic between neighbours, which covers ring collectives and the patterns of many parallel layouts. Fat trees handle arbitrary traffic better. Neither is simply better; the workload decides.

## Power, cooling and storage

An H100 draws up to 700 W. A node with 8 of them, plus CPUs, memory and network cards, draws over 10 kW, and a rack of them 40 kW or more. Dense racks such as the NVL72 draw well over 100 kW and need liquid cooling. A cluster of 100,000 GPUs needs well over 100 megawatts, the output of a sizeable power station. The building's power and cooling now constrain cluster design as much as the chips do.

Storage has to absorb two very different loads. Training data streams in steadily, which is modest for text and heavy for video. **Checkpoints** arrive as huge bursts. Training with mixed-precision Adam holds about 16 bytes of state per parameter. A checkpoint needs 12 of them, for the fp32 weights and Adam's two moment estimates, so a 400-billion-parameter model writes nearly 5 terabytes at a time, and every GPU waits unless the write is handled cleverly. The fault-tolerance lesson comes back to this. Large clusters use parallel file systems or object stores that spread data over many servers to provide the aggregate bandwidth.

## Where each kind of parallelism goes

The ladder decides where each parallel strategy runs:

| Strategy | Communication | Where it goes |
|---|---|---|
| Tensor parallelism | all-reduces inside every layer, on the critical path | inside a node or NVLink domain |
| Expert parallelism | all-to-all twice per MoE layer | inside the NVLink domain if possible, otherwise needs high bisection bandwidth |
| Pipeline parallelism | activations sent point to point between stages | across nodes; small messages |
| Data parallelism and sharding | all-reduce, all-gather and reduce-scatter once per step or per layer, overlapped with compute | across the whole cluster |

The next lessons cover the collective operations themselves, then how sharded training uses them.

:::exercise
id: cluster-math
title: Cluster arithmetic
--- prompt
Implement these in Python.

- `transfer_time(nbytes, alpha, beta)`: the latency–bandwidth model of sending one message.
- `half_bandwidth_size(alpha, beta)`: the message size at which a transfer achieves half the link's bandwidth.
- `bucketed_time(total_bytes, bucket_bytes, alpha, beta)`: the time to send `total_bytes` as separate messages of at most `bucket_bytes` each, one after another.
- `bottleneck(path)`: given a list of `(name, bandwidth)` links that data must cross in turn, return the slowest one as a `(name, bandwidth)` pair.
- `torus_bisection_links(k)` and `fat_tree_bisection_links(nodes)`: the links crossing the bisection of a `k × k × k` torus with wrap-around links, and of a non-blocking fat tree with one link per node.
- `facility_megawatts(gpus, gpu_watts, other_share, pue)`: the facility's power when the rest of each server draws `other_share` on top of the GPUs' power, and the building's overhead is given by its PUE.
--- starter
import math


def transfer_time(nbytes, alpha, beta):
    return nbytes / beta


def half_bandwidth_size(alpha, beta):
    return beta / 2


def bucketed_time(total_bytes, bucket_bytes, alpha, beta):
    return alpha + total_bytes / beta


def bottleneck(path):
    return path[-1]


def torus_bisection_links(k):
    return k ** 3 // 2


def fat_tree_bisection_links(nodes):
    return nodes


def facility_megawatts(gpus, gpu_watts, other_share, pue):
    return gpus * gpu_watts / 1e6
--- solution
import math


def transfer_time(nbytes, alpha, beta):
    return alpha + nbytes / beta


def half_bandwidth_size(alpha, beta):
    return alpha * beta


def bucketed_time(total_bytes, bucket_bytes, alpha, beta):
    buckets = math.ceil(total_bytes / bucket_bytes)
    return buckets * alpha + total_bytes / beta


def bottleneck(path):
    return min(path, key=lambda link: link[1])


def torus_bisection_links(k):
    return 2 * k * k


def fat_tree_bisection_links(nodes):
    return nodes // 2


def facility_megawatts(gpus, gpu_watts, other_share, pue):
    return gpus * gpu_watts * (1 + other_share) * pue / 1e6
--- tests
assert abs(transfer_time(1e6, 5e-6, 50e9) - 25e-6) < 1e-12, f"5 µs of latency plus 1 MB at 50 GB/s (20 µs). Got {transfer_time(1e6, 5e-6, 50e9)}"

half = half_bandwidth_size(5e-6, 50e9)
assert abs(half - 250_000) < 1e-6, f"Expected 250 KB. Got {half}"
achieved = half / transfer_time(half, 5e-6, 50e9)
assert abs(achieved - 25e9) < 1, "At the half-bandwidth size, a transfer runs at exactly half speed"

big = bucketed_time(14e9, 25e6, 5e-6, 50e9)
tiny = bucketed_time(14e9, 1e3, 5e-6, 50e9)
assert abs(big - (560 * 5e-6 + 0.28)) < 1e-9, f"14 GB in 25 MB buckets is 560 messages. Got {big}"
assert tiny > 200 * big, f"In 1 KB messages, latency should swamp everything: {tiny:.1f} s against {big:.2f} s"
assert abs(bucketed_time(10, 3, 1.0, 1e12) - 4.0) < 1e-6, "10 bytes in messages of at most 3 is 4 messages"

path = [("HBM", 3350), ("NVLink", 450), ("PCIe", 64), ("network", 50)]
assert bottleneck(path) == ("network", 50)
assert bottleneck([("a", 10), ("b", 5), ("c", 20)]) == ("b", 5)

assert torus_bisection_links(16) == 512, f"Two planes of 16 × 16 links. Got {torus_bisection_links(16)}"
assert fat_tree_bisection_links(4096) == 2048
assert fat_tree_bisection_links(4096) // torus_bisection_links(16) == 4

mw = facility_megawatts(100_000, 700, 0.5, 1.2)
assert abs(mw - 126) < 1e-9, f"100,000 × 700 W × 1.5 × 1.2 = 126 MW. Got {mw}"
--- hint
The number of messages is the total divided by the bucket size, rounded up with `math.ceil`. For the bottleneck, `min` takes a `key` function. The facility's power multiplies the GPUs' power by `1 + other_share` for the rest of the servers, then by the PUE.
:::

:::quiz
Q: In an 8-GPU H100 node, which path is slowest per GPU?
- HBM inside the GPU
- NVLink to another GPU in the node
- PCIe to the CPU
+ The network card to another node
E: Roughly 3,350, 450, 64 and 50 GB/s in each direction. Leaving the node costs about nine times the bandwidth of staying on NVLink.

Q: A link has a latency of 10 µs and a bandwidth of 25 GB/s. What is its half-bandwidth size, in KB (1 KB = 1,000 bytes)?
= 250 ~ 1
E: α × β = 10⁻⁵ s × 25 × 10⁹ B/s = 250,000 bytes.

Q: What does it mean for a cluster network to be rail-optimised?
+ GPU k of every node connects to the same leaf switch, so traffic between matching GPUs in different nodes crosses only one switch
- Every GPU has a direct cable to every other GPU
- The network is a torus
- Each node has a single network card shared by its GPUs
E: Collectives mostly pair GPU k in one node with GPU k in others, so putting them on the same rail keeps that traffic one hop away.

Q: Why is tensor parallelism usually kept inside one node?
+ It needs several all-reduces inside every layer, on the critical path, so it needs the fastest links
- It needs more GPU memory than one node has
- It only works with 8 GPUs
- The network can't carry activations
E: Tensor parallelism communicates activations within each layer's computation. Over a network an order of magnitude slower than NVLink, the GPUs would mostly wait.

Q: How many times as many links cross the bisection of a non-blocking fat tree as cross that of a 16 × 16 × 16 torus with the same number of nodes?
= 4 ~ 0
E: The fat tree has 4,096 / 2 = 2,048; the torus 2 × 16² = 512.

Q: 1,000 GPUs draw 700 W each, the rest of the servers add 50%, and the PUE is 1.25. How many megawatts does the facility draw?
= 1.31 ~ 0.01
E: 1,000 × 700 W × 1.5 × 1.25 = 1.3125 MW.

Q: Training uses mixed-precision Adam at about 16 bytes per parameter. How many terabytes is the full training state of a 70-billion-parameter model?
= 1.12 ~ 0.02
E: 70 × 10⁹ × 16 bytes = 1.12 × 10¹² bytes.
:::
