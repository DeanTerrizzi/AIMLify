---
id: memory-hierarchy
title: The GPU Memory Hierarchy
summary: Where a GPU keeps data and what each level costs. Registers, shared memory, the L1 and L2 caches and HBM, coalesced and strided access, shared-memory bank conflicts and the padding trick, Little's law and why a GPU needs so many loads in flight, asynchronous copies, and links to the host and other GPUs.
minutes: 25
xp: 110
tags: gpu, memory, coalescing, shared-memory, performance
added: 0.5.0
---

Most GPU kernels in ML are limited by how fast they can move data, not by how fast they can do arithmetic. Making them faster means knowing where data lives, what each level of memory costs, and the access patterns each level rewards and punishes.

## The levels

From fastest and smallest to slowest and largest, with rough figures for an H100:

| Level | Size | Shared by | Speed |
| --- | --- | --- | --- |
| Registers | 256 KB per SM | one thread each | about 1 cycle |
| Shared memory and L1 | up to 256 KB per SM | the threads of a block | tens of cycles |
| L2 cache | 50 MB | the whole GPU | a few hundred cycles |
| HBM (global memory) | 80 GB | the whole GPU, 3.35 TB/s | several hundred cycles |
| Host memory over PCIe | the CPU's RAM | the CPU and GPU, about 64 GB/s each way | microseconds |

**Registers** hold each thread's working values. Using too many per thread lowers occupancy, and running out makes the compiler *spill* values to slower memory.

**Shared memory** is a scratchpad that the programmer manages, shared by the threads of one block. It lives on the SM, in the same storage as the L1 cache, and the split between the two can be configured. Kernels use it to stage data that several threads will reuse.

The **L2 cache** is shared by every SM and caches HBM automatically. **HBM**, high-bandwidth memory, is the GPU's main memory: what `torch.cuda.memory_allocated()` counts, and where every tensor lives between kernels.

The trend is the point. Each level down is several times slower than the one above, and the fast levels are tiny: all of an H100's registers, shared memory and caches together hold less than 1/500 of what its HBM does. A fast kernel loads data from HBM as few times as possible, and reuses it as much as possible from the levels above.

## Coalescing: how a warp loads

A warp's 32 threads issue their loads together, and the hardware fetches global memory in **32-byte sectors**, grouped into 128-byte cache lines. If 32 threads read 32 consecutive 4-byte floats, those 128 bytes fall in four sectors, and every byte fetched is used. The access is **coalesced**.

Spread the same 32 reads out and the cost multiplies:

- With a **stride of 2** (every other float), the warp touches 8 sectors to use half their bytes, an efficiency of 50%.
- With a **stride of 8 floats or more**, each thread needs its own sector, so 32 sectors are fetched to use 4 bytes of each: 12.5% efficiency.
- **Random** addresses are as bad as large strides.

Two habits follow:

- **Make consecutive threads touch consecutive addresses.** In a row-major matrix, threads that walk along a row are coalesced, and threads that walk down a column are strided.
- **Prefer a structure of arrays to an array of structures.** Store all the x coordinates together, then all the y coordinates, rather than (x, y, z) triples, when a kernel reads one field at a time.

The classic problem is the **transpose**: reading rows is coalesced, but then writing them as columns is strided. The fix is to read a tile with coalesced loads into shared memory, then write it out with coalesced stores in the other order. Shared memory doesn't care about strides in the same way, though it has its own rule.

## Shared memory and bank conflicts

Shared memory is split into **32 banks**, each 4 bytes wide, and consecutive 4-byte words go to consecutive banks: word $w$ lives in bank $w \bmod 32$. A warp's access completes in one step if its 32 threads hit 32 different banks. Two cases are free:

- several threads reading the *same* word, which is **broadcast** to all of them;
- threads hitting *different* banks, whatever the order.

But if several threads touch *different* words in the *same* bank, those accesses are serialised. That is a **bank conflict**: $n$ different words in one bank make an $n$-way conflict, which takes $n$ times as long.

Reading a column of a 32 × 32 tile of floats is the worst case. Row $r$, column $c$ is word $32r + c$, so a whole column sits in one bank, a 32-way conflict. The standard fix costs a little memory: **pad** each row to 33 words. Now column $c$ of row $r$ is word $33r + c$, in bank $(r + c) \bmod 32$, so every row lands in a different bank.

## Little's law: why so many loads in flight

**Little's law** links bandwidth, latency and the amount of work in flight:

$$\text{bytes in flight} = \text{bandwidth} \times \text{latency}$$

To use 3.35 TB/s of bandwidth when each load takes around half a microsecond to return, the GPU must have about $3.35 \times 10^{12} \times 0.5 \times 10^{-6} \approx 1.7$ MB of loads outstanding at every moment. That is about 13 KB per SM, far more than a handful of threads can request. It is the real reason GPUs need many resident warps, each with several independent loads in flight. A kernel with too little in flight can't reach full bandwidth, however coalesced its accesses are.

Newer GPUs add hardware to help:

- **Asynchronous copies**, `cp.async` on A100, move data from global memory into shared memory without tying up registers.
- H100's **Tensor Memory Accelerator** (TMA) copies whole tiles with a single instruction.
- **Double buffering** combines with both: load the next tile while computing on the current one, so that memory and arithmetic overlap.

## The roofline, level by level

The roofline model from The Forge applies at every level of the hierarchy. A kernel's arithmetic intensity measured against HBM traffic decides whether HBM limits it. But data reused from shared memory or registers doesn't count against HBM, and that is the whole idea of **tiling**: load a tile once from HBM, then reuse it many times from on-chip memory. That raises the intensity against HBM. The next lesson does exactly this for matrix multiplication.

## Beyond one GPU's memory

Data from the CPU crosses **PCIe**, at about 64 GB/s each way on PCIe 5, roughly fifty times slower than HBM. Training loops therefore keep data on the GPU, and overlap copies with computation by using pinned memory and separate streams. GPUs in the same server talk over **NVLink**, at up to 900 GB/s per H100, and servers talk over InfiniBand or Ethernet at a fraction of that. Those links set the cost of distributed training, the subject of the last module in this track.

:::exercise
id: coalescing
title: Sectors, banks and bytes in flight
--- prompt
Model how a warp's addresses turn into memory traffic.

- `sectors(addresses, sector=32)`: the number of distinct 32-byte sectors touched by a list of byte addresses, one per thread.
- `efficiency(addresses, size=4)`: the useful bytes (each thread reads `size` bytes) divided by the bytes fetched (sectors × 32).
- `bank_conflict(addresses, banks=32, width=4)`: the degree of conflict in a shared-memory access. Word `w = address // width` lives in bank `w % banks`. Return the largest number of *distinct* words that fall in any one bank (1 means conflict-free; threads that read the same word share it).
- `column_addresses(row_words, col)`: the byte addresses read by threads 0 to 31 when thread `t` reads row `t`, column `col` of a row-major tile of 4-byte floats whose rows are `row_words` words long.
- `bytes_in_flight(bandwidth, latency)`: Little's law.
--- starter
def sectors(addresses, sector=32):
    return len(addresses)


def efficiency(addresses, size=4):
    return 1.0


def bank_conflict(addresses, banks=32, width=4):
    return 1


def column_addresses(row_words, col):
    return [4 * (col + t) for t in range(32)]


def bytes_in_flight(bandwidth, latency):
    return bandwidth / latency
--- solution
def sectors(addresses, sector=32):
    return len({a // sector for a in addresses})


def efficiency(addresses, size=4):
    return len(addresses) * size / (sectors(addresses) * 32)


def bank_conflict(addresses, banks=32, width=4):
    words_in_bank = {}
    for a in addresses:
        w = a // width
        words_in_bank.setdefault(w % banks, set()).add(w)
    return max(len(words) for words in words_in_bank.values())


def column_addresses(row_words, col):
    return [4 * (t * row_words + col) for t in range(32)]


def bytes_in_flight(bandwidth, latency):
    return bandwidth * latency
--- tests
consecutive = [4 * t for t in range(32)]
assert sectors(consecutive) == 4 and efficiency(consecutive) == 1.0, "32 consecutive floats fill 4 sectors exactly"
stride2 = [8 * t for t in range(32)]
assert sectors(stride2) == 8 and efficiency(stride2) == 0.5, f"Stride 2 touches 8 sectors and uses half of each. Got {sectors(stride2)}, {efficiency(stride2)}"
far = [128 * t for t in range(32)]
assert sectors(far) == 32 and efficiency(far) == 0.125, "Large strides need one sector per thread"
offset = [4 * t + 16 for t in range(32)]
assert sectors(offset) == 5, "A misaligned run of 128 bytes straddles 5 sectors"

assert bank_conflict(consecutive) == 1, "Consecutive words hit 32 different banks"
assert bank_conflict([0] * 32) == 1, "Every thread reading the same word is a broadcast, not a conflict"
assert bank_conflict(stride2) == 2, "Stride 2 puts two different words in each even bank"
assert column_addresses(32, 3)[:3] == [12, 140, 268], f"Thread t reads word t * 32 + 3. Got {column_addresses(32, 3)[:3]}"
assert bank_conflict(column_addresses(32, 5)) == 32, "A column of a 32-wide tile sits in a single bank"
assert bank_conflict(column_addresses(33, 5)) == 1, "Padding rows to 33 words spreads a column over every bank"

assert abs(bytes_in_flight(3.35e12, 0.5e-6) - 1.675e6) < 1, "3.35 TB/s × 0.5 µs ≈ 1.7 MB"
assert bank_conflict([0, 128, 4]) == 2, "Words 0 and 32 both live in bank 0; the busiest bank sets the degree of conflict"
--- hint
A sector is `address // 32`, so count the distinct values. For banks, group the distinct word numbers by `word % 32` and take the largest group. The column address of thread `t` is `4 * (t * row_words + col)`.
:::

:::quiz
Q: A warp's 32 threads each read a 4-byte float with a stride of 4 floats (16 bytes) between neighbours. How many 32-byte sectors does the access touch?
= 16 ~ 0
E: The warp spans 32 × 16 = 512 bytes, which is 16 sectors, and uses 4 of every 16 bytes: 25% efficiency.

Q: Why is a naive matrix transpose slow on a GPU?
+ Either its loads or its stores are strided
- Transposes need double precision to be exact
- The GPU has no single instruction for a transpose
- It needs more registers than a thread can have
E: It reads rows with coalesced loads but writes columns with strided stores, or the other way round. Staging a tile through shared memory makes both the loads and the stores coalesced.

Q: All 32 threads of a warp read the same 4-byte word of shared memory. What happens?
+ The word is broadcast to every thread in one step
- A 32-way bank conflict, so that the threads have to read the word one after the other
- The access fails
- It is served from HBM instead
E: Conflicts come only from different words in the same bank.

Q: Why does padding a 32 × 32 shared-memory tile to 33 columns help?
+ A column's 32 elements then fall in different banks
- It aligns the rows to 128 bytes, the size of a cache line
- It makes the tile fit in L2
- It doubles the bandwidth of the shared memory for each thread
E: The padding shifts each row by one bank. The cost is one extra word per row, about 3% more shared memory.

Q: A GPU has 2 TB/s of memory bandwidth, and its loads take 1 µs to return. How many megabytes must be in flight to use the full bandwidth?
= 2 ~ 0.01
E: Little's law: 2 × 10¹² B/s × 10⁻⁶ s = 2 × 10⁶ bytes.

Q: What does double buffering achieve?
+ It lets loading and computing happen at once
- It stores every tensor twice, in case one is lost
- It doubles the size of the L2 cache for each SM
- It runs two kernels on the same data, and compares them
E: The next tile is loaded into on-chip memory while the current one is being computed on. With enough in flight, the arithmetic units rarely wait for memory.
:::
