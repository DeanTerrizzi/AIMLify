---
id: tiled-matmul
title: Tiled Matrix Multiplication
summary: The most important kernel in deep learning, built up from the naive version. Why the naive kernel wastes memory bandwidth, tiling through shared memory and registers, the arithmetic intensity a tile buys, tensor cores, double buffering, waves and tile quantisation, skinny products, and why shapes that are multiples of 64 run faster.
minutes: 28
xp: 120
tags: gpu, matmul, tiling, tensor-cores, performance
added: 0.5.0
---

Matrix multiplication does almost all of the arithmetic in a transformer: the projections, the MLPs, and the attention scores. A GPU's headline speed is really its speed at this one operation, and every ML engineer who works on performance eventually needs to know how it is done. This lesson builds a fast matrix multiplication up from the naive version, using the memory hierarchy from the previous lesson.

## The naive kernel

To compute $C = AB$, with $A$ of shape $M \times K$ and $B$ of shape $K \times N$, the obvious kernel gives each thread one element of $C$. Each thread computes a dot product of length $K$: for each step it loads one value of $A$ and one of $B$, and does one multiply–add, which is two floating-point operations.

That is 2 FLOPs for every 8 bytes loaded in fp32, an arithmetic intensity of 0.25 FLOPs per byte. An A100 doing fp32 arithmetic needs about 12.5 FLOPs per byte to keep its arithmetic units busy, so the naive kernel runs at about 2% of peak. Caches help a little, because neighbouring threads load the same values, but not nearly enough.

The waste is plain: every value of $A$ is loaded $N$ times, once for each column of $C$ that uses it, and every value of $B$ is loaded $M$ times.

## Tiling through shared memory

The fix is reuse. Give each block of threads a $T \times T$ **tile** of $C$. To compute it, the block needs a band of $T$ rows of $A$ and a band of $T$ columns of $B$, all the way along $K$. It walks along $K$ in thin slices:

1. Load a $T \times k$ slice of $A$'s band and a $k \times T$ slice of $B$'s band into shared memory, with coalesced loads.
2. Wait for every thread at a barrier.
3. Each thread updates its share of the tile's running sums, using values from shared memory.
4. Wait again, then move to the next slice.

Every value now comes in from global memory once per *tile*, not once per output element, and is used $T$ times from shared memory. Counting traffic: $A$ is read once for each of the $N/T$ columns of tiles, and $B$ once for each of the $M/T$ rows of tiles. With 4-byte values, for large square matrices, the arithmetic intensity is:

$$I = \frac{2MNK}{4(MKN/T + KNM/T)} = \frac{T}{4}$$

The intensity grows in proportion to the tile size: 1 for 4 × 4 tiles, 16 for 64 × 64, and 32 for 128 × 128. Somewhere between 32 and 64 it crosses the A100's ridge point, and the kernel becomes limited by arithmetic, not memory.

:::widget tiled-matmul
:::

## Register tiling

Shared memory isn't free either. A load from it costs about as much as the multiply–add that uses it, so a thread that reloads both operands for every multiply–add is limited by shared memory instead. The same trick works one level up. Each thread computes a small block of outputs, say 8 × 8, holding the running sums in **registers**. At each step along $K$ it loads 8 values of $A$ and 8 of $B$ from shared memory, and does 64 multiply–adds with them. Fast kernels tile at every level of the hierarchy: block tiles in shared memory, then warp tiles, then thread tiles in registers.

That also limits the tile size. A 128 × 128 tile needs 16,384 running sums, or 64 KB of registers. An SM has 256 KB, which must also hold operands, addresses and other blocks. A 256 × 256 tile would need the whole register file for its sums alone.

## Tensor cores

Modern GPUs do most matrix arithmetic in **tensor cores**, units that each multiply small matrices, such as 16 × 8 by 8 × 8, in a single instruction. An H100 delivers about 989 trillion dense bf16 FLOP/s from its tensor cores, roughly 15 times what its ordinary cores manage in fp32. But its memory bandwidth is only about twice an A100's, so the ridge point rises to around 300 FLOPs per byte, and keeping tensor cores busy takes much more reuse.

Tensor-core kernels use larger tiles, such as 128 × 256. They schedule blocks so that neighbouring tiles run at the same time and share their panels through the L2 cache. They also use the asynchronous copies from the previous lesson to keep data flowing. This is why matrix multiplication libraries are among the most carefully tuned software in existence, and why compilers usually call them rather than generating their own.

## Double buffering

In the loop above, the arithmetic waits while each slice loads. **Double buffering**, or more generally *software pipelining*, uses two or more slices of shared memory. While the threads compute on one slice, asynchronous copies fill the next. With enough stages in flight, memory latency disappears behind arithmetic, at the cost of more shared memory per block.

## Waves and tile quantisation

A GPU runs blocks in **waves**: with 108 SMs and one block per SM, the first 108 tiles run together, then the next 108, and so on. If the number of tiles isn't a multiple of 108, the last wave is partly empty and some SMs sit idle. A 1,024 × 1,024 product with 128 × 128 tiles has only 64 tiles, so 44 of an A100's 108 SMs do nothing at all.

Smaller tiles make more tiles and fill the GPU better, but give less reuse. Choosing the tile size for each shape is exactly what the autotuning from the compilers lesson does. Libraries have further tricks too: **split-K** divides the long $K$ dimension among several blocks and adds up their partial results at the end, which creates more parallel work when $M$ and $N$ are small.

**Tile quantisation** is the cousin of this problem at the edges. A matrix dimension of 1,000 with tiles of 128 needs 8 tiles, the last one mostly padding. That's why dimensions that are multiples of 64 or 128, such as hidden sizes, vocabulary sizes and batch sizes, often run noticeably faster than their neighbours. Padding a vocabulary of 50,257 up to 50,304, a multiple of 64, is a well-known example.

## Skinny products

When $M$ is small, every tile has at most $M$ rows, and each value of $B$ can be reused at most $M$ times. Decoding one token at a time is the extreme case: $M$ is the batch size, and with a batch of 8 the arithmetic intensity can't exceed about 4 FLOPs per byte, however clever the tiling. Generation is therefore memory-bound, and its speed depends on how fast the weights can be read. That is why batching more requests together, quantising weights to fewer bits, and speculative decoding, which checks several tokens per pass, all speed it up.

:::exercise
id: tiled-matmul-ex
title: Tile a matrix multiplication and count the loads
--- prompt
Write a tiled matrix multiplication in NumPy that counts its traffic.

- `tiled_matmul(A, B, T)`: compute `C = A @ B` one `T × T` tile of `C` at a time. For each tile, walk along `K` in slices of width `T`, and load the needed slice of `A` and of `B` (count the elements in each slice you load). Return `(C, loads)`, where `loads` is the total number of elements loaded from `A` and `B`. Tiles at the edges may be smaller.
- `expected_loads(M, N, K, T)`: the formula for those loads: `A` is read once per column of tiles, `B` once per row of tiles.
- `intensity(M, N, K, T, bytes_per=4)`: FLOPs (`2MNK`) divided by the bytes loaded from `A` and `B`.
- `waves(tiles, sms)` and `busy(tiles, sms)`: the number of waves, and the share of SM slots used across them.
--- starter
import numpy as np


def tiled_matmul(A, B, T):
    return A @ B, 0


def expected_loads(M, N, K, T):
    return M * K + K * N


def intensity(M, N, K, T, bytes_per=4):
    return 0.25


def waves(tiles, sms):
    return tiles // sms


def busy(tiles, sms):
    return 1.0
--- solution
import math
import numpy as np


def tiled_matmul(A, B, T):
    M, K = A.shape
    N = B.shape[1]
    C = np.zeros((M, N))
    loads = 0
    for i in range(0, M, T):
        for j in range(0, N, T):
            acc = np.zeros((min(T, M - i), min(T, N - j)))
            for k in range(0, K, T):
                a = A[i:i + T, k:k + T]
                b = B[k:k + T, j:j + T]
                loads += a.size + b.size
                acc += a @ b
            C[i:i + T, j:j + T] = acc
    return C, loads


def expected_loads(M, N, K, T):
    return M * K * math.ceil(N / T) + K * N * math.ceil(M / T)


def intensity(M, N, K, T, bytes_per=4):
    return 2 * M * N * K / (bytes_per * expected_loads(M, N, K, T))


def waves(tiles, sms):
    return math.ceil(tiles / sms)


def busy(tiles, sms):
    return tiles / (waves(tiles, sms) * sms)
--- tests
import numpy as np

rng = np.random.default_rng(0)
A, B = rng.normal(size=(64, 48)), rng.normal(size=(48, 80))
C, loads = tiled_matmul(A, B, 16)
assert np.allclose(C, A @ B), "The tiled product must equal A @ B"
assert loads == 64 * 48 * 5 + 48 * 80 * 4, f"A is read once per column of tiles (5) and B once per row of tiles (4). Got {loads}"
assert loads == expected_loads(64, 80, 48, 16), "The formula should match the count"

A2, B2 = rng.normal(size=(50, 37)), rng.normal(size=(37, 45))
C2, loads2 = tiled_matmul(A2, B2, 16)
assert np.allclose(C2, A2 @ B2), "Edge tiles must be handled: 50, 37 and 45 aren't multiples of 16"
assert loads2 == expected_loads(50, 45, 37, 16), f"Expected {expected_loads(50, 45, 37, 16)}, got {loads2}"
assert tiled_matmul(A, B, 1)[1] == 2 * 64 * 80 * 48, "With 1 × 1 tiles every multiply–add loads two values"

assert abs(intensity(4096, 4096, 4096, 1) - 0.25) < 1e-9, "The naive kernel does 0.25 FLOPs per byte in fp32"
assert abs(intensity(4096, 4096, 4096, 64) - 16) < 1e-9, "64 × 64 tiles give T / 4 = 16 FLOPs per byte"
assert intensity(8, 4096, 4096, 128) < 4, "A skinny product can't reuse B more than M times"

assert waves(64, 108) == 1 and abs(busy(64, 108) - 64 / 108) < 1e-12, "64 tiles fill only 64 of 108 SMs"
assert waves(256, 108) == 3 and abs(busy(256, 108) - 256 / 324) < 1e-12, "256 tiles take 3 waves, the last one partly empty"
assert busy(216, 108) == 1.0, "Two full waves keep every SM busy"
--- hint
Loop over the tiles of `C` with steps of `T`, and inside, over `K` with steps of `T`. NumPy slicing clips at the edges for you, so `A[i:i + T, k:k + T].size` counts exactly what you loaded. The formula is `M·K·ceil(N/T) + K·N·ceil(M/T)`.
:::

:::quiz
Q: In fp32, what is the arithmetic intensity of the naive matrix multiplication kernel, in FLOPs per byte?
= 0.25 ~ 0.001
E: Each multiply–add (2 FLOPs) loads one value of A and one of B: 8 bytes.

Q: Square 64 × 64 tiles in shared memory, fp32. Ignoring the output, what is the arithmetic intensity in FLOPs per byte for large matrices?
= 16 ~ 0.01
E: Each loaded value is used 64 times, giving T/4 = 64/4 = 16.

Q: Why can't the tile size grow without limit?
+ Its sums must fit in registers, and its slices in shared memory
- Larger tiles give wrong answers, because the rounding errors add up over a longer sum
- Tensor cores only accept 8 × 8 tiles
- Bigger tiles need more global memory
E: Real kernels choose tiles for each shape and GPU, often by autotuning. Fewer, bigger tiles can also leave SMs idle.

Q: A product has 120 tiles on a GPU with 108 SMs, one tile per SM at a time. What share of the SM slots is used, as a percentage?
= 55.6 ~ 0.2
E: 120 tiles need 2 waves, or 216 slots, and 120/216 ≈ 55.6%. Twelve tiles leave 96 SMs idle in the second wave.

Q: Why is generating text one token at a time memory-bound, however the matrix multiplication is tiled?
+ Each weight is used only a few times per read
- Tensor cores can't run while the model is generating text
- The weights don't fit in shared memory
- The tokens must be processed in order, so nothing is parallel
E: With few rows in the activation matrix, there's little to reuse a weight for. Batching more sequences together raises M and the reuse, which is why serving systems batch requests.

Q: Why do vocabulary and hidden sizes that are multiples of 64 often run faster?
+ They divide evenly into tiles
- GPUs can only address multiples of 64
- They use less memory than odd sizes do
- They make the softmax more stable
E: Tile quantisation wastes work on partial tiles at the edges.
:::
