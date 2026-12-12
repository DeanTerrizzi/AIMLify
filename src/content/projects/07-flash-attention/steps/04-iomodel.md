---
id: iomodel
title: Model the traffic
file: flash/iomodel.py
kind: code
xp: 60
minutes: 30
---
--- prompt
Counting traffic by running a kernel works for small inputs. To reason about a 32,768-token sequence on an A100 you need formulas. Write four functions:

1. **`working_set(block_q, block_k, d)`**: the elements `flash_forward` holds on chip at once. That's the query tile and its output accumulator ($B_q d$ each), the key and value tiles ($B_k d$ each), the tile of scores ($B_q B_k$), and the running maximum and sum ($B_q$ each).
2. **`choose_block(sram, d, step=16)`**: the largest square tile size, a multiple of `step`, whose working set fits in `sram` elements. Raise `ValueError` if not even `step` fits. Tensor cores multiply tiles of 16, which is why sizes come in multiples of it.
3. **`flash_traffic(s, d, block_q, block_k, causal=False)`**: exactly what `flash_forward` moves, element for element. $Q$ is read once, and $O$ and $L$ are written once: $2sd + s$ in all. $K$ and $V$ are read once per query tile: all $s$ rows each time, or with `causal=True`, every key tile up to the one containing the query tile's last row.
4. **`roofline(flops, elements, gpu, bytes_per_element=2)`**: a kernel's predicted time. It's whichever is longer: the arithmetic at the GPU's peak rate, `gpu['flops']` per second, or the traffic at its memory bandwidth, `gpu['bandwidth']` bytes per second.

Standard attention moves $6s^2 + 4sd$ elements (`standard_traffic`). The forward pass moves about $2s^2 d / B_q$: still proportional to $s^2$, but smaller by a factor of about $3B_q / d$. So bigger tiles mean less traffic, and the size of the on-chip memory sets the limit.
--- starter
"""Memory traffic counted without running anything, and turned into time."""


def standard_traffic(s, d):
    """Elements standard_forward moves for s queries and s keys of width d: six passes over s × s matrices, plus
    reading Q, K and V and writing O."""
    return 6 * s * s + 4 * s * d


def working_set(block_q, block_k, d):
    """Elements flash_forward keeps on chip at once: the query tile and its output accumulator (block_q × d each),
    the key and value tiles (block_k × d each), the tile of scores (block_q × block_k), and the running maximum and
    sum (block_q each)."""
    # TODO
    raise NotImplementedError('working_set')


def choose_block(sram, d, step=16):
    """The largest square tile size, a multiple of `step`, whose working set fits in `sram` elements. Raises
    ValueError if not even `step` fits."""
    # TODO
    raise NotImplementedError('choose_block')


def flash_traffic(s, d, block_q, block_k, causal=False):
    """Elements flash_forward moves, exactly: Q read once, K and V read once per query tile (only up to the
    diagonal, with causal=True), and O and L written once."""
    # TODO
    raise NotImplementedError('flash_traffic')


def roofline(flops, elements, gpu, bytes_per_element=2):
    """Predicted seconds for a kernel that does `flops` operations and moves `elements` values: the arithmetic at
    the GPU's peak rate or the traffic at its memory bandwidth, whichever takes longer."""
    # TODO
    raise NotImplementedError('roofline')
--- hint
`choose_block` can start at `step` and grow by `step` while the next size still fits. For `flash_traffic`, loop over the query tiles as the kernel does, with `rows = min(block_q, s - i)`. With the mask, that tile loads `min(s, ceil((i + rows) / block_k) * block_k)` key rows; in integers, `-(-(i + rows) // block_k) * block_k` rounds up.
--- hint
The traffic is `2 * s * d + s + 2 * d * keys`, where `keys` adds up the key rows loaded for all the query tiles. The roofline is `max(flops / gpu['flops'], elements * bytes_per_element / gpu['bandwidth'])`.
--- tests
import numpy as np
import pytest

from flash import Memory, choose_block, flash_forward, flash_traffic, roofline, standard_traffic, working_set


def test_working_set_by_hand():
    # query tile and accumulator 2 x 16 x 8, key and value tiles 2 x 32 x 8, scores 16 x 32, maximum and sum 2 x 16
    assert working_set(16, 32, 8) == 256 + 512 + 512 + 32


def test_choose_block_takes_the_largest_tile_that_fits():
    assert choose_block(32 * 1024, 64) == 80, "a T4's 64 KB of shared memory holds 32,768 fp16 elements"
    assert choose_block(82 * 1024, 64) == 176, "an A100's 164 KB"
    for sram, d in [(32 * 1024, 64), (82 * 1024, 64), (5000, 16)]:
        block = choose_block(sram, d)
        assert block % 16 == 0 and working_set(block, block, d) <= sram < working_set(block + 16, block + 16, d)
    with pytest.raises(ValueError):
        choose_block(1000, 64)


@pytest.mark.parametrize('s, block_q, block_k, causal', [(48, 16, 12, False), (50, 16, 16, True), (61, 7, 13, True), (64, 64, 64, False)])
def test_model_counts_exactly_what_the_kernel_moves(s, block_q, block_k, causal):
    rng = np.random.default_rng(0)
    mem = Memory()
    flash_forward(*(mem.tensor(rng.normal(size=(s, 8))) for _ in range(3)), mem, block_q, block_k, causal)
    assert flash_traffic(s, 8, block_q, block_k, causal) == mem.traffic


def test_roofline_takes_the_slower_of_compute_and_memory():
    gpu = {'flops': 100e12, 'bandwidth': 1e12}
    assert roofline(1e12, 1e6, gpu) == pytest.approx(0.01), 'compute-bound: 1e12 operations at 1e14 a second'
    assert roofline(1e9, 1e9, gpu) == pytest.approx(2e-3), 'memory-bound: 2e9 bytes at 1e12 bytes a second'
    assert roofline(1e9, 1e9, gpu, bytes_per_element=4) == pytest.approx(4e-3)


def test_bigger_tiles_move_less():
    traffic = [flash_traffic(4096, 64, b, b) for b in (16, 32, 64, 128, 256)]
    assert all(b < a for a, b in zip(traffic, traffic[1:]))
    assert standard_traffic(4096, 64) / flash_traffic(4096, 64, 128, 128) == pytest.approx(3 * 128 / 64, rel=0.1)
