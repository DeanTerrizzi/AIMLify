"""Memory traffic counted without running anything, and turned into time."""


def standard_traffic(s, d):
    """Elements standard_forward moves for s queries and s keys of width d: six passes over s × s matrices, plus
    reading Q, K and V and writing O."""
    return 6 * s * s + 4 * s * d


def working_set(block_q, block_k, d):
    """Elements flash_forward keeps on chip at once: the query tile and its output accumulator (block_q × d each),
    the key and value tiles (block_k × d each), the tile of scores (block_q × block_k), and the running maximum and
    sum (block_q each)."""
    return 2 * block_q * d + 2 * block_k * d + block_q * block_k + 2 * block_q


def choose_block(sram, d, step=16):
    """The largest square tile size, a multiple of `step`, whose working set fits in `sram` elements. Raises
    ValueError if not even `step` fits."""
    if working_set(step, step, d) > sram:
        raise ValueError(f'{sram} elements of on-chip memory is too little for d = {d}')
    block = step
    while working_set(block + step, block + step, d) <= sram:
        block += step
    return block


def flash_traffic(s, d, block_q, block_k, causal=False):
    """Elements flash_forward moves, exactly: Q read once, K and V read once per query tile (only up to the
    diagonal, with causal=True), and O and L written once."""
    keys = 0
    for i in range(0, s, block_q):
        rows = min(block_q, s - i)
        keys += min(s, -(-(i + rows) // block_k) * block_k) if causal else s
    return 2 * s * d + s + 2 * d * keys


def roofline(flops, elements, gpu, bytes_per_element=2):
    """Predicted seconds for a kernel that does `flops` operations and moves `elements` values: the arithmetic at
    the GPU's peak rate or the traffic at its memory bandwidth, whichever takes longer."""
    return max(flops / gpu['flops'], elements * bytes_per_element / gpu['bandwidth'])
