"""A toy model of GPU memory: where data lives, and how much of it moves.

A GPU has a large, slow main memory (HBM, tens of gigabytes) and a small, fast on-chip memory (shared memory and
registers, a few hundred kilobytes per streaming multiprocessor). Arithmetic happens on chip, so every input has to
be loaded from HBM and every result stored back. For attention, those loads and stores take longer than the
arithmetic.

Here a Tensor lives in HBM, and a kernel can't compute on it directly. It loads tiles with Memory.read, which
returns an ordinary NumPy array (now on chip), and stores results with Memory.write. Memory counts every element
moved, so a kernel's traffic is measured rather than assumed.
"""
import numpy as np


class Tensor:
    """An array in HBM. Kernels reach its contents only through Memory.read and Memory.write."""

    def __init__(self, array):
        self._data = np.array(array, dtype=float)

    @property
    def shape(self):
        return self._data.shape

    def __len__(self):
        return len(self._data)

    def numpy(self):
        """A copy of the whole array, for checking results on the host. Kernels must never call this."""
        return self._data.copy()


class Memory:
    """Counts the elements that kernels move between HBM and on-chip memory."""

    def __init__(self):
        self.reads = 0
        self.writes = 0

    @property
    def traffic(self):
        return self.reads + self.writes

    def tensor(self, array):
        """Copy an array from the host into HBM. Not counted: it happens once, before any kernel runs."""
        return Tensor(array)

    def zeros(self, shape):
        """A new tensor of zeros in HBM. Not counted: GPUs clear memory with a fast fill."""
        return Tensor(np.zeros(shape))

    def read(self, tensor, rows=slice(None)):
        """Load tensor[rows] onto the chip: returns a NumPy copy, and counts its elements as reads."""
        tile = tensor._data[rows].copy()
        self.reads += tile.size
        return tile

    def write(self, tensor, rows, tile):
        """Store a tile into tensor[rows] in HBM, and count its elements as writes."""
        tile = np.asarray(tile, dtype=float)
        if tile.shape != tensor._data[rows].shape:
            raise ValueError(f'a tile of shape {tile.shape} written to rows of shape {tensor._data[rows].shape}')
        tensor._data[rows] = tile
        self.writes += tile.size
