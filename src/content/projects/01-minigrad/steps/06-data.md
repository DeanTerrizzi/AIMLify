---
id: data
title: Splits and batches
file: minigrad/data.py
xp: 40
minutes: 30
---
--- prompt
Models are only as honest as their data pipeline. Two small tools do most of the work.

**`train_test_split(X, y, test_size=0.2, seed=0)`** shuffles the rows with `np.random.default_rng(seed)`, then puts `ceil(n · test_size)` of them in the test set and the rest in training. It returns `X_train, X_test, y_train, y_test`, the same order as scikit-learn. Rows must stay aligned: `X[i]` and `y[i]` always travel together. Raise a `ValueError` if `X` and `y` have different lengths, or if a side of the split would be empty. The same seed must always give the same split, so your test-set numbers can be reproduced.

**`DataLoader(X, y, batch_size=32, shuffle=True, seed=0, drop_last=False)`** is iterable: each pass yields `(X_batch, y_batch)` pairs covering every example exactly once.

- With `shuffle=True`, **each epoch gets a new order**, drawn from one random generator created in `__init__`. Seeing the batches in the same order every epoch slows training and can bias it.
- `drop_last=True` skips a final batch that would be smaller than `batch_size`, which training on GPUs often wants.
- `len(loader)` is the number of batches per epoch.

Why reproducibility matters: when someone asks how you got 97%, you want to rerun your code and get 97% again. Seeds make that possible.

--- starter
"""Data plumbing: honest splits and shuffled mini-batches."""
import numpy as np


def train_test_split(X, y, test_size=0.2, seed=0):
    """Shuffle, then split into (X_train, X_test, y_train, y_test). The test set gets ceil(n * test_size) rows."""
    X, y = np.asarray(X), np.asarray(y)
    # TODO
    raise NotImplementedError('train_test_split')


class DataLoader:
    """Iterate over (X_batch, y_batch) pairs. With shuffle=True every epoch sees a new order (reproducible from seed)."""

    def __init__(self, X, y, batch_size=32, shuffle=True, seed=0, drop_last=False):
        # TODO: store the arrays and settings, check the lengths match, create the random generator once
        raise NotImplementedError('DataLoader')

    def __len__(self):
        # TODO: number of batches per epoch
        raise NotImplementedError('DataLoader.__len__')

    def __iter__(self):
        # TODO: yield (X_batch, y_batch) pairs
        raise NotImplementedError('DataLoader.__iter__')

--- hint
For the split: `order = np.random.default_rng(seed).permutation(n)`, `n_test = int(np.ceil(n * test_size))`. The first `n_test` indices are the test set and the rest are training. Index `X` and `y` with the same index arrays to keep rows aligned.

--- hint
Create `self.rng = np.random.default_rng(seed)` once, in `__init__`. In `__iter__`, draw `order = self.rng.permutation(n)` (or `np.arange(n)` without shuffling) and yield slices of it, `order[start:start + batch_size]`. Because the generator moves on, the next epoch gets a fresh order, and a fresh loader with the same seed repeats the same sequence.

--- hint
`__len__` is `n // batch_size` with `drop_last`, otherwise `ceil(n / batch_size)` (try `-(-n // batch_size)`). Make `__iter__` a generator: write `yield` inside it.

--- tests
import numpy as np
import pytest

from minigrad.data import DataLoader, train_test_split

X = np.arange(20.0).reshape(10, 2)
y = np.arange(10)


def test_split_sizes_alignment_and_coverage():
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, seed=0)
    assert len(X_test) == 3 and len(X_train) == 7, 'the test set gets ceil(10 * 0.25) = 3 rows'
    assert sorted(np.concatenate([y_train, y_test]).tolist()) == list(range(10))
    assert np.all(X_train[:, 0] == 2 * y_train) and np.all(X_test[:, 0] == 2 * y_test), 'X and y rows must stay together'


def test_split_is_reproducible_and_shuffled():
    a = train_test_split(X, y, test_size=0.3, seed=1)
    b = train_test_split(X, y, test_size=0.3, seed=1)
    c = train_test_split(X, y, test_size=0.3, seed=2)
    assert all(np.array_equal(p, q) for p, q in zip(a, b)), 'the same seed must give the same split'
    assert not all(np.array_equal(p, q) for p, q in zip(a, c))
    assert sorted(a[3].tolist()) != [0, 1, 2] or sorted(c[3].tolist()) != [0, 1, 2], 'rows should be shuffled before splitting'


def test_split_rejects_bad_input():
    with pytest.raises(ValueError):
        train_test_split(np.zeros((5, 2)), np.zeros(4))
    with pytest.raises(ValueError):
        train_test_split(np.zeros((5, 2)), np.zeros(5), test_size=0.0)
    with pytest.raises(ValueError):
        train_test_split(np.zeros((5, 2)), np.zeros(5), test_size=1.0)


def test_batches_cover_every_example_once():
    loader = DataLoader(X, y, batch_size=4, shuffle=True, seed=0)
    assert len(loader) == 3
    batches = list(loader)
    assert [len(b[1]) for b in batches] == [4, 4, 2]
    assert sorted(np.concatenate([b[1] for b in batches]).tolist()) == list(range(10))
    assert all(np.all(xb[:, 0] == 2 * yb) for xb, yb in batches)


def test_each_epoch_reshuffles_reproducibly():
    loader = DataLoader(X, y, batch_size=10, seed=3)
    first, second = next(iter(loader))[1], next(iter(loader))[1]
    assert not np.array_equal(first, second), 'every epoch should get a new order'
    again = DataLoader(X, y, batch_size=10, seed=3)
    assert np.array_equal(next(iter(again))[1], first), 'a new loader with the same seed should repeat the same orders'


def test_no_shuffle_and_drop_last():
    loader = DataLoader(X, y, batch_size=4, shuffle=False, drop_last=True)
    assert len(loader) == 2
    assert [b[1].tolist() for b in loader] == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_loader_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        DataLoader(np.zeros((5, 2)), np.zeros(4))
