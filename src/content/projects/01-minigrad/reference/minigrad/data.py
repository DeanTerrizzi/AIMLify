"""Data plumbing: honest splits and shuffled mini-batches."""
import numpy as np


def train_test_split(X, y, test_size=0.2, seed=0):
    """Shuffle, then split into (X_train, X_test, y_train, y_test). The test set gets ceil(n * test_size) rows."""
    X, y = np.asarray(X), np.asarray(y)
    n = len(X)
    if len(y) != n:
        raise ValueError(f'X has {n} rows but y has {len(y)}')
    n_test = int(np.ceil(n * test_size))
    if not 0 < n_test < n:
        raise ValueError(f'test_size={test_size} leaves no data on one side of the split')
    order = np.random.default_rng(seed).permutation(n)
    test, train = order[:n_test], order[n_test:]
    return X[train], X[test], y[train], y[test]


class DataLoader:
    """Iterate over (X_batch, y_batch) pairs. With shuffle=True every epoch sees a new order (reproducible from seed)."""

    def __init__(self, X, y, batch_size=32, shuffle=True, seed=0, drop_last=False):
        self.X, self.y = np.asarray(X), np.asarray(y)
        if len(self.X) != len(self.y):
            raise ValueError(f'X has {len(self.X)} rows but y has {len(self.y)}')
        if batch_size < 1:
            raise ValueError('batch_size must be at least 1')
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        n = len(self.X)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        n = len(self.X)
        order = self.rng.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            batch = order[start : start + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                break
            yield self.X[batch], self.y[batch]
