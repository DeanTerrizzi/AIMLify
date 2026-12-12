"""Turning a log of views into a training matrix and held-out items, without letting the future leak into training."""
import numpy as np


def to_matrix(users, items, shape):
    """A float array of the given shape, 1 wherever a user viewed an item and 0 elsewhere."""
    matrix = np.zeros(shape)
    matrix[users, items] = 1.0
    return matrix


def leave_last_out(data, random=False, seed=0):
    """Hold out each user's last view for testing and the one before it for validation, and train on the rest.
    Returns (train, valid, test): the training matrix, and each user's validation and test item.

    With random=True, hold out two views chosen at random instead (the first for testing, the second for
    validation), which is how a careless split leaks the future into training."""
    rng = np.random.default_rng(seed)
    n_users = data['n_users']
    valid, test = np.zeros(n_users, int), np.zeros(n_users, int)
    keep = np.ones(len(data['user']), bool)
    for u in range(n_users):
        rows = np.flatnonzero(data['user'] == u)
        rows = rows[np.argsort(data['step'][rows])]
        held = rng.choice(rows, size=2, replace=False) if random else rows[[-1, -2]]
        test[u], valid[u] = data['item'][held]
        keep[held] = False
    train = to_matrix(data['user'][keep], data['item'][keep], (n_users, data['n_items']))
    return train, valid, test
