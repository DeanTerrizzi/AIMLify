---
id: split
title: Split by time
file: recsys/split.py
kind: code
xp: 50
minutes: 25
---
--- prompt
Every recommender is judged the same way: hide some of what people did, then see whether the model can find it. How you hide it matters more than any choice of model in this project.

`make_views()` in `recsys/data.py` builds the data: about 65,000 views of 500 films by 2,000 users. It returns a dict whose arrays `user`, `item` and `step` have one entry per view. `step` is the position of the view in that user's history, where 0 is the first film they watched. The rows are in no particular order. Write **`leave_last_out(data, random=False, seed=0)`**:

1. For each user, find their rows and sort them by `step`.
2. Hold out their **last** film for testing and the **one before it** for validation. You'll tune every model on the validation films, then score each tuned model once on the test films.
3. Return `(train, valid, test)`. `train` is `to_matrix(users, items, (n_users, n_items))` built from every view you didn't hold out. `valid` and `test` are integer arrays with one film per user.

With `random=True`, hold out two of the user's views chosen at random instead, with `rng.choice(rows, size=2, replace=False)` where `rng = np.random.default_rng(seed)`. The first is the test film and the second the validation film. Many tutorials split data this way, and it leaks the future: the model trains on films a user watched *after* the one it's asked to predict, when their tastes had already moved on. In step 6 you'll measure how much that flatters every model.
--- starter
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
    # TODO
    raise NotImplementedError('leave_last_out')
--- hint
`np.flatnonzero(data['user'] == u)` gives user `u`'s rows, and `rows[np.argsort(data['step'][rows])]` puts them in viewing order. Then `rows[-1]` is the test row and `rows[-2]` the validation row.
--- hint
Keep a mask `keep = np.ones(len(data['user']), bool)`, set the held-out rows to `False`, and build the matrix from `data['user'][keep]` and `data['item'][keep]`. Create `rng` once, before the loop over users, so that each user gets different random rows.
--- tests
import numpy as np

from recsys import leave_last_out, make_views, to_matrix


def log(histories, n_items=8):
    """A tiny log from {user: [films in viewing order]}, with the rows shuffled."""
    rows = [(u, i, s) for u, films in histories.items() for s, i in enumerate(films)]
    rows = [rows[j] for j in np.random.default_rng(0).permutation(len(rows))]
    user, item, step = (np.array(column) for column in zip(*rows))
    return {'user': user, 'item': item, 'step': step, 'n_users': len(histories), 'n_items': n_items}


def test_holds_out_the_last_two_films():
    train, valid, test = leave_last_out(log({0: [3, 1, 4, 2], 1: [5, 0, 7]}))
    assert test.tolist() == [2, 7], 'the test film is each user\'s last'
    assert valid.tolist() == [4, 0], 'the validation film is the one before it'
    assert train.tolist() == [[0, 1, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0]]


def test_sorts_by_step_not_by_row_order():
    data = log({0: [6, 5, 4, 3, 2, 1]})
    order = np.argsort(-data['step'])  # the rows in reverse viewing order
    data = {**data, 'user': data['user'][order], 'item': data['item'][order], 'step': data['step'][order]}
    train, valid, test = leave_last_out(data)
    assert (test[0], valid[0]) == (1, 2), 'sort each user\'s rows by step'


def test_every_other_view_is_kept_for_training():
    data = make_views(n_users=60, n_items=200, seed=3)
    train, valid, test = leave_last_out(data)
    users = np.arange(60)
    assert train.shape == (60, 200)
    assert train.sum() == len(data['user']) - 2 * 60
    assert not train[users, valid].any() and not train[users, test].any()
    assert (valid != test).all()


def test_random_split_holds_out_two_of_each_users_films():
    data = make_views(n_users=60, n_items=200, seed=3)
    _, _, last = leave_last_out(data)
    train, valid, test = leave_last_out(data, random=True, seed=1)
    viewed = to_matrix(data['user'], data['item'], (60, 200))
    users = np.arange(60)
    assert viewed[users, valid].all() and viewed[users, test].all(), 'hold out films the user watched'
    assert (valid != test).all()
    assert not train[users, valid].any() and not train[users, test].any()
    assert train.sum() == len(data['user']) - 2 * 60
    assert (test == last).mean() < 0.3, 'random test films are rarely the last one'


def test_random_split_is_seeded():
    data = make_views(n_users=60, n_items=200, seed=3)
    a = leave_last_out(data, random=True, seed=1)
    b = leave_last_out(data, random=True, seed=1)
    c = leave_last_out(data, random=True, seed=2)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)), 'the same seed gives the same split'
    assert not np.array_equal(a[2], c[2]), 'a different seed gives a different split'
