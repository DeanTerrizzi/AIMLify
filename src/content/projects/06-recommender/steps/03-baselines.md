---
id: baselines
title: Beat the obvious
file: recsys/baselines.py
kind: code
xp: 50
minutes: 25
---
--- prompt
Before any clever model, write the two baselines it has to beat. Each returns a score for every user and film: a matrix the shape of `train`.

1. **`popularity(train)`**: every user gets the same scores, the number of times each film was watched in training. It's surprisingly hard to beat on accuracy, and it recommends the same films to everyone.
2. **`item_knn(train, shrink=10.0)`**: item-to-item collaborative filtering, the idea behind "customers who bought this also bought" (Linden and others, 2003). Two films are similar when the same people watched them. Measure that with the cosine of their columns, shrunk towards zero for films with few viewers:
$$s_{ij} = \frac{c_{ij}}{\sqrt{c_{ii}\,c_{jj}} + \lambda}$$
Here $c_{ij}$ counts the users who watched both films, so $C = X^\top X$ for the training matrix $X$, and $\lambda$ is `shrink`. Set $s_{ii} = 0$ so that no film counts as its own neighbour. Then score each film by adding up its similarities to everything the user watched: the scores are $XS$.

Without shrinkage, two obscure films that one person happened to watch look identical, with a cosine of 1. Shrinkage trusts a similarity only when many people back it up.
--- starter
"""Two baselines every recommender must beat: the most popular items, and items similar to what you watched."""
import numpy as np


def popularity(train):
    """Every user gets the same scores: how many times each item was viewed in training."""
    # TODO
    raise NotImplementedError('popularity')


def item_knn(train, shrink=10.0):
    """Item-to-item collaborative filtering. Two items are similar when the same users viewed them: the cosine
    similarity of their columns, with `shrink` added to the denominator so that items with few viewers don't look
    alike by chance. An item's score is the sum of its similarities to the items the user viewed."""
    # TODO
    raise NotImplementedError('item_knn')
--- hint
`train.sum(axis=0)` counts each film's viewers, and `np.tile(counts, (train.shape[0], 1))` repeats that row for every user.
--- hint
`C = train.T @ train` counts co-viewers, and its diagonal holds each film's viewers. With `norms = np.sqrt(np.diag(C))`, `np.outer(norms, norms)` gives every $\sqrt{c_{ii}c_{jj}}$ at once. Zero the diagonal with `np.fill_diagonal(S, 0.0)`, then return `train @ S`.
--- tests
import numpy as np
import pytest

from recsys import item_knn, leave_last_out, make_views, popularity, ranks, recall_at

X = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 0]], float)


def test_popularity_counts_views_for_everyone():
    assert popularity(X).tolist() == [[4, 3, 3, 2]] * 5


def test_item_knn_by_hand():
    # viewers per film: 4, 3, 3 and 2. Films 0 and 1 share three viewers, 0 and 2 share two, the rest share one.
    s01, s02, s03 = 3 / (np.sqrt(4 * 3) + 10), 2 / (np.sqrt(4 * 3) + 10), 1 / (np.sqrt(4 * 2) + 10)
    s12, s13 = 1 / (np.sqrt(3 * 3) + 10), 1 / (np.sqrt(3 * 2) + 10)
    scores = item_knn(X)
    assert scores.shape == X.shape
    assert scores[0] == pytest.approx([s01, s01, s02 + s12, s03 + s13]), 'user 0 watched films 0 and 1'


def test_a_film_is_not_its_own_neighbour():
    assert np.allclose(item_knn(np.eye(3)), 0), 'each user watched one film, which shares no viewers with any other'


def test_shrinkage_discounts_films_with_few_viewers():
    views = np.zeros((51, 4))
    views[0, [0, 1]] = 1  # one person watched the two obscure films
    views[1:, [2, 3]] = 1  # fifty people watched the two popular ones
    raw = item_knn(views, shrink=0.0)
    assert raw[0, 1] == pytest.approx(1.0) and raw[1, 3] == pytest.approx(1.0), 'without shrinkage both cosines are 1'
    shrunk = item_knn(views)
    assert shrunk[0, 1] == pytest.approx(1 / 11) and shrunk[1, 3] == pytest.approx(50 / 60)


def test_item_knn_beats_popularity():
    data = make_views(n_users=600, n_items=200, seed=4)
    train, valid, test = leave_last_out(data)
    seen = train.copy()
    seen[np.arange(600), valid] = 1
    pop = recall_at(ranks(popularity(train), seen, test), 10)
    knn = recall_at(ranks(item_knn(train), seen, test), 10)
    assert knn > pop + 0.03, f'item-kNN {knn:.3f} vs popularity {pop:.3f}'
