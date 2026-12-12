---
id: metrics
title: Measure the ranking
file: recsys/metrics.py
kind: code
xp: 60
minutes: 30
---
--- prompt
A model's output is a score for every user and film. What matters is where each user's held-out film lands when the films they haven't seen are sorted by score. Write three functions:

1. **`ranks(scores, seen, targets)`**. For each user, count the films they haven't seen that score **higher** than their target, plus **half** the films that **tie** with it, so 0 means the top of the list. Films where `seen` is 1 don't count. The half for ties matters: a model that gives every film the same score must land in the middle of the list, not at the top.
2. **`ndcg_at(r, k)`**: normalised discounted cumulative gain. With one held-out film per user, each user scores
$$\frac{1}{\log_2(r + 2)}$$
when their rank $r$ is below $k$, and 0 otherwise. Return the average. Unlike recall@k, it cares whether the film came first or tenth.
3. **`sampled_ranks(scores, seen, targets, negatives=100, seed=0)`**: the shortcut many papers take, because ranking every item is slow when there are millions of them. For each user, draw `negatives` films they haven't seen, never the target itself, with `rng.choice(pool, size=negatives, replace=False)`. Rank the target against only those, again counting half the ties.

`recall_at`, `top_k`, `coverage` and `popular_share` are already written. Read them, because you'll report all of them.

Before you run the tests, predict: if a model's scores were pure noise, what would recall@10 be when it ranks all 500 films? What would its sampled hit rate@10 be?
--- starter
"""Ranking metrics for recommenders: where the held-out item lands, and what the lists look like."""
import numpy as np


def ranks(scores, seen, targets):
    """Each user's rank for their held-out item among the items they haven't seen: the number of unseen items that
    score higher, plus half the number that tie (0 is the top). `seen` is a 0/1 matrix of items to exclude."""
    # TODO
    raise NotImplementedError('ranks')


def recall_at(r, k):
    """Recall@k with one held-out item per user: the share of users whose item ranks in the top k."""
    return float(np.mean(np.asarray(r) < k))


def ndcg_at(r, k):
    """NDCG@k with one held-out item: 1 / log2(rank + 2) when the item is in the top k, 0 otherwise, averaged."""
    # TODO
    raise NotImplementedError('ndcg_at')


def top_k(scores, seen, k):
    """Each user's k best unseen items, best first, as an array of shape (users, k)."""
    masked = np.where(seen > 0, -np.inf, scores)
    best = np.argpartition(-masked, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(masked, best, axis=1), axis=1, kind='stable')
    return np.take_along_axis(best, order, axis=1)


def coverage(top, n_items):
    """The share of the catalogue that appears in anyone's list."""
    return len(np.unique(top)) / n_items


def popular_share(top, train, head=50):
    """The share of all recommendations that go to the `head` most-viewed items in training."""
    popular = np.argsort(-train.sum(axis=0), kind='stable')[:head]
    return float(np.isin(top, popular).mean())


def sampled_ranks(scores, seen, targets, negatives=100, seed=0):
    """The shortcut many papers take: rank each user's held-out item against only `negatives` unseen items drawn at
    random (never the target), counting higher scores plus half the ties."""
    # TODO
    raise NotImplementedError('sampled_ranks')
--- hint
In `ranks`, hide the seen films with `masked = np.where(seen > 0, -np.inf, scores)`. Each user's target score is `scores[np.arange(len(targets)), targets][:, None]`, a column you can compare with every row of `masked`. The target ties with itself, so subtract 1 from the number of ties.
--- hint
In `sampled_ranks`, create `rng = np.random.default_rng(seed)` once and loop over users. The pool is `np.flatnonzero(seen[u] == 0)` without the target. As for the prediction: with noise for scores, a film lands in the top 10 of 500 about 2% of the time, but in the top 10 of 101 about 10% of the time.
--- tests
import numpy as np
import pytest

from recsys import ndcg_at, ranks, recall_at, sampled_ranks


def test_ranks_count_higher_scores_and_half_the_ties():
    scores = np.array([[0.9, 0.5, 0.5, 0.1, 0.7]])
    assert ranks(scores, np.zeros((1, 5)), np.array([1])).tolist() == [2.5], '0.9 and 0.7 score higher, and one film ties'
    seen = np.array([[1, 0, 0, 0, 0]])
    assert ranks(scores, seen, np.array([1])).tolist() == [1.5], 'the film scoring 0.9 was seen, so it doesn\'t count'
    assert ranks(scores, seen, np.array([3])).tolist() == [3.0]


def test_a_model_that_cannot_decide_lands_in_the_middle():
    r = ranks(np.zeros((3, 11)), np.zeros((3, 11)), np.array([0, 5, 10]))
    assert r.tolist() == [5.0, 5.0, 5.0], 'ten ties count as five'
    assert recall_at(r, 5) == 0.0


def test_ndcg_rewards_the_top_of_the_list():
    assert ndcg_at([0, 0], 10) == pytest.approx(1.0)
    expected = (1 / np.log2(3) + 1 / np.log2(5) + 1 / np.log2(11) + 0) / 4
    assert ndcg_at([1, 3, 9, 10], 10) == pytest.approx(expected), 'rank 10 is outside the top 10'


def test_sampled_ranks_draw_only_unseen_films_other_than_the_target():
    scores = np.tile(np.arange(150.0), (4, 1))
    seen = np.zeros((4, 150))
    seen[:, 100:] = 1  # the 50 best films were seen
    targets = np.array([0, 99, 50, 25])
    r = sampled_ranks(scores, seen, targets, negatives=99)
    # the pool is exactly the 99 other unseen films, so the sample is the whole pool
    assert r.tolist() == ranks(scores, seen, targets).tolist() == [99, 0, 49, 74]
    flat = sampled_ranks(np.zeros((2, 150)), np.zeros((2, 150)), np.array([3, 7]))
    assert flat.tolist() == [50.0, 50.0], '100 ties count as 50'


def test_sampled_hit_rates_flatter_noise():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(1000, 500))
    seen = np.zeros((1000, 500))
    targets = rng.integers(500, size=1000)
    full = recall_at(ranks(scores, seen, targets), 10)
    sampled = sampled_ranks(scores, seen, targets, seed=1)
    assert full < 0.05, 'noise finds the film in the top 10 of 500 about 2% of the time'
    assert 0.06 < recall_at(sampled, 10) < 0.15, 'but in the top 10 of 101 about 10% of the time'
    assert np.array_equal(sampled, sampled_ranks(scores, seen, targets, seed=1)), 'use the seed'
