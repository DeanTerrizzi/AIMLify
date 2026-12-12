"""Ranking metrics for recommenders: where the held-out item lands, and what the lists look like."""
import numpy as np


def ranks(scores, seen, targets):
    """Each user's rank for their held-out item among the items they haven't seen: the number of unseen items that
    score higher, plus half the number that tie (0 is the top). `seen` is a 0/1 matrix of items to exclude."""
    rows = np.arange(len(targets))
    masked = np.where(seen > 0, -np.inf, scores)
    target = scores[rows, targets][:, None]
    higher = (masked > target).sum(axis=1)
    ties = (masked == target).sum(axis=1) - 1
    return higher + ties / 2


def recall_at(r, k):
    """Recall@k with one held-out item per user: the share of users whose item ranks in the top k."""
    return float(np.mean(np.asarray(r) < k))


def ndcg_at(r, k):
    """NDCG@k with one held-out item: 1 / log2(rank + 2) when the item is in the top k, 0 otherwise, averaged."""
    r = np.asarray(r, dtype=float)
    return float(np.mean(np.where(r < k, 1 / np.log2(r + 2), 0.0)))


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
    rng = np.random.default_rng(seed)
    out = np.zeros(len(targets))
    for u, target in enumerate(targets):
        pool = np.flatnonzero(seen[u] == 0)
        pool = pool[pool != target]
        drawn = scores[u, rng.choice(pool, size=negatives, replace=False)]
        out[u] = (drawn > scores[u, target]).sum() + (drawn == scores[u, target]).sum() / 2
    return out
