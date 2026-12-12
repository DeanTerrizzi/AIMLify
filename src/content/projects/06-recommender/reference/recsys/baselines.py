"""Two baselines every recommender must beat: the most popular items, and items similar to what you watched."""
import numpy as np


def popularity(train):
    """Every user gets the same scores: how many times each item was viewed in training."""
    return np.tile(train.sum(axis=0), (train.shape[0], 1))


def item_knn(train, shrink=10.0):
    """Item-to-item collaborative filtering. Two items are similar when the same users viewed them: the cosine
    similarity of their columns, with `shrink` added to the denominator so that items with few viewers don't look
    alike by chance. An item's score is the sum of its similarities to the items the user viewed."""
    together = train.T @ train
    norms = np.sqrt(np.diag(together))
    similarity = together / (np.outer(norms, norms) + shrink)
    np.fill_diagonal(similarity, 0.0)
    return train @ similarity
