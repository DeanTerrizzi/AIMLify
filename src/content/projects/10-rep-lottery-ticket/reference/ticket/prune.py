"""Magnitude pruning. A mask holds a 1 for every weight that's kept and a 0 for every weight that's pruned,
with one mask per weight matrix."""
import numpy as np


def prune_layer(W, mask, rate):
    """A new mask with a fraction `rate` of the surviving weights removed: the ones with the smallest |W|.

    round(rate * survivors) weights go, and ties go to the earlier position. Weights that are already pruned stay
    pruned and don't count, whatever their values. The mask passed in is not changed."""
    alive = np.flatnonzero(mask)
    k = int(round(rate * alive.size))
    order = alive[np.argsort(np.abs(W.ravel()[alive]), kind='stable')]
    new = np.array(mask, dtype=float).ravel()
    new[order[:k]] = 0.0
    return new.reshape(np.shape(mask))


def prune(weights, masks, rates):
    """prune_layer for every layer, each with its own rate."""
    return [prune_layer(W, m, r) for W, m, r in zip(weights, masks, rates)]


def keep_largest(W, keep):
    """A mask that keeps exactly the `keep` weights of W with the largest |W| (ties go to the earlier position)."""
    order = np.argsort(-np.abs(W.ravel()), kind='stable')
    mask = np.zeros(W.size)
    mask[order[:keep]] = 1.0
    return mask.reshape(W.shape)


def remaining(masks):
    """The fraction of all the weights, counted across every layer together, that are still unpruned."""
    return float(sum(m.sum() for m in masks) / sum(m.size for m in masks))
