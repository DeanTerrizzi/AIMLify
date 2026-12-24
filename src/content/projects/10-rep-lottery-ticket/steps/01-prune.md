---
id: prune
title: Prune by magnitude
file: ticket/prune.py
kind: code
xp: 60
minutes: 30
---
--- prompt
A **mask** is an array with the same shape as a weight matrix, holding 1 for every weight that's kept and 0 for every weight that's pruned. Pruning by **magnitude** removes the weights closest to zero, on the theory that they matter least. In small networks like yours, the paper prunes each layer separately, and it prunes the output layer, which has far fewer weights, at half the rate of the others.

Write four functions in `ticket/prune.py`:

1. **`prune_layer(W, mask, rate)`** returns a **new** mask with a fraction `rate` of the *surviving* weights removed, the ones with the smallest $|w|$:
   - remove `round(rate * survivors)` weights, where `survivors` is the number of ones in `mask`;
   - weights that are already pruned stay pruned, and they don't count, even if they hold large values;
   - when two weights tie, remove the earlier one (a stable sort does that for you);
   - don't change the mask you were given.
2. **`prune(weights, masks, rates)`** applies `prune_layer` to every layer, each with its own rate, and returns the list of new masks.
3. **`keep_largest(W, keep)`** returns a mask that keeps exactly the `keep` weights with the largest $|w|$. You'll need it for the one-shot control in step 3.
4. **`remaining(masks)`** returns the fraction of all the weights that are still unpruned, counted across every layer together. It isn't the average of the layers' fractions: a big layer counts for more.

Each round removes a fraction of what *survived* the last one, so pruning compounds: after $k$ rounds at rate $p$, a layer keeps $(1-p)^k$ of its weights. Five rounds at 50% leave about 3%.
--- starter
"""Magnitude pruning. A mask holds a 1 for every weight that's kept and a 0 for every weight that's pruned,
with one mask per weight matrix."""
import numpy as np


def prune_layer(W, mask, rate):
    """A new mask with a fraction `rate` of the surviving weights removed: the ones with the smallest |W|.

    round(rate * survivors) weights go, and ties go to the earlier position. Weights that are already pruned stay
    pruned and don't count, whatever their values. The mask passed in is not changed."""
    # TODO
    raise NotImplementedError('prune_layer')


def prune(weights, masks, rates):
    """prune_layer for every layer, each with its own rate."""
    # TODO
    raise NotImplementedError('prune')


def keep_largest(W, keep):
    """A mask that keeps exactly the `keep` weights of W with the largest |W| (ties go to the earlier position)."""
    # TODO
    raise NotImplementedError('keep_largest')


def remaining(masks):
    """The fraction of all the weights, counted across every layer together, that are still unpruned."""
    # TODO
    raise NotImplementedError('remaining')
--- hint
Get the positions of the survivors with `alive = np.flatnonzero(mask)`, which indexes the flattened array. Sort them by magnitude with `alive[np.argsort(np.abs(W.ravel()[alive]), kind='stable')]`: the first `k` of that list are the ones to prune.
--- hint
Make the new mask with `new = np.array(mask, dtype=float).ravel()` (`np.array` makes a copy), set the pruned positions to 0, and return `new.reshape(np.shape(mask))`. For `keep_largest`, sort `-np.abs(W.ravel())` the same way and set the first `keep` positions of a mask of zeros to 1.
--- tests
import numpy as np

from ticket.prune import keep_largest, prune, prune_layer, remaining


def test_prunes_the_smallest_survivors():
    W = np.array([[0.5, -0.1, 0.3], [-0.9, 0.05, 0.2]])
    m = np.ones_like(W)
    new = prune_layer(W, m, 0.5)
    assert np.array_equal(new, [[1, 0, 1], [1, 0, 0]]), 'half of 6 is 3: remove the weights with |w| = 0.05, 0.1 and 0.2'
    assert np.array_equal(m, np.ones_like(W)), 'return a new mask and leave the one you were given alone'


def test_already_pruned_weights_do_not_count():
    W = np.array([0.01, 5.0, 0.4, -0.3, 0.2, 0.6])
    m = np.array([0, 0, 1, 1, 1, 1.0])
    new = prune_layer(W, m, 0.5)
    assert np.array_equal(new, [0, 0, 1, 0, 0, 1]), 'prune half of the 4 survivors (|w| = 0.2 and 0.3); the pruned 5.0 stays pruned'
    assert np.array_equal(prune_layer(W, m, 0.0), m)


def test_every_layer_and_every_round():
    rng = np.random.default_rng(0)
    Ws = [rng.normal(size=(10, 10)), rng.normal(size=(10, 4))]
    ms = [np.ones((10, 10)), np.ones((10, 4))]
    first = prune(Ws, ms, [0.2, 0.5])
    assert [int(m.sum()) for m in first] == [80, 20], '20% of 100 weights and 50% of 40'
    second = prune(Ws, first, [0.2, 0.5])
    assert [int(m.sum()) for m in second] == [64, 10], 'each round removes a fraction of the survivors: 80 -> 64 and 20 -> 10'
    kept = np.abs(Ws[0])[second[0] == 1]
    gone = np.abs(Ws[0])[(first[0] == 1) & (second[0] == 0)]
    assert kept.min() > gone.max(), 'the second round removes the smallest of the survivors'


def test_keep_largest():
    W = np.array([[0.5, -0.1], [-0.9, 0.05]])
    assert np.array_equal(keep_largest(W, 2), [[1, 0], [1, 0]])
    assert keep_largest(W, 0).sum() == 0 and keep_largest(W, 4).sum() == 4
    big = np.random.default_rng(1).normal(size=(20, 30))
    m = keep_largest(big, 50)
    assert m.shape == big.shape and m.sum() == 50 and np.abs(big)[m == 1].min() > np.abs(big)[m == 0].max()


def test_remaining_counts_every_weight():
    masks = [np.ones((4, 5)), np.array([[1, 0], [0, 0.0]])]
    assert abs(remaining(masks) - 21 / 24) < 1e-12, 'count weights across all layers together, not the average of the layer fractions'
    assert remaining([np.zeros((3, 3))]) == 0.0
