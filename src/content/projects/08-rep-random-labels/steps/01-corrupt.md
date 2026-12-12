---
id: corrupt
title: Destroy the signal
file: memorise/corrupt.py
xp: 50
minutes: 30
---
--- prompt
Zhang and others (2017) asked a blunt question: if you break the link between images and labels, can a network still learn the training set? If it can, then fitting the training data says nothing about whether a network has learned anything real, and the usual explanations of why networks generalise need rethinking.

You'll destroy the signal in four ways. Write:

1. **`corrupt_labels(y, fraction, n_classes=10, seed=0)`**: a copy of `y` in which each label, independently with probability `fraction`, is replaced by a class drawn uniformly at random. The new class may happen to equal the old one, as in the paper, so with `fraction=1` about one label in ten survives by chance. Don't modify `y`.
2. **`shuffle_pixels(X, seed=0)`**: one random permutation of the 64 pixel positions, applied to **every** image.
3. **`random_pixels(X, seed=0)`**: a **different** random permutation for each image.
4. **`gaussian_inputs(X, seed=0)`**: pure noise with the same shape as `X`, drawn from a normal distribution with the overall mean and standard deviation of `X`.

Use `np.random.default_rng(seed)` in each function, so every corruption can be reproduced exactly.

Think ahead: a fixed shuffle keeps all the information in an image, just in a different order. A random permutation per image keeps each image's pixel *values* but scrambles their positions, destroying almost all of the signal. Which of these should a fully connected network care about?
--- starter
"""Ways to destroy the link between inputs and labels: corrupt the labels, or replace the inputs."""
import numpy as np


def corrupt_labels(y, fraction, n_classes=10, seed=0):
    """A copy of y where each label, independently with probability `fraction`, is replaced by a class drawn
    uniformly at random (which may happen to be the original class)."""
    # TODO
    raise NotImplementedError('corrupt_labels')


def shuffle_pixels(X, seed=0):
    """The same random permutation of the pixels, applied to every image."""
    # TODO
    raise NotImplementedError('shuffle_pixels')


def random_pixels(X, seed=0):
    """A different random permutation of the pixels for each image."""
    # TODO
    raise NotImplementedError('random_pixels')


def gaussian_inputs(X, seed=0):
    """Pure noise with the same shape as X, drawn from a normal distribution with X's overall mean and standard deviation."""
    # TODO
    raise NotImplementedError('gaussian_inputs')
--- hint
For `corrupt_labels`: `replace = rng.random(len(y)) < fraction` picks the labels to replace, and `rng.integers(0, n_classes, replace.sum())` draws their new classes. Start from `np.array(y, copy=True)`.
--- hint
A fixed shuffle is `X[:, perm]` with `perm = rng.permutation(X.shape[1])`. For a different permutation per row, sort a matrix of random numbers along each row: `order = np.argsort(rng.random(X.shape), axis=1)`, then `np.take_along_axis(X, order, axis=1)`.
--- tests
import numpy as np

from memorise.corrupt import corrupt_labels, gaussian_inputs, random_pixels, shuffle_pixels

rng = np.random.default_rng(0)
Y = rng.integers(0, 10, 20000)
X = rng.random((300, 64))


def test_corrupt_labels_replaces_the_right_share():
    assert np.array_equal(corrupt_labels(Y, 0.0), Y), 'a fraction of 0 changes nothing'
    changed = np.mean(corrupt_labels(Y, 0.5, seed=1) != Y)
    assert abs(changed - 0.45) < 0.02, 'half the labels are redrawn, and a tenth of those land on the original class: about 45% change'
    kept = np.mean(corrupt_labels(Y, 1.0, seed=2) == Y)
    assert abs(kept - 0.1) < 0.01, 'with fraction 1, about one label in ten survives by chance'


def test_corrupt_labels_is_reproducible_and_leaves_its_input_alone():
    before = Y.copy()
    a, b = corrupt_labels(Y, 0.3, seed=5), corrupt_labels(Y, 0.3, seed=5)
    assert np.array_equal(a, b) and not np.array_equal(a, corrupt_labels(Y, 0.3, seed=6))
    assert np.array_equal(Y, before), "don't modify the labels you were given"
    assert a.min() >= 0 and a.max() <= 9


def test_shuffle_pixels_uses_one_permutation():
    S = shuffle_pixels(X, seed=3)
    assert S.shape == X.shape and not np.allclose(S, X)
    perm = [int(np.where(np.all(np.isclose(X, S[:, [j]]), axis=0))[0][0]) for j in range(64)]
    assert np.allclose(X[:, perm], S), 'every image must be rearranged in the same way'


def test_random_pixels_permutes_each_image_separately():
    R = random_pixels(X, seed=4)
    assert np.allclose(np.sort(R, axis=1), np.sort(X, axis=1)), 'each image keeps its own pixel values'
    first = [int(np.argmin(np.abs(X[0] - v))) for v in R[0]]
    second = [int(np.argmin(np.abs(X[1] - v))) for v in R[1]]
    assert first != second, 'different images get different permutations'
    assert np.allclose(random_pixels(X, seed=4), R)


def test_gaussian_inputs_match_the_overall_statistics():
    G = gaussian_inputs(X, seed=0)
    assert G.shape == X.shape
    assert abs(G.mean() - X.mean()) < 0.01 and abs(G.std() - X.std()) < 0.01
    assert np.allclose(gaussian_inputs(X, seed=0), G)
