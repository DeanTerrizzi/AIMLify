---
id: targets
title: Smoothed and distilled targets
file: smoothing/targets.py
kind: code
xp: 60
minutes: 35
---
--- prompt
**Label smoothing** (Szegedy and others, 2016) trains against softened targets. Instead of putting all the probability on the true class, it gives each of the $k$ classes $\varepsilon / k$ and the true class the rest, $1 - \varepsilon + \varepsilon / k$. The network can no longer drive its loss to zero by making the true logit ever larger, so it stops growing more and more confident.

**Knowledge distillation** (Hinton and others, 2015) trains a small *student* on a big *teacher*'s predictions, softened by a temperature $T$: $\text{softmax}(z / T)$. The extra information is in the wrong classes. A teacher that thinks a 7 looks a little like a 1 and nothing like a 6 is telling the student something the label alone doesn't.

Write, in `smoothing/targets.py`:

1. **`smooth_labels(y, k, eps)`**: one row per label, as described above. With `eps = 0` the rows are one-hot.
2. **`soft_cross_entropy(logits, targets)`** returns `(loss, grad)`: the mean over the rows of $-\sum_j t_j \log p_j$, where $p = \text{softmax}(z)$, and its gradient with respect to the logits, $(p - t) / n$. Compute $\log p$ as $z - \log \sum_j e^{z_j}$ after shifting by the row maximum, so huge logits stay finite. The given `fit` trains with this function.
3. **`distillation_targets(logits, temperature)`**: $\text{softmax}(z / T)$, stable for huge logits.
4. **`wrong_class_entropy(probs, y)`**: how evenly a row spreads its probability over the **wrong** classes. Set the true class's probability to 0, rescale the rest to sum to 1, and take its entropy $-\sum_j q_j \log q_j$, treating $0 \log 0$ as 0. Divide by $\log(k - 1)$ and average over the rows. A score of 1 means perfectly even: the row gives no hint of which wrong classes look most like the right one. A score of 0 means all of it goes to one class.

Müller and others argued that label smoothing makes a network's wrong-class probabilities nearly even, erasing the very information distillation relies on. Step 3 measures that with `wrong_class_entropy`.
--- starter
"""Training targets: smoothed labels, a teacher's softened predictions, and the loss for soft targets."""
import numpy as np


def smooth_labels(y, k, eps):
    """One row per label, with 1 - eps + eps / k for the true class and eps / k for each of the other classes."""
    # TODO
    raise NotImplementedError('smooth_labels')


def soft_cross_entropy(logits, targets):
    """(the mean cross-entropy between softmax(logits) and the target rows, its gradient with respect to the
    logits). Stable for very large logits."""
    # TODO
    raise NotImplementedError('soft_cross_entropy')


def distillation_targets(logits, temperature):
    """A teacher's softened predictions: softmax(logits / temperature)."""
    # TODO
    raise NotImplementedError('distillation_targets')


def wrong_class_entropy(probs, y):
    """How evenly each row spreads its probability over the wrong classes: the entropy of the wrong-class
    probabilities, rescaled to sum to 1, divided by log(k - 1) and averaged over the rows. 1 means perfectly even:
    the row gives no hint of which wrong classes look most like the right one."""
    # TODO
    raise NotImplementedError('wrong_class_entropy')
--- hint
For `smooth_labels`, start from `np.full((len(y), k), eps / k)` and add `1 - eps` at each row's true class with `T[np.arange(len(y)), y] += 1 - eps`.
--- hint
In `wrong_class_entropy`, copy the probabilities with `np.array(probs, dtype=float)`, set `q[np.arange(len(y)), y] = 0`, divide each row by its sum, and use `np.where(q > 0, q * np.log(q), 0.0)` inside `with np.errstate(divide='ignore', invalid='ignore'):` so the zeros add nothing.
--- tests
import numpy as np

from smoothing.targets import distillation_targets, smooth_labels, soft_cross_entropy, wrong_class_entropy


def test_smooth_labels():
    assert np.allclose(smooth_labels(np.array([0, 2]), 3, 0.3), [[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    assert np.allclose(smooth_labels(np.array([1]), 4, 0.0), [[0, 1, 0, 0]])


def test_soft_cross_entropy():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(5, 4))
    T = smooth_labels(rng.integers(0, 4, 5), 4, 0.2)
    loss, g = soft_cross_entropy(z, T)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    assert abs(loss - np.mean(-(T * np.log(p)).sum(axis=1))) < 1e-12
    num = np.zeros_like(z)
    for i in range(5):
        for j in range(4):
            d = np.zeros_like(z)
            d[i, j] = 1e-6
            num[i, j] = (soft_cross_entropy(z + d, T)[0] - soft_cross_entropy(z - d, T)[0]) / 2e-6
    assert np.allclose(g, num, atol=1e-7), 'the gradient is (softmax(z) - targets) / n'


def test_soft_cross_entropy_is_stable():
    loss, g = soft_cross_entropy(np.array([[1e4, 0.0, -1e4]]), np.array([[0.0, 0.5, 0.5]]))
    assert np.isfinite(loss) and np.all(np.isfinite(g)), 'work with log-probabilities: log p = z - log(sum(exp(z)))'
    assert abs(loss - 1.5e4) < 1e-6


def test_distillation_targets():
    z = np.array([[2.0, 1.0, 0.0]])
    cold, warm = distillation_targets(z, 1.0), distillation_targets(z, 4.0)
    assert np.allclose(cold, np.exp(z) / np.exp(z).sum())
    assert np.isclose(warm.sum(), 1) and warm[0, 0] < cold[0, 0] and warm[0, 2] > cold[0, 2], 'a higher temperature flattens the distribution'
    assert np.all(np.isfinite(distillation_targets(np.array([[3000.0, 0.0]]), 1.0)))


def test_wrong_class_entropy():
    even = np.array([[0.8, 0.1, 0.1], [0.2, 0.4, 0.4]])
    assert abs(wrong_class_entropy(even, np.array([0, 0])) - 1.0) < 1e-12, 'wrong-class probability spread evenly scores 1'
    peaked = np.array([[0.8, 0.2, 0.0]])
    assert abs(wrong_class_entropy(peaked, np.array([0]))) < 1e-12, 'all the wrong-class probability on one class scores 0 (0 log 0 counts as 0)'
    q = np.array([0.5, 0.25, 0.25])
    expected = -(q * np.log(q)).sum() / np.log(3)
    assert abs(wrong_class_entropy(np.array([[0.5, 0.25, 0.125, 0.125]]), np.array([0])) - expected) < 1e-12
