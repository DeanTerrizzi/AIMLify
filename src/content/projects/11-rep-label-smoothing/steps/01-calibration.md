---
id: calibration
title: Measure calibration
file: smoothing/calibration.py
kind: code
xp: 60
minutes: 35
---
--- prompt
A classifier is **calibrated** if its confidence means what it says: of all the predictions it makes with 80% confidence, about 80% are right. Guo and others (2017) found that modern networks are usually **overconfident**, and that a fix with a single number, **temperature scaling**, repairs most of it.

Write, in `smoothing/calibration.py`:

1. **`softmax(z)`**, row by row, and safe for huge logits: subtract each row's maximum first.
2. **`nll(probs, y)`**: the mean of $-\log p_{i, y_i}$, the negative log-probability of each true class. Count any probability below $10^{-12}$ as $10^{-12}$.
3. **`reliability(probs, y, bins=15)`**. A prediction's **confidence** is its top probability, and it's right if that top class is the label. Split $(0, 1]$ into `bins` equal intervals $(lo, hi]$. For every non-empty interval, lowest first, return a dict with `lo`, `hi`, `count`, and the mean `confidence` and `accuracy` of the predictions in it.
4. **`ece(probs, y, bins=15)`**: the expected calibration error, $\sum_b \frac{n_b}{n} \lvert \text{acc}_b - \text{conf}_b \rvert$ over the bins.
5. **`fit_temperature(logits, y, temperatures=TEMPERATURES)`**: try every temperature $T$ in the grid, and return the one whose $\text{softmax}(z / T)$ has the lowest `nll` (the first, if several tie). $T > 1$ softens an overconfident model, and $T < 1$ sharpens an underconfident one. Dividing every logit by the same $T$ never changes which class is on top, so the accuracy stays the same.

Later you'll fit the temperature on the **validation** set and measure on the test set, so the fix is never tuned on the numbers it's judged by.
--- starter
"""Measuring calibration: when a model says it's 80% sure, is it right 80% of the time?"""
import numpy as np


def softmax(z):
    """Row-wise softmax, safe for very large logits."""
    # TODO
    raise NotImplementedError('softmax')


def nll(probs, y):
    """The mean negative log-probability of the true class. A probability below 1e-12 counts as 1e-12."""
    # TODO
    raise NotImplementedError('nll')


def reliability(probs, y, bins=15):
    """Calibration bin by bin. Split (0, 1] into `bins` equal intervals (lo, hi] by confidence, the top probability
    in each row, and for every non-empty bin return {'lo', 'hi', 'count', 'confidence', 'accuracy'}: its edges,
    how many predictions fall in it, their mean confidence and the fraction of them that are right."""
    # TODO
    raise NotImplementedError('reliability')


def ece(probs, y, bins=15):
    """Expected calibration error: each bin's |accuracy - confidence|, weighted by its share of the predictions."""
    # TODO
    raise NotImplementedError('ece')


TEMPERATURES = np.round(np.arange(0.25, 5.0001, 0.05), 2)


def fit_temperature(logits, y, temperatures=TEMPERATURES):
    """The temperature T from the grid whose softmax(logits / T) has the lowest NLL on these labels (the first,
    if several tie)."""
    # TODO
    raise NotImplementedError('fit_temperature')
--- hint
For `reliability`, compute `conf = probs.max(axis=1)` and `correct = probs.argmax(axis=1) == y` once, make the edges with `np.linspace(0, 1, bins + 1)`, and select each bin with `(conf > lo) & (conf <= hi)`.
--- hint
`ece` can reuse `reliability`: sum `b['count'] / n * abs(b['accuracy'] - b['confidence'])` over its bins. For `fit_temperature`, compute the NLL at every temperature and return `temperatures[np.argmin(losses)]` (`argmin` picks the first of equal values).
--- tests
import numpy as np

from smoothing.calibration import ece, fit_temperature, nll, reliability, softmax


def test_softmax():
    z = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 0.0]])
    p = softmax(z)
    assert np.all(np.isfinite(p)) and np.allclose(p.sum(axis=1), 1), "subtract each row's maximum before exponentiating"
    assert np.allclose(p[0], np.exp([1, 2, 3]) / np.exp([1, 2, 3]).sum())
    assert np.allclose(p[1], [0.5, 0.5, 0.0])
    assert np.allclose(softmax(z + 7.0), p), 'adding the same number to every logit changes nothing'


def test_nll():
    probs = np.array([[0.5, 0.5], [0.9, 0.1], [1.0, 0.0]])
    assert abs(nll(probs[:2], np.array([0, 1])) - (np.log(2) + np.log(10)) / 2) < 1e-12
    assert abs(nll(probs[2:], np.array([1])) + np.log(1e-12)) < 1e-9, 'a probability of 0 counts as 1e-12, so the loss stays finite'


def test_reliability_and_ece():
    probs = np.array([[0.95, 0.05], [0.95, 0.05], [0.35, 0.65], [0.65, 0.35]])
    y = np.array([0, 1, 1, 0])
    bins = reliability(probs, y, bins=10)
    assert [(round(b['lo'], 1), round(b['hi'], 1), b['count']) for b in bins] == [(0.6, 0.7, 2), (0.9, 1.0, 2)], 'only the non-empty bins, lowest first'
    assert abs(bins[0]['confidence'] - 0.65) < 1e-12 and bins[0]['accuracy'] == 1.0
    assert abs(bins[1]['confidence'] - 0.95) < 1e-12 and bins[1]['accuracy'] == 0.5
    assert abs(ece(probs, y, bins=10) - (0.5 * 0.35 + 0.5 * 0.45)) < 1e-12


def test_a_calibrated_model_has_no_error():
    probs = np.tile([0.8, 0.2], (10, 1))
    y = np.array([0] * 8 + [1] * 2)
    assert ece(probs, y) < 1e-12, 'right 8 times out of 10 at 80% confidence is perfect calibration'


def test_fit_temperature():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, size=(4000, 5))
    p = softmax(z)
    y = (rng.random((4000, 1)) < p.cumsum(axis=1)).argmax(axis=1)
    assert abs(fit_temperature(z, y) - 1.0) <= 0.15, 'labels drawn from the model itself: it is already calibrated'
    assert abs(fit_temperature(3 * z, y) - 3.0) <= 0.4, 'logits three times too large need a temperature near 3'
    assert fit_temperature(z, y, temperatures=np.array([0.5, 2.0])) in (0.5, 2.0)
