---
id: reference
title: Pin down the answer
file: flash/reference.py
kind: code
xp: 50
minutes: 25
---
--- prompt
Before making attention fast, pin down exactly what it computes. Every faster version in this project must reproduce these answers to within rounding error.

For one head, the queries $Q$, keys $K$ and values $V$ each have one row per token and $d$ columns. Attention computes
$$S = \frac{QK^\top}{\sqrt d}, \quad P = \mathrm{softmax}(S), \quad O = PV$$
with the softmax taken along each row.

1. **`attention(Q, K, V, causal=False)`** returns `(O, L)`. `L` holds each row's **log-sum-exp**, $L_i = \log \sum_j e^{S_{ij}}$, which the backward pass will use to rebuild $P$. Subtract each row's maximum before exponentiating, so that large scores can't overflow. With `causal=True`, query $i$ may only see keys $0$ to $i$, as in a language model: set the other scores to $-\infty$ before the softmax.
2. **`attention_backward(Q, K, V, dO, causal=False)`** returns `(dQ, dK, dV)`, the gradients of $\sum O \odot dO$. Here `dO` is the gradient arriving from the rest of the network.
   - $dV = P^\top dO$
   - $dS = P \odot (dO\,V^\top - D)$, where $D_i = dO_i \cdot O_i$ is one number per row
   - $dQ = dS\,K / \sqrt d$ and $dK = dS^\top Q / \sqrt d$

The $dS$ line is the softmax's backward pass. The softmax's gradient needs $\sum_j P_{ij}\,dP_{ij}$ for each row, and since $O_i = \sum_j P_{ij} V_j$, that sum equals $dO_i \cdot O_i$. This shortcut is what will let FlashAttention's backward pass work without storing $P$.
--- starter
"""Attention computed the obvious way, with its gradients: the answers every faster version must reproduce."""
import numpy as np


def attention(Q, K, V, causal=False):
    """softmax(Q K^T / sqrt(d)) V for NumPy arrays, with an optional causal mask: query i sees keys 0 to i only.
    Returns (O, L), where L holds each row's log-sum-exp of its scaled, masked scores."""
    # TODO
    raise NotImplementedError('attention')


def attention_backward(Q, K, V, dO, causal=False):
    """The gradients of sum(O * dO) with respect to Q, K and V, where O is attention's output. Returns
    (dQ, dK, dV)."""
    # TODO
    raise NotImplementedError('attention_backward')
--- hint
`S = Q @ K.T / np.sqrt(d)`, and for the mask, `np.where(np.tril(np.ones(S.shape, bool)), S, -np.inf)`. Then `m = S.max(axis=1, keepdims=True)`, `W = np.exp(S - m)` and `l = W.sum(axis=1, keepdims=True)`, so $O = WV/\ell$ and $L = m + \log \ell$.
--- hint
In the backward pass, mask the scores as before and rebuild the probabilities as `P = np.exp(S - L[:, None])`: masked entries become `exp(-inf)`, which is 0. $D$ is `(dO * O).sum(axis=1, keepdims=True)`, so `dS = P * (dO @ V.T - D)`.
--- tests
import numpy as np
import pytest

from flash import attention, attention_backward


def random(s=12, d=4, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(s, d)) for _ in range(4)]


def test_each_output_is_a_weighted_average_of_values():
    Q, K, V, _ = random()
    O, _ = attention(Q, K, np.ones_like(V))
    assert np.allclose(O, 1), 'the weights in each row add up to 1'
    O, L = attention(Q, np.zeros_like(K), V)
    assert np.allclose(O, V.mean(axis=0)), 'equal scores give equal weights'
    assert np.allclose(L, np.log(12)), 'the log-sum-exp of twelve zeros is log 12'


def test_log_sum_exp_by_hand():
    Q, K, V, _ = random()
    _, L = attention(Q, K, V)
    S = Q @ K.T / 2  # sqrt(d) is 2
    assert L == pytest.approx(np.log(np.exp(S).sum(axis=1)))


def test_causal_mask():
    Q, K, V, _ = random()
    O, L = attention(Q, K, V, causal=True)
    assert np.allclose(O[0], V[0]), 'the first query sees only the first key'
    assert L[0] == pytest.approx(Q[0] @ K[0] / 2)
    changed = V.copy()
    changed[7:] = 100.0
    assert np.allclose(attention(Q, K, changed, causal=True)[0][:7], O[:7]), 'queries 0 to 6 never see values 7 onwards'


def test_huge_scores_do_not_overflow():
    Q, K, V, _ = random()
    O, L = attention(1000 * Q, K, V, causal=True)
    assert np.isfinite(O).all() and np.isfinite(L).all(), 'subtract each row\'s maximum before exponentiating'


@pytest.mark.parametrize('causal', [False, True])
def test_gradients_match_finite_differences(causal):
    Q, K, V, dO = random(s=6, d=3, seed=1)
    grads = attention_backward(Q, K, V, dO, causal)
    loss = lambda q, k, v: float((attention(q, k, v, causal)[0] * dO).sum())
    for which, grad in enumerate(grads):
        assert grad.shape == (6, 3)
        for index in [(0, 0), (2, 1), (5, 2)]:
            args = [Q.copy(), K.copy(), V.copy()]
            args[which][index] += 1e-6
            up = loss(*args)
            args[which][index] -= 2e-6
            down = loss(*args)
            assert grad[index] == pytest.approx((up - down) / 2e-6, abs=1e-6), f"d{'QKV'[which]}{index}"
