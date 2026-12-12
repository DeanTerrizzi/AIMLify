---
id: als
title: Factorise with confidence
file: recsys/als.py
kind: code
xp: 70
minutes: 35
---
--- prompt
Matrix factorisation gives every user a short vector $\mathbf{u}_u$ and every film a vector $\mathbf{v}_i$, and predicts the user's interest as their dot product. With viewing data there are no ratings, only views, and a film someone didn't watch isn't necessarily one they'd dislike. Hu, Koren and Volinsky (2008) handled this by counting **every** cell, watched or not, with a confidence $c_{ui} = 1 + \alpha$ for a watched film and 1 otherwise. Their **implicit ALS** minimises
$$\sum_{u,i} c_{ui}\,(p_{ui} - \mathbf{u}_u \cdot \mathbf{v}_i)^2$$
plus $\lambda(\|U\|^2 + \|V\|^2)$, where $p_{ui}$ is 1 if the user watched the film and 0 if not.

With the film vectors fixed, each user's vector is a small weighted least-squares problem, and vice versa. **Alternating least squares** solves one side, then the other, and repeats. The sum covers all 1,000,000 cells, but a trick keeps it cheap. If user $u$ watched the films in the rows $F_u$ of the film matrix $F$, their vector $\mathbf{x}$ solves $A_u\mathbf{x} = (1 + \alpha)\,F_u^\top \mathbf{1}$ with
$$A_u = F^\top F + \alpha F_u^\top F_u + \lambda I$$
$F^\top F$ is the same for every user, so it's computed once. The rest involves only the films they watched.

1. **`half_step(fixed, lists, reg, alpha)`**: solve that equation for every row. `fixed` is the other side's matrix, and `lists[a]` holds the rows of `fixed` that row `a` interacted with. Return one vector per list, as a matrix.
2. **`ials(train, factors=32, reg=10.0, alpha=10.0, iterations=8, seed=0)`**: start with small random vectors, `rng.normal(scale=0.01, size=...)` with `rng = np.random.default_rng(seed)`, users first. Then alternate `iterations` times: users given films, then films given users. Return `(U, V)`; the scores are `U @ V.T`.
--- starter
"""Implicit-feedback matrix factorisation by alternating least squares (Hu, Koren and Volinsky, 2008)."""
import numpy as np


def ials(train, factors=32, reg=10.0, alpha=10.0, iterations=8, seed=0):
    """User and item factors (U, V) that minimise sum over all pairs of c_ui (p_ui - u_u . v_i)^2 plus
    reg (|U|^2 + |V|^2), where p_ui is 1 if the user viewed the item and 0 if not, and the confidence c_ui is
    1 + alpha p_ui. Starts from small random factors (scale 0.01, seeded), then alternates: solve every user with
    the items fixed, then every item with the users fixed. Scores are U @ V.T."""
    # TODO
    raise NotImplementedError('ials')


def half_step(fixed, lists, reg, alpha):
    """Each row's factors, given the other side's factors `fixed`. Row a interacted with the rows lists[a] of
    `fixed`, so its equation is (F^T F + alpha F_a^T F_a + reg I) x = (1 + alpha) F_a^T 1, where F_a holds the viewed rows of F.
    F^T F is the same for every row, so it is computed once."""
    # TODO
    raise NotImplementedError('half_step')
--- hint
In `half_step`, compute `gram = fixed.T @ fixed + reg * np.eye(d)` once. For each row, `F = fixed[lists[a]]` and the answer is `np.linalg.solve(gram + alpha * F.T @ F, (1 + alpha) * F.sum(axis=0))`, because $F_u^\top \mathbf{1}$ is just the sum of the rows of $F_u$. A row with an empty list gets a vector of zeros.
--- hint
In `ials`, build the lists once, with `[np.flatnonzero(row) for row in train]` for the users and the same over `train.T` for the films. Each round is then `U = half_step(V, by_user, reg, alpha)` followed by `V = half_step(U, by_film, reg, alpha)`.
--- tests
import numpy as np
import pytest

from recsys import ials, item_knn, leave_last_out, make_views, ranks, recall_at
from recsys.als import half_step


def objective(train, U, V, reg, alpha):
    confidence = 1 + alpha * train
    return float((confidence * (train - U @ V.T) ** 2).sum() + reg * ((U ** 2).sum() + (V ** 2).sum()))


def test_half_step_solves_the_weighted_least_squares_problem():
    F = np.random.default_rng(0).normal(size=(7, 3))
    watched = [0, 2, 5]
    x = half_step(F, [watched, []], reg=0.5, alpha=4.0)
    p = np.zeros(7)
    p[watched] = 1
    C = np.diag(1 + 4.0 * p)
    expected = np.linalg.solve(F.T @ C @ F + 0.5 * np.eye(3), F.T @ C @ p)
    assert x.shape == (2, 3)
    assert x[0] == pytest.approx(expected), 'the same answer as the full weighted least squares'
    assert x[1] == pytest.approx(np.zeros(3)), 'nothing watched: no reason to like anything'


def test_every_round_lowers_the_objective():
    train = (np.random.default_rng(1).random((30, 20)) < 0.2).astype(float)
    values = [objective(train, *ials(train, factors=4, reg=1.0, iterations=n), 1.0, 10.0) for n in (1, 2, 4, 8)]
    assert all(b <= a + 1e-9 for a, b in zip(values, values[1:])), values
    assert values[-1] < values[0], values


def test_shapes_and_seed():
    train = (np.random.default_rng(1).random((30, 20)) < 0.2).astype(float)
    U, V = ials(train, factors=5, iterations=2, seed=3)
    U2, V2 = ials(train, factors=5, iterations=2, seed=3)
    assert U.shape == (30, 5) and V.shape == (20, 5)
    assert np.array_equal(U, U2) and np.array_equal(V, V2), 'use the seed'


def test_ials_beats_item_knn():
    data = make_views(n_users=600, n_items=200, seed=4)
    train, valid, test = leave_last_out(data)
    seen = train.copy()
    seen[np.arange(600), valid] = 1
    knn = recall_at(ranks(item_knn(train), seen, test), 10)
    U, V = ials(train, factors=16)
    factorised = recall_at(ranks(U @ V.T, seen, test), 10)
    assert factorised > knn + 0.03, f'iALS {factorised:.3f} vs item-kNN {knn:.3f}'
