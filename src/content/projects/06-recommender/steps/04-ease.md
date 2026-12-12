---
id: ease
title: Solve it in closed form
file: recsys/ease.py
kind: code
xp: 60
minutes: 25
---
--- prompt
**EASE** (Steck, 2019) is a linear model with one weight for every pair of films. The score for film $j$ is a weighted sum of what the user watched, $\sum_i x_{ui} B_{ij}$, so the scores are $XB$. It learns $B$ by rebuilding the training matrix from itself:
$$\min_B\ \|X - XB\|^2 + \lambda\|B\|^2$$
with one constraint: $B_{jj} = 0$. Without it the answer would be useless, every film predicting itself. With it, each film has to be predicted from the *other* films the user watched. The solution has a closed form. Let
$$P = (X^\top X + \lambda I)^{-1}$$
Then every weight off the diagonal is
$$B_{ij} = -\frac{P_{ij}}{P_{jj}}$$
Write **`ease(train, reg=200.0)`** to return $B$. Training is a single matrix inverse, about a second for 500 films. There are no hidden dimensions, no learning rate and no epochs, just one setting, and in Steck's experiments it matched or beat the deep models of its day.
--- starter
"""EASE (Steck, 2019): a linear item-to-item model with a closed-form solution."""
import numpy as np


def ease(train, reg=200.0):
    """The item-to-item weights B that minimise |X - X B|^2 + reg |B|^2 with a zero diagonal, so that no item
    predicts itself. With P = (X^T X + reg I)^-1, the solution is B_ij = -P_ij / P_jj off the diagonal.
    Scores are train @ B."""
    # TODO
    raise NotImplementedError('ease')
--- hint
The objective splits into one ridge regression per column: film $j$ predicted from all the others. The closed form comes from adding a Lagrange multiplier for each constraint $B_{jj} = 0$. The result is $B = I - P\,\mathrm{diag}(1/P_{jj})$, whose diagonal is exactly 0.
--- hint
`P = np.linalg.inv(train.T @ train + reg * np.eye(n))`, then `B = -P / np.diag(P)` divides each column $j$ by $P_{jj}$. Finish with `np.fill_diagonal(B, 0.0)`.
--- tests
import numpy as np
import pytest

from recsys import ease, item_knn, leave_last_out, make_views, ranks, recall_at


def random_views(users=40, films=6, seed=0):
    return (np.random.default_rng(seed).random((users, films)) < 0.4).astype(float)


def test_no_film_predicts_itself():
    B = ease(random_views(), reg=2.0)
    assert B.shape == (6, 6)
    assert np.allclose(np.diag(B), 0)


def test_each_column_is_a_ridge_regression_on_the_other_films():
    X = random_views()
    B = ease(X, reg=2.0)
    for j in range(6):
        others = [i for i in range(6) if i != j]
        A = X[:, others]
        expected = np.linalg.solve(A.T @ A + 2.0 * np.eye(5), A.T @ X[:, j])
        assert B[others, j] == pytest.approx(expected), f'column {j}'


def test_more_regularisation_means_smaller_weights():
    X = random_views()
    sizes = [np.linalg.norm(ease(X, reg)) for reg in (0.5, 5.0, 50.0, 500.0)]
    assert all(b < a for a, b in zip(sizes, sizes[1:]))


def test_ease_beats_item_knn():
    data = make_views(n_users=600, n_items=200, seed=4)
    train, valid, test = leave_last_out(data)
    seen = train.copy()
    seen[np.arange(600), valid] = 1
    knn = recall_at(ranks(item_knn(train), seen, test), 10)
    linear = recall_at(ranks(train @ ease(train), seen, test), 10)
    assert linear > knn + 0.03, f'EASE {linear:.3f} vs item-kNN {knn:.3f}'
