---
id: norms-projections
title: Norms, Distances and Projections
summary: Measure vectors three ways (L1, L2, L∞), compare them with cosine similarity, and see least squares as a projection, the geometry behind regression and regularisation.
minutes: 20
xp: 75
tags: linear algebra, norms, projections, least squares
added: 0.5.0
---

How long is a vector? How far apart are two? What is the closest point to $\mathbf{b}$ that you can reach using only the direction $\mathbf{a}$? These three questions explain why L1 regularisation produces zeros, why embeddings are compared with cosines, and why linear regression has a closed-form answer.

## Three ways to measure length

A **norm** measures the size of a vector. The three you'll meet constantly:

| Norm | Formula | For $(3, -4)$ | Shape of the "unit ball" |
|---|---|---|---|
| L2 (Euclidean) | $\lVert\mathbf{x}\rVert_2 = \sqrt{\sum_i x_i^2}$ | 5 | circle |
| L1 (Manhattan) | $\lVert\mathbf{x}\rVert_1 = \sum_i \lvert x_i\rvert$ | 7 | diamond |
| L∞ (max) | $\lVert\mathbf{x}\rVert_\infty = \max_i \lvert x_i\rvert$ | 4 | square |

The L2 norm is ordinary straight-line length. The L1 norm is the distance a taxi drives on a grid of streets. The **unit ball** is the set of vectors with norm at most 1, and its shape matters. The L1 diamond has sharp corners *on the axes*, where all but one coordinate is zero. When you penalise a model's weights with the L1 norm (lasso), the best solution tends to land on a corner, so many weights become exactly zero. The round L2 ball has no corners, so ridge regression shrinks weights without zeroing them. Same idea, different geometry, very different models.

## Distances and similarity

The distance between two vectors is the norm of their difference, $\lVert \mathbf{a} - \mathbf{b} \rVert$. Nearest-neighbour methods and k-means use it directly.

For embeddings, the *direction* usually matters more than the length, so we use the **cosine similarity**:

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert_2\,\lVert\mathbf{b}\rVert_2}.$$

It's 1 for vectors pointing the same way, 0 for perpendicular (**orthogonal**) ones and −1 for opposite ones. It can never leave $[-1, 1]$ because of the **Cauchy–Schwarz inequality**, $\lvert\mathbf{a}\cdot\mathbf{b}\rvert \le \lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert$. If you **normalise** vectors to length 1 first (divide each by its L2 norm), cosine similarity is just the dot product, which is why vector databases often store unit vectors.

## Projecting onto a direction

The **projection** of $\mathbf{b}$ onto $\mathbf{a}$ is the point along $\mathbf{a}$ closest to $\mathbf{b}$, its "shadow":

$$\operatorname{proj}_{\mathbf{a}}\mathbf{b} = \frac{\mathbf{a}\cdot\mathbf{b}}{\mathbf{a}\cdot\mathbf{a}}\,\mathbf{a}.$$

The leftover piece, $\mathbf{r} = \mathbf{b} - \operatorname{proj}_{\mathbf{a}}\mathbf{b}$, is **orthogonal** to $\mathbf{a}$: $\mathbf{a}\cdot\mathbf{r} = 0$. That's what "closest" means geometrically: the shortest path from a point to a line meets it at a right angle.

## Least squares is a projection

Now project onto many directions at once. In linear regression, the predictions $\mathbf{X}\mathbf{w}$ can only be combinations of the columns of $\mathbf{X}$. Those combinations form a flat subspace (the **column space**). The targets $\mathbf{y}$ usually sit off that subspace, and least squares picks the point in it closest to $\mathbf{y}$, which is the projection of $\mathbf{y}$.

So the residual $\mathbf{y} - \mathbf{X}\mathbf{w}$ must be orthogonal to every column of $\mathbf{X}$:

$$\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w}) = \mathbf{0} \quad\Longrightarrow\quad \mathbf{X}^\top\mathbf{X}\,\mathbf{w} = \mathbf{X}^\top\mathbf{y}.$$

These are the **normal equations**, and solving them gives the least-squares weights $\mathbf{w} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$ in one step, with no gradient descent needed. Two practical notes:

- Don't compute the inverse explicitly. Call a solver (`np.linalg.solve`) or, more stably, `np.linalg.lstsq`, which uses the SVD from the previous lesson.
- If two features are nearly copies of each other, $\mathbf{X}^\top\mathbf{X}$ is nearly singular and the weights become unstable. Ridge regression fixes this by solving $(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})\mathbf{w} = \mathbf{X}^\top\mathbf{y}$ instead.

:::callout interview Interview insight
"Why is the residual of least squares uncorrelated with every feature?" is a classic question, and the projection picture answers it in one line: the residual is orthogonal to the column space, so its dot product with each (centred) feature is zero. It also explains why the residuals sum to zero when the model has an intercept: the intercept is a column of ones.
:::

:::exercise
id: la-projections
title: Projections and the normal equations
--- prompt
Write two functions with NumPy:

- `project(b, a)` returns the projection of vector `b` onto vector `a`.
- `least_squares(X, y)` returns the weights that minimise $\lVert \mathbf{X}\mathbf{w} - \mathbf{y}\rVert^2$ by solving the normal equations $\mathbf{X}^\top\mathbf{X}\mathbf{w} = \mathbf{X}^\top\mathbf{y}$ with `np.linalg.solve`.
--- starter
import numpy as np

def project(b, a):
    return np.zeros_like(np.asarray(b, dtype=float))


def least_squares(X, y):
    X = np.asarray(X, dtype=float)
    return np.zeros(X.shape[1])
--- solution
import numpy as np

def project(b, a):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return (a @ b) / (a @ a) * a


def least_squares(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.solve(X.T @ X, X.T @ y)
--- tests
import numpy as np
p = project([2.0, 3.0], [1.0, 0.0])
assert np.allclose(p, [2.0, 0.0]), "Projecting onto the x-axis keeps only the x-coordinate"
b = np.array([1.0, 2.0, 2.0]); a = np.array([1.0, 1.0, 0.0])
r = b - project(b, a)
assert abs(r @ a) < 1e-12, "The leftover piece must be orthogonal to a"
rng = np.random.default_rng(0)
X = np.column_stack([np.ones(50), rng.normal(size=(50, 2))])
y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 0.1, 50)
w = least_squares(X, y)
assert np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0]), "Match NumPy's least-squares solution"
assert np.allclose(X.T @ (y - X @ w), 0, atol=1e-9), "The residual is orthogonal to every column of X"
--- hint
`project`: `(a @ b) / (a @ a) * a`. `least_squares`: `np.linalg.solve(X.T @ X, X.T @ y)`.
:::

:::quiz
Q: What is the L1 norm of (3, −4)?
= 7
E: |3| + |−4| = 7. The L2 norm is 5 and the L∞ norm is 4.

Q: Why does an L1 penalty tend to set some weights exactly to zero?
+ The L1 ball's corners on the axes are where optima tend to land
- L1 is larger than L2 for every vector
- L1 penalties remove features before training, by their correlation with the target
- Because the L1 norm is not continuous
E: The corners of the diamond are points where all but one coordinate is zero, so solutions there are sparse.

Q: What is the cosine similarity of two orthogonal vectors?
= 0
E: Their dot product is 0, so the cosine is 0.

Q: In least squares, the residual y − Xw is…
+ orthogonal to every column of X
- parallel to y
- always zero
- the projection of y onto the columns of X
E: Least squares projects y onto the column space, so what's left over is perpendicular to it. That gives the normal equations.
:::
