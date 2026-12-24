---
id: numpy-arrays
title: "NumPy: Thinking in Arrays"
summary: Vectorised operations, shapes, axes and broadcasting, the mental model behind every ML library.
minutes: 20
xp: 70
tags: numpy, vectorisation, broadcasting
---

Every serious ML library (NumPy, pandas, scikit-learn, PyTorch, JAX) is built on one idea: store numbers in big contiguous **arrays** and operate on whole arrays at once, in fast compiled code. Writing ML code well means learning to think in arrays instead of loops.

## Arrays, shapes and dtypes

```python
import numpy as np

X = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0]])
X.shape   # (2, 3): 2 rows (examples), 3 columns (features)
X.dtype   # float64
X.ndim    # 2
```

By convention a dataset is an array of shape `(n_examples, n_features)`. A batch of images might be `(batch, channels, height, width)`. **Most bugs in ML code are shape bugs**, so get in the habit of printing `.shape`.

## Vectorisation

A Python loop over a million numbers takes a million slow interpreter steps. The same operation on a NumPy array runs in optimised C, often 50 to 100 times faster:

```python
x = np.random.default_rng(0).normal(size=1_000_000)

total = 0.0
for v in x:                 # slow: one Python step per element
    total += v * v

total = np.sum(x * x)       # fast: one call, the loop runs in C
total = x @ x               # also a dot product, and also fast
```

## Axes

Reductions like `sum`, `mean` and `max` take an `axis` argument, which is the axis that gets **collapsed**:

```python
X.mean(axis=0)   # one mean per column (feature): shape (3,)
X.mean(axis=1)   # one mean per row (example): shape (2,)
```

## Broadcasting

When you combine arrays of different shapes, NumPy **broadcasts**: it compares shapes from the right, and dimensions of size 1 (or missing ones) are stretched to match. Standardising every column takes one line:

```python
mu = X.mean(axis=0)          # shape (3,)
sigma = X.std(axis=0)        # shape (3,)
Z = (X - mu) / sigma         # (2, 3) with (3,) → broadcast across rows
```

The rule: line the two shapes up from the right. In every position, the sizes must match, or one of them must be 1.

| Shapes | Result |
|---|---|
| `(2, 3)` and `(3,)` | `(2, 3)` |
| `(4, 1)` and `(1, 5)` | `(4, 5)` (an outer "table") |
| `(2, 3)` and `(2,)` | error: 3 ≠ 2 |

The last row catches everyone. To subtract a per-row value, give it shape `(2, 1)` with `v[:, None]` or `v.reshape(-1, 1)`.

:::callout warning Silent broadcasting bugs
Broadcasting never warns you. If `y` has shape `(n,)` and `pred` has shape `(n, 1)`, then `y - pred` is an `(n, n)` matrix, and your "mean squared error" is quietly averaging $n^2$ meaningless numbers. Check shapes before you subtract.
:::

## Matrix multiplication

`A @ B` multiplies matrices: `(m, k) @ (k, n) → (m, n)`. A linear model scores every example at once:

```python
w = np.array([0.5, -1.0, 2.0])   # one weight per feature
scores = X @ w                     # (2, 3) @ (3,) → (2,)
```

A dense neural-network layer is the same thing with a weight *matrix*: `X @ W + b`.

:::widget python-sandbox
:::

:::exercise
id: np-standardize
title: Standardise columns
--- prompt
Write `standardize(X)` that returns a copy of the 2-D array `X` in which every **column** has mean 0 and standard deviation 1. Use broadcasting, not loops. If a column is constant (standard deviation 0), leave it as all zeros instead of dividing by zero.
--- starter
import numpy as np

def standardize(X):
    X = np.asarray(X, dtype=float)
    # Subtract each column's mean and divide by its standard deviation.
    return X
--- solution
import numpy as np

def standardize(X):
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (X - mu) / sd
--- tests
import numpy as np
X = np.array([[1.0, 10.0, 5.0], [2.0, 20.0, 5.0], [3.0, 60.0, 5.0]])
Z = standardize(X)
assert Z.shape == X.shape, "Keep the shape the same"
assert np.allclose(Z.mean(axis=0), 0), "Every column should have mean 0"
assert np.allclose(Z[:, :2].std(axis=0), 1), "Non-constant columns should have standard deviation 1"
assert np.allclose(Z[:, 2], 0), "A constant column should become all zeros"
assert not np.allclose(X, Z), "Return the standardised array"
--- hint
`X.mean(axis=0)` and `X.std(axis=0)` give one number per column. `np.where(sd == 0, 1.0, sd)` avoids dividing by zero.
:::

:::exercise
id: np-pairwise
title: All pairwise distances, no loops
--- prompt
Write `pairwise_sq_dists(A, B)` that returns the matrix `D` of shape `(len(A), len(B))` with `D[i, j]` equal to the **squared** Euclidean distance between row `i` of `A` and row `j` of `B`. Use broadcasting (or the identity $\lVert a - b\rVert^2 = \lVert a\rVert^2 - 2a\cdot b + \lVert b\rVert^2$). Your code will be at the heart of k-nearest neighbours and k-means.
--- starter
import numpy as np

def pairwise_sq_dists(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    return np.zeros((1, 1))
--- solution
import numpy as np

def pairwise_sq_dists(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    diff = A[:, None, :] - B[None, :, :]
    return (diff ** 2).sum(axis=-1)
--- tests
import numpy as np
A = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 4.0]])
B = np.array([[0.0, 0.0], [1.0, 0.0]])
D = pairwise_sq_dists(A, B)
assert D.shape == (3, 2), "D should have one row per row of A and one column per row of B"
assert np.allclose(D, [[0, 1], [2, 1], [25, 20]]), "Check your squared distances"
rng = np.random.default_rng(0)
P, Q = rng.normal(size=(50, 8)), rng.normal(size=(40, 8))
ref = np.array([[np.sum((p - q) ** 2) for q in Q] for p in P])
assert np.allclose(pairwise_sq_dists(P, Q), ref), "Should match a slow double loop on random data"
--- hint
`A[:, None, :]` has shape `(n, 1, d)` and `B[None, :, :]` has shape `(1, m, d)`. Subtracting broadcasts them to `(n, m, d)`; then sum the squares over the last axis.
:::

:::quiz
Q: `X` has shape `(100, 5)`. What is the shape of `X.mean(axis=0)`?
= 5
E: Axis 0 (the 100 rows) is collapsed, leaving one mean per column: shape (5,). The answer is the length, 5.

Q: Which pairs of shapes broadcast without error? (Select all that apply.)
+ (64, 10) and (10,)
+ (8, 1) and (1, 6)
- (64, 10) and (64,)
+ (3, 4, 5) and (4, 1)
E: Compare from the right: each pair of sizes must match or contain a 1. (64, 10) with (64,) puts 10 against 64, which fails.

Q: `y` has shape (100,) and `pred` has shape (100, 1). What is the shape of `y - pred`?
- (100,)
- (100, 1)
+ (100, 100)
E: Broadcasting stretches both arrays into a 100 × 100 matrix, a classic silent bug in loss calculations.

Q: What does `(m, k) @ (k, n)` produce?
+ An array of shape (m, n)
- An array of shape (k, k)
- An error unless m = n
E: The shared inner dimension k is summed over.
:::
