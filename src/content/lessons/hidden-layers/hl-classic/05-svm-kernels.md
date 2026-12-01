---
id: svm-kernels
title: Support Vector Machines and Kernels
summary: Maximum-margin classifiers, the hinge loss, support vectors, soft margins, and the kernel trick that draws curved boundaries without building features.
minutes: 18
xp: 70
tags: svm, kernels, classic ml
---

Before deep learning, support vector machines were the state of the art for many classification problems. They're less common in production today, but the ideas behind them (margins, the hinge loss and above all **kernels**) remain core ML knowledge and favourite interview topics.

## The widest street

Many lines can separate two linearly separable classes. The SVM picks the one with the **largest margin**: the widest "street" between the classes with no points inside it. A wide margin means small perturbations of the data won't flip predictions, which tends to generalise well.

With labels $y_i \in \{-1, +1\}$ and decision function $f(x) = w^\top x + b$, the margin is $2/\lVert w\rVert$. Maximising it means minimising $\lVert w\rVert^2$ subject to every point being on the correct side with room to spare: $y_i(w^\top x_i + b) \ge 1$.

## Soft margins and the hinge loss

Real data overlaps, so we allow violations and pay for them:

$$\min_{w, b}\; \frac12\lVert w\rVert^2 + C\sum_{i=1}^{n}\max\big(0,\, 1 - y_i(w^\top x_i + b)\big).$$

The second term is the **hinge loss**: zero for points safely on the right side, growing linearly for points inside the margin or misclassified. $C$ sets the trade-off: a large $C$ punishes violations (narrow margin, risk of overfitting); a small $C$ tolerates them (wide margin, smoother boundary).

## Support vectors

At the optimum, the solution depends only on the points on or inside the margin: the **support vectors**. Move any other point (without crossing the margin) and the boundary doesn't change. Often only a small fraction of the data are support vectors.

:::widget svm
{"dataset": "circles", "kernel": "rbf"}
:::

## The kernel trick

The SVM's training and predictions can be written entirely in terms of **dot products** between data points. Replace every $x_i^\top x_j$ with a **kernel** $k(x_i, x_j)$ and the SVM behaves as if it were working in a much richer feature space, without ever building those features:

| Kernel | $k(x, z)$ | Implicit features |
|---|---|---|
| Linear | $x^\top z$ | The original features |
| Polynomial | $(x^\top z + c)^p$ | All products of features up to degree $p$ |
| RBF (Gaussian) | $\exp(-\gamma\lVert x - z\rVert^2)$ | Infinitely many |

The RBF kernel measures similarity by distance. $\gamma$ sets how local each training point's influence is: a large $\gamma$ gives wiggly, overfitting boundaries; a small one gives smooth ones.

Kernels need the $n \times n$ matrix of pairwise similarities, so kernel SVMs scale poorly beyond tens of thousands of examples. That limit is part of why neural networks, which learn features directly and scale with data, took over. The kernel idea lives on in Gaussian processes and in theory: very wide neural networks behave like kernel machines.

:::exercise
id: classic-rbf-kernel
title: The RBF kernel matrix
--- prompt
Write `rbf_kernel(A, B, gamma)` returning the matrix $K_{ij} = \exp(-\gamma\lVert a_i - b_j\rVert^2)$ for rows $a_i$ of `A` and $b_j$ of `B`, without Python loops. Then write `hinge_loss(y, scores)` for labels in $\{-1, +1\}$, returning the mean of $\max(0, 1 - y \cdot s)$.
--- starter
import numpy as np

def rbf_kernel(A, B, gamma=1.0):
    return np.eye(len(A), len(B))

def hinge_loss(y, scores):
    return 0.0
--- solution
import numpy as np

def rbf_kernel(A, B, gamma=1.0):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    sq = (A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)[None, :]
    return np.exp(-gamma * np.maximum(sq, 0))

def hinge_loss(y, scores):
    y = np.asarray(y, dtype=float)
    s = np.asarray(scores, dtype=float)
    return float(np.mean(np.maximum(0, 1 - y * s)))
--- tests
import numpy as np
rng = np.random.default_rng(0)
A = rng.normal(size=(30, 3))
K = rbf_kernel(A, A, gamma=0.5)
assert K.shape == (30, 30) and np.allclose(np.diag(K), 1), "k(x, x) = 1 for the RBF kernel"
assert np.allclose(K, K.T), "The kernel matrix is symmetric"
assert np.linalg.eigvalsh(K).min() > -1e-9, "An RBF kernel matrix is positive semi-definite"
assert abs(rbf_kernel([[0, 0]], [[1, 1]], gamma=2.0)[0, 0] - np.exp(-4)) < 1e-12, "Distance² is 2, so k = exp(−2 × 2)"
assert abs(hinge_loss([1, -1, 1], [2.0, 0.5, -1.0]) - (0 + 1.5 + 2.0) / 3) < 1e-12, "Hinge: 0 when y·s ≥ 1, else 1 − y·s"
--- hint
Squared distances: ‖a‖² − 2a·b + ‖b‖², computed for all pairs with `A @ B.T` and broadcasting.
:::

:::quiz
Q: What determines an SVM's decision boundary?
+ Only the support vectors: points on or inside the margin
- Every training point equally
- The points farthest from the boundary
E: Points safely outside the margin have zero hinge loss and don't affect the solution.

Q: A point is correctly classified with y·f(x) = 0.4. What is its hinge loss?
= 0.6
E: max(0, 1 − 0.4) = 0.6. It's on the right side but inside the margin.

Q: An RBF-kernel SVM overfits badly. Which change most directly smooths its boundary?
+ Decrease γ
- Increase γ
- Increase C
E: Smaller γ makes each point's influence broader, giving a smoother boundary. Increasing C would fit the training data even harder.

Q: What makes the kernel trick possible?
+ The SVM can be written entirely in terms of dot products between examples
- Kernels make the data linearly separable in the original space
- SVMs only work on two features
E: Replacing each dot product with a kernel computes inner products in a richer feature space implicitly.
:::
