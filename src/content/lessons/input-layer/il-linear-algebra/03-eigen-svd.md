---
id: eigen-svd
title: Eigenvectors and the SVD
summary: The directions a matrix only stretches, symmetric matrices, and the singular value decomposition behind PCA, compression and low-rank fine-tuning.
minutes: 20
xp: 70
tags: linear algebra, eigenvectors, svd, pca
---

Most vectors change direction when a matrix acts on them. A few special ones don't: they only get stretched or shrunk. Those **eigenvectors** reveal what a matrix "really does", and they sit underneath PCA, spectral clustering, PageRank and the stability analysis of training.

## Eigenvectors and eigenvalues

A non-zero vector $v$ is an eigenvector of a square matrix $A$, with eigenvalue $\lambda$, if

$$A v = \lambda v.$$

The matrix stretches $v$ by a factor $\lambda$ without turning it. For example,

$$\begin{pmatrix} 2 & 0 \\ 0 & 3 \end{pmatrix}$$

has eigenvectors along the axes, with eigenvalues 2 and 3. A rotation by 45° has no real eigenvectors at all, since every direction turns. In the lab from the last lesson, eigenvector directions are drawn as dashed lines.

## Symmetric matrices are the friendly case

Covariance matrices, Gram matrices $X^\top X$ and Hessians are all **symmetric** ($A = A^\top$). The spectral theorem guarantees that a symmetric matrix has real eigenvalues and **orthogonal** eigenvectors:

$$A = Q \Lambda Q^\top,$$

where the columns of $Q$ are orthonormal eigenvectors and $\Lambda$ is diagonal. In words, every symmetric matrix is just stretching along a set of perpendicular axes.

## The singular value decomposition

Eigenvectors need square matrices. The **SVD** works for *any* matrix $X$ of shape $n \times d$:

$$X = U \Sigma V^\top.$$

- $V$ ($d \times d$) holds orthonormal directions in feature space.
- $\Sigma$ is diagonal with **singular values** $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$.
- $U$ ($n \times n$) holds orthonormal directions in example space.

Every matrix is a rotation (possibly with a flip), then an axis-aligned stretch, then another rotation. The singular values say how much each direction matters.

## Low-rank approximation

Keep only the top $k$ singular values and you get the best possible rank-$k$ approximation of $X$ (the Eckart–Young theorem):

$$X \approx U_k \Sigma_k V_k^\top.$$

If the singular values drop off quickly, a tiny $k$ captures almost everything, and that is compression. It's the idea behind:

- **PCA**: the principal components are the top right-singular vectors of the centred data.
- **Recommenders**: a sparse user × item matrix approximated by user and item factor vectors.
- **LoRA**: fine-tuning a large model by learning a low-rank update $\Delta W = BA$ instead of updating every weight.

:::widget pca
:::

## PCA in one paragraph

Centre the data (subtract each column's mean). The covariance matrix is $C = \frac{1}{n-1}X^\top X$. Its eigenvectors are the **principal components**: perpendicular directions of decreasing variance. The eigenvalues are the variances along them. Projecting onto the top $k$ components gives a $k$-dimensional summary that keeps as much variance as any linear projection can. You'll go deeper in the Unsupervised Learning module.

:::exercise
id: la-svd-rank-k
title: Best rank-k approximation
--- prompt
Write `rank_k(X, k)` that returns the best rank-`k` approximation of matrix `X` using `np.linalg.svd`. Then write `energy_kept(X, k)`: the fraction of the sum of **squared** singular values captured by the top `k`.
--- starter
import numpy as np

def rank_k(X, k):
    X = np.asarray(X, dtype=float)
    return X

def energy_kept(X, k):
    return 1.0
--- solution
import numpy as np

def rank_k(X, k):
    X = np.asarray(X, dtype=float)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k]

def energy_kept(X, k):
    s = np.linalg.svd(np.asarray(X, dtype=float), compute_uv=False)
    return float(np.sum(s[:k] ** 2) / np.sum(s ** 2))
--- tests
import numpy as np
rng = np.random.default_rng(0)
A = rng.normal(size=(40, 3)) @ rng.normal(size=(3, 25))
assert np.linalg.matrix_rank(rank_k(A + 0.01 * rng.normal(size=A.shape), 3)) == 3, "The result should have rank k"
assert np.allclose(rank_k(A, 3), A, atol=1e-8), "A rank-3 matrix is reproduced exactly by its rank-3 approximation"
assert energy_kept(A, 3) > 0.999999, "All the energy of a rank-3 matrix lives in its top 3 singular values"
B = rng.normal(size=(30, 30))
assert 0 < energy_kept(B, 5) < 1, "Keeping 5 of 30 directions of random noise keeps only part of the energy"
assert np.linalg.norm(B - rank_k(B, 5)) < np.linalg.norm(B - rank_k(B, 2)), "More components should approximate better"
--- hint
`U, s, Vt = np.linalg.svd(X, full_matrices=False)`, then rebuild with only the first `k` columns of `U`, values of `s` and rows of `Vt`.
:::

:::quiz
Q: The matrix [[2, 0], [0, 3]] stretches the vector (0, 1) to (0, 3). What is the corresponding eigenvalue?
= 3
E: A·(0,1) = (0,3) = 3·(0,1), so λ = 3.

Q: Which property do symmetric matrices like covariance matrices have?
+ Real eigenvalues and orthogonal eigenvectors
- They always have determinant 1
- They have no eigenvectors
E: That's the spectral theorem: A = QΛQᵀ with orthonormal Q.

Q: Why can a few singular values summarise a large matrix?
+ The top few directions hold most of its energy
- Singular values are always zero after the first one
- The SVD only works on small matrices, so few are needed
E: Singular values often drop off quickly. The best rank-k approximation keeps exactly the top k singular directions.

Q: LoRA fine-tunes a model by learning which kind of update to a weight matrix?
- A random update
+ A low-rank update ΔW = BA
- An update to the biases only
E: Low-rank updates have far fewer parameters, which makes fine-tuning cheap.
:::
