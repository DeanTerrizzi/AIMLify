---
id: pca
title: Principal Component Analysis
summary: Finding the directions of greatest variance, explained variance, PCA through the SVD, and using it to compress, visualise and denoise.
minutes: 18
xp: 70
tags: pca, dimensionality reduction, svd
---

High-dimensional data is usually less complicated than it looks. A thousand gene measurements might be driven by a handful of biological processes; a 64-pixel image of a digit lives near a much lower-dimensional surface of "digit-like" images. **Principal component analysis** finds the few directions that capture most of the variation.

## The idea

Centre the data so every feature has mean zero. The first **principal component** is the direction in which the data varies most. The second is the direction of greatest remaining variance that is perpendicular to the first, and so on. Projecting onto the first $k$ components gives the best $k$-dimensional linear summary of the data, in the sense of least squared reconstruction error.

:::widget pca
{"angle": 35, "ratio": 0.25}
:::

## The maths

With centred data $X$ ($n \times d$), the covariance matrix is $C = \frac{1}{n - 1}X^\top X$. Its eigenvectors are the principal components, and its eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots$ are the variances along them. The **explained variance ratio** of component $j$ is

$$\frac{\lambda_j}{\sum_k \lambda_k}.$$

In practice PCA is computed with the SVD of $X$ itself, $X = U\Sigma V^\top$, which is more numerically stable than forming $C$. The rows of $V^\top$ are the components and $\lambda_j = \sigma_j^2/(n - 1)$. The projected data is $Z = XV_k$, and the reconstruction is $\hat X = ZV_k^\top$ (plus the mean you subtracted).

## Using PCA

- **Compression**: keep the components that explain, say, 95% of the variance.
- **Visualisation**: project onto 2 components and plot.
- **Denoising**: noise spreads evenly across all directions while signal concentrates in a few, so dropping small components removes mostly noise.
- **Preprocessing**: reduce correlated features before a model that struggles with them.

## Cautions

- **Scale first.** PCA chases variance, so a feature measured in large units dominates. Standardise unless the units are comparable.
- **Fit on training data only.** The components are learned parameters, so fitting them on the test set leaks information.
- **Linear only.** PCA can't unroll curved structure (a spiral, a "Swiss roll"). Nonlinear methods like t-SNE, UMAP and autoencoders can, as the next lesson discusses.
- **Variance isn't importance.** The direction of greatest variance isn't necessarily the one that predicts your label. A low-variance direction can carry all the signal.

:::exercise
id: unsup-pca-svd
title: PCA with the SVD
--- prompt
Write `pca(X, k)` that centres `X`, computes the SVD, and returns `(Z, components, explained_ratio)`: the data projected onto the top `k` components (shape `(n, k)`), the components as rows (shape `(k, d)`), and the explained-variance ratio of **all** components (length `min(n, d)`, summing to 1).
--- starter
import numpy as np

def pca(X, k):
    X = np.asarray(X, dtype=float)
    return X[:, :k], np.eye(X.shape[1])[:k], np.ones(X.shape[1]) / X.shape[1]
--- solution
import numpy as np

def pca(X, k):
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = s ** 2
    return Xc @ Vt[:k].T, Vt[:k], var / var.sum()
--- tests
import numpy as np
rng = np.random.default_rng(1)
t = rng.normal(size=500)
X = np.column_stack([t, 2 * t + rng.normal(0, 0.1, 500), rng.normal(0, 0.1, 500)])
Z, comps, ratio = pca(X, 2)
assert Z.shape == (500, 2) and comps.shape == (2, 3), "Shapes: Z is (n, k) and the components are (k, d)"
assert abs(ratio.sum() - 1) < 1e-12 and ratio[0] > 0.99, "The first component explains almost all the variance"
direction = np.array([1, 2, 0]) / np.sqrt(5)
assert abs(abs(comps[0] @ direction) - 1) < 1e-3, "PC1 should point along (1, 2, 0)"
from sklearn.decomposition import PCA
ref = PCA(n_components=2).fit(X)
assert np.allclose(np.abs(Z), np.abs(ref.transform(X)), atol=1e-8), "Projections should match scikit-learn up to sign"
assert np.allclose(ratio[:2], ref.explained_variance_ratio_), "Variances are the squared singular values: divide each by their total"
--- hint
`Xc = X - X.mean(axis=0)`, then `U, s, Vt = np.linalg.svd(Xc, full_matrices=False)`. The projection is `Xc @ Vt[:k].T`, and the explained ratios are `s**2 / sum(s**2)`.
:::

:::quiz
Q: The eigenvalues of a covariance matrix are 6, 3 and 1. What fraction of the variance does the first component explain? (decimal)
= 0.6
E: 6 / (6 + 3 + 1) = 0.6.

Q: Why should you usually standardise features before PCA?
+ Features with large units would dominate
- PCA only accepts values between 0 and 1, and fails on anything else
- It makes the components orthogonal
E: PCA looks for the directions of greatest variance. Without scaling, a feature in thousands outweighs one in fractions regardless of how informative each is.

Q: Can PCA unroll a spiral-shaped dataset into a straight line?
- Yes, with enough components
+ No, because PCA is a linear method
E: PCA finds linear projections; curved structure needs nonlinear methods.

Q: Which statements are true? (Select all that apply.)
+ Principal components are orthogonal to each other
+ PCA can be computed from the SVD of the centred data
- The highest-variance direction is always the most useful for predicting the label
+ Fitting PCA on the test set is a form of leakage
E: Variance and predictive power are different things; a quiet direction can hold all the signal.
:::
