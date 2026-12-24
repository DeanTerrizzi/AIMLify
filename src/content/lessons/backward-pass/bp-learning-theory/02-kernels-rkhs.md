---
id: kernels-rkhs
title: Kernels and Reproducing Kernel Hilbert Spaces
summary: Linear methods in infinite-dimensional feature spaces, done exactly. Feature maps and the kernel trick, which functions are valid kernels, the reproducing kernel Hilbert space and why its norm measures smoothness, the representer theorem and kernel ridge regression, length-scales, regularisation and the eigen-spectrum, and scaling kernels up with random features.
minutes: 30
xp: 140
tags: kernel methods, rkhs, representer theorem, kernel ridge regression, random features, learning theory
added: 0.5.0
---

Kernel methods take a linear algorithm and run it in a feature space that may be infinite-dimensional, without ever building the features. They were the state of the art in many areas before deep learning. They remain the cleanest setting in which to understand regularisation, and they returned to the centre of theory when it turned out that very wide neural networks behave like kernel machines.

## Feature maps and the kernel trick

A **feature map** $\varphi$ sends each input to a vector of features, and the **kernel** is their inner product, $k(x, x') = \langle \varphi(x), \varphi(x') \rangle$. Some kernels hide large feature spaces:
- The polynomial kernel $(1 + x^\top x')^2$ on two-dimensional inputs equals the inner product of six features: a constant, the two inputs, their squares and their product, with suitable weights.
- The Gaussian, or RBF, kernel $\exp(-\|x - x'\|^2 / (2\ell^2))$ corresponds to *infinitely* many features.

Any algorithm that touches the data only through inner products can be **kernelised** by replacing $x^\top x'$ with $k(x, x')$. The SVM dual from the duality lesson is the classic case. Ridge regression, PCA and the distance computations in $k$-means can all be rewritten the same way.

## Which functions are kernels?

A symmetric function $k$ is a **positive definite kernel** if every Gram matrix $K_{ij} = k(x_i, x_j)$, for any finite set of points, is positive semidefinite. The Moore–Aronszajn theorem says that this condition is exactly what's needed: every positive definite kernel is the inner product of *some* feature map. New kernels can be built from old ones:
- sums, products and positive multiples of kernels are kernels;
- $k(f(x), f(x'))$ is a kernel for any function $f$, which is how you put a kernel on top of learned features;
- $\exp(k)$ and polynomials of $k$ with non-negative coefficients are kernels.

Not everything that looks like a similarity qualifies. The "sigmoid kernel" $\tanh(a\,x^\top x' + b)$ isn't positive definite for many parameter values, and plugging an invalid kernel into an SVM can make the optimisation problem non-convex.

## The reproducing kernel Hilbert space

Each kernel defines a space of functions, its **RKHS** $\mathcal{H}_k$. It contains the combinations $f = \sum_i \alpha_i k(x_i, \cdot)$ and their limits, with the inner product defined by $\langle k(x, \cdot), k(x', \cdot) \rangle = k(x, x')$. The defining **reproducing property** says that evaluating a function is an inner product:

$$f(x) = \langle f, k(x, \cdot) \rangle_{\mathcal{H}}$$

By Cauchy–Schwarz, $|f(x) - f(x')| \le \|f\|_{\mathcal{H}}\, \|k(x, \cdot) - k(x', \cdot)\|_{\mathcal{H}}$. A function with a small RKHS norm can't change quickly between points the kernel considers similar. **The RKHS norm measures smoothness**, in the kernel's own sense. For the Gaussian kernel, the norm penalises high frequencies very heavily, so its RKHS contains only extremely smooth functions. The Laplace kernel $\exp(-|x - x'|/\ell)$ penalises them much less, and its functions can have kinks.

## The representer theorem and kernel ridge regression

Fit a function by minimising a loss on the data plus $\lambda\|f\|^2_{\mathcal{H}}$. The search is over an infinite-dimensional space, yet the **representer theorem** says the minimiser always has the form

$$f(x) = \sum_{i=1}^n \alpha_i\, k(x_i, x)$$

Any component of $f$ orthogonal to the span of the $k(x_i, \cdot)$ doesn't change the predictions at the data, by the reproducing property, but adds to the norm. So the optimum drops it. An infinite-dimensional problem becomes an $n$-dimensional one.

For squared loss, this gives **kernel ridge regression**, minimising $\tfrac1n\sum_i (y_i - f(x_i))^2 + \lambda\|f\|^2_{\mathcal{H}}$, with the closed form

$$\alpha = (K + n\lambda I)^{-1} y$$

It's exactly the posterior mean of a Gaussian process with the same kernel and noise variance $n\lambda$, the probabilistic view from the Latent Space track. The cost is $O(n^3)$ time and $O(n^2)$ memory, which limits exact kernel methods to tens of thousands of points.

## Length-scale, regularisation and the spectrum

Two settings control the fit:
- The **length-scale** $\ell$ sets how far each data point's influence reaches. Too short, and the fit is a spiky interpolation that overfits. Too long, and it's too stiff to follow the data.
- The **regularisation** $\lambda$ sets how much RKHS norm the fit may use.

The cleanest way to see their joint effect is the eigen-decomposition of the Gram matrix, $K = \sum_i \mu_i u_i u_i^\top$. Kernel ridge regression keeps the component of $y$ along $u_i$ scaled by $\mu_i/(\mu_i + n\lambda)$. Eigen-directions with $\mu_i \gg n\lambda$ are fitted almost fully; those with $\mu_i \ll n\lambda$ are almost removed. Summing these factors gives the **effective degrees of freedom**:

$$\mathrm{df}(\lambda) = \sum_i \frac{\mu_i}{\mu_i + n\lambda}$$

For smooth kernels the eigenvalues decay fast, so only a few directions survive even at small $\lambda$. Learning-theory results for kernel methods give rates in terms of exactly two things: how fast these eigenvalues decay, and how smooth the target function is relative to the kernel.

The lab fits kernel ridge regression to noisy samples of a known function. Watch the coefficients $\alpha_i$ and the Gram spectrum as you change the kernel, $\ell$ and $\lambda$.

:::widget kernels
:::

## Scaling up

- **Random Fourier features** (Rahimi and Recht, 2007). Bochner's theorem says a shift-invariant kernel is the Fourier transform of a probability distribution over frequencies. So the kernel is an average of cosines, which you can estimate by sampling. For the Gaussian kernel, draw $\omega \sim N(0, \ell^{-2} I)$ and $b$ uniform on $[0, 2\pi]$, and use the features $z(x) = \sqrt{2/D}\cos(\omega^\top x + b)$. Then $z(x)^\top z(x') \approx k(x, x')$, and a linear model on $D$ random features approximates the kernel machine at cost $O(nD^2)$.
- **Nyström** approximation builds a low-rank kernel from $m$ landmark points, which is efficient when the spectrum decays fast.
- **Kernels on structure.** String kernels compare sequences and graph kernels compare graphs. *Deep kernel learning* puts a kernel on top of a network's learned features.

The deepest modern link is the subject of the next-but-one lesson: a neural network in the infinite-width limit, trained by gradient descent, is a kernel machine with a specific kernel, the neural tangent kernel.

:::exercise
id: kernel-methods
title: Kernel ridge regression from scratch
--- prompt
Inputs are arrays of shape `(n, d)`. Implement the following:

- `rbf_kernel(A, B, ell)` returns the matrix of $\exp(-\|a - b\|^2 / (2\ell^2))$ for every row $a$ of `A` and $b$ of `B`.
- `is_psd(K, tol=1e-9)` returns whether the smallest eigenvalue of the symmetric matrix `K` is at least `-tol`.
- `krr_fit(X, y, ell, lam)` returns $\alpha = (K + n\lambda I)^{-1}y$ with the RBF kernel.
- `krr_predict(X_train, alpha, X_new, ell)` returns the predictions $\sum_i \alpha_i k(x_i, x)$ at each row of `X_new`.
- `effective_dof(K, lam)` returns $\sum_i \mu_i / (\mu_i + n\lambda)$ over the eigenvalues $\mu_i$ of the $n \times n$ Gram matrix.
- `random_features(X, D, ell, seed=0)` returns the $(n, D)$ matrix of random Fourier features: draw $\omega$ with shape `(d, D)` from $N(0, 1/\ell^2)$ and then $b$ with shape `(D,)` uniform on $[0, 2\pi]$, both from `np.random.default_rng(seed)` in that order, and return $\sqrt{2/D}\cos(X\omega + b)$.
--- starter
import numpy as np

def rbf_kernel(A, B, ell):
    return np.asarray(A, float) @ np.asarray(B, float).T

def is_psd(K, tol=1e-9):
    return bool(np.all(np.asarray(K) >= 0))

def krr_fit(X, y, ell, lam):
    return np.zeros(len(y))

def krr_predict(X_train, alpha, X_new, ell):
    return np.zeros(len(X_new))

def effective_dof(K, lam):
    return float(len(K))

def random_features(X, D, ell, seed=0):
    return np.zeros((len(X), D))
--- solution
import numpy as np

def rbf_kernel(A, B, ell):
    A, B = np.asarray(A, float), np.asarray(B, float)
    sq = np.sum(A ** 2, 1)[:, None] + np.sum(B ** 2, 1)[None, :] - 2 * A @ B.T
    return np.exp(-np.maximum(sq, 0) / (2 * ell ** 2))

def is_psd(K, tol=1e-9):
    return bool(np.linalg.eigvalsh(np.asarray(K, float))[0] >= -tol)

def krr_fit(X, y, ell, lam):
    n = len(y)
    return np.linalg.solve(rbf_kernel(X, X, ell) + n * lam * np.eye(n), y)

def krr_predict(X_train, alpha, X_new, ell):
    return rbf_kernel(X_new, X_train, ell) @ alpha

def effective_dof(K, lam):
    mu = np.clip(np.linalg.eigvalsh(K), 0, None)
    return float(np.sum(mu / (mu + len(K) * lam)))

def random_features(X, D, ell, seed=0):
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    omega = rng.normal(0, 1 / ell, size=(X.shape[1], D))
    b = rng.uniform(0, 2 * np.pi, size=D)
    return np.sqrt(2 / D) * np.cos(X @ omega + b)
--- tests
import numpy as np
rng = np.random.default_rng(0)
P = rng.normal(size=(30, 3))
K = rbf_kernel(P, P, 1.0)
assert K.shape == (30, 30) and np.allclose(np.diag(K), 1) and np.allclose(K, K.T), "RBF Gram matrices are symmetric with ones on the diagonal"
assert abs(rbf_kernel(np.array([[0.0, 0.0]]), np.array([[3.0, 4.0]]), 5.0)[0, 0] - np.exp(-0.5)) < 1e-12, "Distance 5 at length-scale 5 gives e^(−1/2)"
assert is_psd(K), "Every RBF Gram matrix is positive semidefinite"
D2 = -np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=2)
assert not is_psd(D2) and not is_psd(np.array([[1.0, 2.0], [2.0, 1.0]])), "Negative squared distance isn't a valid kernel, and nor is a matrix with eigenvalue −1"
x = np.sort(rng.uniform(0, 6, 40))[:, None]
y = np.sin(x[:, 0]) + 0.1 * rng.normal(size=40)
grid = np.linspace(0, 6, 300)[:, None]
def test_error(ell, lam):
    a = krr_fit(x, y, ell, lam)
    return np.sqrt(np.mean((krr_predict(x, a, grid, ell) - np.sin(grid[:, 0])) ** 2))
good, spiky, stiff = test_error(1.0, 1e-3), test_error(0.03, 1e-8), test_error(30.0, 1e-3)
assert good < 0.06, f"A sensible length-scale recovers sin(x) to within {good:.3f}"
assert spiky > 3 * good and stiff > 5 * good, f"Too short ({spiky:.3f}) overfits and too long ({stiff:.3f}) underfits"
a = krr_fit(x, y, 1.0, 1e-3)
assert np.allclose(krr_predict(x, a, x, 1.0), rbf_kernel(x, x, 1.0) @ a), "At the training points the prediction is Kα"
Kx = rbf_kernel(x, x, 1.0)
gp_mean = Kx @ np.linalg.solve(Kx + 40 * 1e-3 * np.eye(40), y)
assert np.allclose(krr_predict(x, a, x, 1.0), gp_mean), "It's the GP posterior mean with noise variance nλ"
dofs = [effective_dof(Kx, lam) for lam in (1e-8, 1e-4, 1e-2, 1.0)]
assert all(dofs[i] > dofs[i + 1] for i in range(3)) and 0 < dofs[-1] < dofs[0] <= 40, f"Effective degrees of freedom fall as λ grows: {np.round(dofs, 2)}"
assert dofs[1] < 15, "Even with little regularisation, a smooth kernel uses only a handful of directions"
Z = random_features(P, 20000, 1.0)
assert Z.shape == (30, 20000) and np.max(np.abs(Z @ Z.T - K)) < 0.05, f"20,000 random features approximate the kernel to within {np.max(np.abs(Z @ Z.T - K)):.3f}"
assert is_psd(np.ones((3, 3))), "Eigenvalues of exactly 0 are allowed, even if rounding makes them slightly negative"
assert abs(effective_dof(np.eye(4), 0.25) - 2) < 1e-12, "Each of the four eigenvalues contributes 1 / (1 + 4 × 0.25) = 1/2"
Z2 = random_features(P, 20000, 2.0)
assert np.max(np.abs(Z2 @ Z2.T - rbf_kernel(P, P, 2.0))) < 0.05, "A longer length-scale needs smaller frequencies: their standard deviation is 1/ell"
--- hint
For `rbf_kernel`, expand ‖a − b‖² = ‖a‖² + ‖b‖² − 2aᵀb with broadcasting, and clip tiny negative values from rounding before exponentiating.
:::

:::quiz
Q: What does the representer theorem guarantee for kernel ridge regression?
+ The best function is a weighted sum of kernels at the training points
- The fitted function passes through every training point, however noisy the data are
- The kernel matrix is invertible, whichever kernel and training points you choose
E: Components orthogonal to the span of k(xᵢ, ·) don't affect the predictions at the data but add to the norm, so the optimum has none. That holds even though the RKHS can have infinitely many dimensions.

Q: Why does a small RKHS norm imply a smooth function?
+ |f(x) − f(x′)| is at most ‖f‖ times the kernel distance between x and x′
- Because RKHS functions are polynomials, and a small norm keeps their degree low
- Because the kernel is always bounded by 1
E: This follows from the reproducing property and the Cauchy–Schwarz inequality. Functions with small norm can't change quickly between points the kernel considers similar.

Q: A Gram matrix has eigenvalues 9, 1, 0.1 and 0.01, and nλ = 1. What are the effective degrees of freedom?
= 1.5 ~ 0.01
E: 9/10 + 1/2 + 0.1/1.1 + 0.01/1.01 ≈ 0.900 + 0.500 + 0.091 + 0.010 ≈ 1.50. The fit really uses only one and a half directions.

Q: How do random Fourier features approximate a Gaussian kernel?
+ They use random cosines whose inner products average to it
- They keep the top eigenvectors of the Gram matrix, and drop the others
- They round the inputs to a grid, and look the kernel's values up in a table
E: The cosines' frequencies are sampled from the kernel's Fourier transform. By Bochner's theorem, a shift-invariant kernel is an expectation of cosines over a distribution of frequencies.

Q: Kernel ridge regression gives the same predictions as which other method with the same kernel?
+ The posterior mean of a Gaussian process
- k-nearest neighbours, weighted by the kernel's values
- A random forest
E: They agree when the Gaussian process's noise variance is σ² = nλ. Both compute K(K + σ²I)⁻¹y at the training points.
:::
