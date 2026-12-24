---
id: matrix-analysis
title: Matrix Analysis
summary: The linear algebra that theory papers assume. The spectral theorem and positive semidefinite matrices, Rayleigh quotients and power iteration, the SVD and best low-rank approximation, matrix norms and conditioning, how eigenvalues and eigenvectors move under perturbation, and the matrix calculus identities you'll keep meeting.
minutes: 28
xp: 130
tags: linear algebra, eigenvalues, svd, matrix norms, perturbation theory, mathematical maturity
added: 0.5.0
---

The Input Layer's linear algebra lessons covered what vectors, matrices and decompositions *are*. Research papers assume more: facts about how eigenvalues behave, which approximations are optimal, and how errors propagate. These facts appear everywhere from convergence proofs to PCA and LoRA.

## The spectral theorem and positive semidefinite matrices

Every real **symmetric** matrix can be written $A = Q \Lambda Q^\top$ with $Q$ orthogonal and $\Lambda$ diagonal. Its eigenvalues are real and its eigenvectors can be chosen orthonormal. Then the **quadratic form** splits into independent pieces:

$$x^\top A x = \sum_i \lambda_i\, (q_i^\top x)^2$$

$A$ is **positive semidefinite** (PSD, written $A \succeq 0$) when $x^\top A x \ge 0$ for every $x$. Equivalent conditions are that every eigenvalue is non-negative, or that $A = B^\top B$ for some $B$. Covariance matrices, Gram matrices of kernels and Hessians of convex functions are all PSD. Writing $A \preceq B$ means $B - A \succeq 0$. This **Loewner order** is how papers compare matrices, for example "the Hessian satisfies $\mu I \preceq \nabla^2 f \preceq L I$".

## Rayleigh quotients and power iteration

For symmetric $A$, the largest eigenvalue is the maximum of the **Rayleigh quotient**:

$$\lambda_{\max} = \max_{\|x\| = 1} x^\top A x$$

and the maximising $x$ is the top eigenvector. The **Courant–Fischer theorem** extends this to the $k$-th eigenvalue, as a maximum over $k$-dimensional subspaces of the minimum of the quotient within the subspace. PCA is exactly this: the direction of maximum variance $x^\top \Sigma x$ is the top eigenvector of the covariance.

**Power iteration** finds it with matrix–vector products alone: repeat $x \leftarrow Ax / \|Ax\|$. Expand the starting vector in the eigenbasis. Each step multiplies the $i$-th component by $\lambda_i$, so the error shrinks like $|\lambda_2 / \lambda_1|^t$. Fast when the **eigengap** is large, slow when it's small. Lanczos and randomised SVD are the industrial versions, and they power large-scale PCA and the Hessian eigenvalue estimates in loss-landscape papers.

## The SVD and the best low-rank approximation

Any matrix, square or not, has a **singular value decomposition** $A = U \Sigma V^\top$, with orthonormal columns in $U$ and $V$ and non-negative singular values $\sigma_1 \ge \sigma_2 \ge \dots$ on the diagonal of $\Sigma$. The singular values are the square roots of the eigenvalues of $A^\top A$.

The **Eckart–Young–Mirsky theorem**: keeping the top $k$ singular values and vectors gives the *best* rank-$k$ approximation $A_k$, in both the spectral and the Frobenius norm, and the errors are known exactly:

$$\|A - A_k\|_2 = \sigma_{k+1}, \qquad \|A - A_k\|_F = \sqrt{\textstyle\sum_{i > k} \sigma_i^2}$$

This is the justification for PCA, for compressing layers, and for the intuition behind LoRA: if a weight update's singular values decay quickly, a low-rank update loses little.

The SVD also gives the **pseudo-inverse** $A^+ = V \Sigma^+ U^\top$, where $\Sigma^+$ inverts the non-zero singular values. $A^+ b$ is the **minimum-norm** least-squares solution. Gradient descent started from zero converges to exactly this solution on underdetermined least squares, because its updates never leave the row space of $A$. That's the simplest case of implicit bias.

## Norms and conditioning

Three matrix norms appear constantly, and all three are functions of the singular values:
- **Spectral**: $\|A\|_2 = \sigma_1$, the most $A$ can stretch a vector. It controls Lipschitz constants.
- **Frobenius**: $\|A\|_F = \sqrt{\sum_i \sigma_i^2}$, the entrywise Euclidean norm. Weight decay penalises it.
- **Nuclear**: $\|A\|_* = \sum_i \sigma_i$. It's the convex surrogate for rank used in matrix completion, and it's dual to the spectral norm.

For a matrix of rank $r$, $\|A\|_2 \le \|A\|_F \le \sqrt{r}\,\|A\|_2$.

The **condition number** $\kappa(A) = \sigma_{\max} / \sigma_{\min}$ measures how much $A$ can amplify relative errors. If $Ax = b$ and the right-hand side changes by $\delta b$, then

$$\frac{\|\delta x\|}{\|x\|} \le \kappa(A)\, \frac{\|\delta b\|}{\|b\|}$$

A rule of thumb: with $\kappa \approx 10^k$ you lose about $k$ digits of accuracy, which matters a great deal in float16. The same number governs optimisation. Gradient descent on a quadratic needs a number of steps proportional to $\kappa$ for each extra digit of accuracy, as the next module proves.

## How eigenvalues and eigenvectors move

Data is noisy, so you compute the spectrum of $A + E$ rather than of $A$. How far can it move?
- **Eigenvalues are stable.** Weyl's inequality says each eigenvalue of a symmetric matrix moves by at most the perturbation's spectral norm: $|\lambda_i(A + E) - \lambda_i(A)| \le \|E\|_2$.
- **Eigenvectors are stable only when separated.** The Davis–Kahan theorem bounds the angle $\theta$ between the top eigenvectors of $A$ and $A + E$. A convenient version, from Yu and others (2015), is:

$$\sin\theta \le \frac{2\,\|E\|_2}{\lambda_1 - \lambda_2}$$

When the eigengap $\lambda_1 - \lambda_2$ is tiny, a tiny perturbation can rotate the top eigenvector completely. Two PCA components with nearly equal variance are essentially arbitrary, and so are spectral-clustering embeddings when the gap is small. Before interpreting a principal component, check the gap.

## Matrix calculus identities

These come up whenever you differentiate a loss with respect to a matrix:
- $\nabla_x\, x^\top A x = (A + A^\top)x$, and $\nabla_X \operatorname{tr}(AX) = A^\top$.
- $\nabla_X \log\det X = X^{-\top}$, used in Gaussian likelihoods and normalising flows.
- $d(X^{-1}) = -X^{-1}(dX)X^{-1}$.
- The trace is cyclic: $\operatorname{tr}(ABC) = \operatorname{tr}(CAB)$. A scalar equals its own trace, so $x^\top A x = \operatorname{tr}(A\,x x^\top)$.
- $\operatorname{vec}(AXB) = (B^\top \otimes A)\operatorname{vec}(X)$, the identity behind Kronecker-factored optimisers such as K-FAC and Shampoo.

The **Woodbury identity** trades a large inverse for a small one:

$$(A + UCV)^{-1} = A^{-1} - A^{-1}U M^{-1} V A^{-1}$$

where $M = C^{-1} + V A^{-1} U$. If $A$ is easy to invert and $U$ has few columns, $M$ is small. Gaussian processes, kernel methods with low-rank approximations and online least squares all use it.

:::exercise
id: matrix-analysis
title: Spectra, low rank and perturbations
--- prompt
Implement the following, using NumPy:

- `power_iteration(A, iters=500, seed=0)` starts from a random unit vector (`np.random.default_rng(seed).normal(size=n)`, normalised) and repeats $x \leftarrow Ax/\|Ax\|$. It returns `(rayleigh, x)` with $\text{rayleigh} = x^\top A x$.
- `best_rank_k(A, k)` returns the rank-`k` truncation of the SVD (use `np.linalg.svd(A, full_matrices=False)`).
- `predicted_errors(A, k)` returns the Eckart–Young errors `(spectral, frobenius)` for that truncation, computed from the singular values alone.
- `condition_number(A)` returns $\sigma_{\max}/\sigma_{\min}$.
- `weyl_shift(A, E)` returns the largest change in any eigenvalue between the symmetric matrices $A$ and $A + E$. Compare the sorted eigenvalues from `np.linalg.eigvalsh`.
- `top_vector_sin(A, E)` returns $\sin\theta$ for the angle between the top eigenvectors of $A$ and $A + E$. Since $\cos\theta = |u^\top v|$, $\sin\theta = \sqrt{1 - (u^\top v)^2}$.
- `davis_kahan_bound(A, E)` returns $2\|E\|_2 / (\lambda_1 - \lambda_2)$ for $A$.
--- starter
import numpy as np

def power_iteration(A, iters=500, seed=0):
    x = np.random.default_rng(seed).normal(size=A.shape[0])
    x /= np.linalg.norm(x)
    return float(x @ A @ x), x

def best_rank_k(A, k):
    return A[:, :k] @ A[:k, :] if k < min(A.shape) else A

def predicted_errors(A, k):
    return 0.0, 0.0

def condition_number(A):
    w = np.linalg.eigvalsh(A)
    return float(w[-1] / w[0])

def weyl_shift(A, E):
    return 0.0

def top_vector_sin(A, E):
    return 0.0

def davis_kahan_bound(A, E):
    return float("inf")
--- solution
import numpy as np

def power_iteration(A, iters=500, seed=0):
    x = np.random.default_rng(seed).normal(size=A.shape[0])
    x /= np.linalg.norm(x)
    for _ in range(iters):
        y = A @ x
        x = y / np.linalg.norm(y)
    return float(x @ A @ x), x

def best_rank_k(A, k):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k]

def predicted_errors(A, k):
    s = np.linalg.svd(A, compute_uv=False)
    spectral = float(s[k]) if k < len(s) else 0.0
    return spectral, float(np.sqrt(np.sum(s[k:] ** 2)))

def condition_number(A):
    s = np.linalg.svd(A, compute_uv=False)
    return float(s[0] / s[-1])

def weyl_shift(A, E):
    return float(np.max(np.abs(np.linalg.eigvalsh(A + E) - np.linalg.eigvalsh(A))))

def top_vector_sin(A, E):
    u = np.linalg.eigh(A)[1][:, -1]
    v = np.linalg.eigh(A + E)[1][:, -1]
    return float(np.sqrt(max(0.0, 1 - (u @ v) ** 2)))

def davis_kahan_bound(A, E):
    w = np.linalg.eigvalsh(A)
    return float(2 * np.linalg.norm(E, 2) / (w[-1] - w[-2]))
--- tests
import numpy as np
rng = np.random.default_rng(1)
Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
A = Q @ np.diag([5.0, 3.0, 2.0, 1.0, 0.5, 0.1]) @ Q.T
lam, x = power_iteration(A)
assert abs(lam - 5.0) < 1e-9 and abs(abs(x @ Q[:, 0]) - 1) < 1e-9, f"Power iteration finds λ = 5 and its eigenvector; got {lam:.6f}"
lam_few, _ = power_iteration(A, iters=5)
assert 4.0 < lam_few < 5.0, "After a few steps it's still short, by roughly (3/5)^(2t)"
M = rng.normal(size=(8, 5))
for k in (1, 2, 4):
    B = best_rank_k(M, k)
    assert np.linalg.matrix_rank(B) == k, "The truncation has rank k"
    spec, frob = predicted_errors(M, k)
    assert abs(np.linalg.norm(M - B, 2) - spec) < 1e-9 and abs(np.linalg.norm(M - B) - frob) < 1e-9, "The errors match Eckart–Young exactly"
    for _ in range(20):
        other = rng.normal(size=(8, k)) @ rng.normal(size=(k, 5))
        assert np.linalg.norm(M - other) >= frob, "No other rank-k matrix does better"
assert predicted_errors(M, 5) == (0.0, 0.0), "Keeping every singular value is exact"
assert abs(condition_number(A) - 50) < 1e-9, "σ_max/σ_min = 5/0.1"
assert abs(condition_number(np.array([[1.0, 0.0], [0.0, -4.0]])) - 4) < 1e-12, "Use singular values: negative eigenvalues still have positive singular values"
for _ in range(20):
    E = rng.normal(scale=0.3, size=(6, 6))
    E = (E + E.T) / 2
    assert weyl_shift(A, E) <= np.linalg.norm(E, 2) + 1e-12, "Weyl: no eigenvalue moves further than ‖E‖₂"
    assert top_vector_sin(A, E) <= davis_kahan_bound(A, E), "Davis–Kahan bounds the rotation"
close = Q @ np.diag([1.0, 0.99, 0.5, 0.4, 0.3, 0.2]) @ Q.T
E = 0.02 * (np.outer(Q[:, 1], Q[:, 1]) - np.outer(Q[:, 0], Q[:, 0]))
assert weyl_shift(close, E) <= 0.02 + 1e-12, "The eigenvalues move by at most 0.02"
assert top_vector_sin(close, E) > 0.99, "With a gap of 0.01, a 0.02 nudge swaps the top two directions: the top eigenvector turns by 90°"
assert abs(weyl_shift(np.diag([1.0, 5.0]), np.diag([-4.0, 1.0])) - 4) < 1e-12, "The eigenvalues move from 1 and 5 to -3 and 6: the largest change is 4, downwards"
c30, s30 = np.cos(np.pi / 6), np.sin(np.pi / 6)
flat, turned = np.diag([1.0, 0.0]), np.outer([c30, s30], [c30, s30])
assert abs(top_vector_sin(flat, turned - flat) - 0.5) < 1e-9, "The top eigenvector turns by 30°, and sin 30° = 0.5"
nudge = np.array([[0, 0.3, 0], [0.3, 0, 0.4], [0, 0.4, 0]])
assert abs(davis_kahan_bound(np.diag([1.0, 5.0, 3.0]), nudge) - 0.5) < 1e-12, "‖E‖₂ = 0.5 and the top two eigenvalues are 5 and 3, so the bound is 2 × 0.5 / 2"
--- hint
`np.linalg.eigh` returns eigenvalues in ascending order, so the top eigenvector is the last column. For `predicted_errors`, the k-th singular value in Python's zero-based indexing is `s[k]`, which is σ with index k + 1 in the maths.
:::

:::quiz
Q: A 100 × 50 matrix has singular values 10, 5, 2, 1 and 0.5, followed by zeros. What is the Frobenius error of its best rank-2 approximation?
= 2.291 ~ 0.005
E: √(2² + 1² + 0.5²) = √5.25 ≈ 2.29, by Eckart–Young.

Q: Two principal components have variances 4.01 and 4.00. A colleague interprets the first component's loadings. What's the problem?
+ With so small a gap, noise can turn that component a long way
- The first component always has smaller loadings than the second one does
- PCA requires the variances of its components to differ by a factor of two
E: Davis–Kahan: the eigenvector's stability is governed by ‖E‖ divided by the gap. The two-dimensional subspace they span is stable; the individual directions aren't. So the loadings aren't meaningful on their own.

Q: Which statement about a symmetric matrix A is equivalent to A being positive semidefinite?
+ All its eigenvalues are non-negative
- All its entries are non-negative
- Its determinant is non-negative
E: Non-negative entries and a non-negative determinant are neither necessary nor sufficient. diag(−1, −1) has determinant 1.

Q: Power iteration is run on a matrix with eigenvalues 10, 9 and 1. Roughly what fraction of the error in the second direction remains after 10 steps?
= 0.349 ~ 0.01
E: The error ratio shrinks like |λ₂/λ₁|^t = 0.9¹⁰ ≈ 0.35. A small gap makes power iteration slow.

Q: What does the condition number κ(A) = 10⁶ mean when solving Ax = b?
+ Relative errors in b can be amplified up to a million times in x
- The solution has a million entries, so it takes a million steps to compute
- A has rank 10⁶
E: In float32, with about 7 significant digits, you may have only one correct digit left.
:::
