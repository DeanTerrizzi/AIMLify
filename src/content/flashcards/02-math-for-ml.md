---
id: math-for-ml
title: Maths for ML
description: Linear algebra, calculus and optimisation facts that come up again and again.
icon: Sigma
---

Q: FLOPs to multiply an $m \times k$ matrix by a $k \times n$ matrix
A: About $2mkn$: one multiply and one add per term of each of the $mn$ dot products.

Q: Dot product and cosine similarity
A: $a \cdot b = \lVert a\rVert\,\lVert b\rVert\cos\theta$, so $\cos\theta = \frac{a \cdot b}{\lVert a\rVert\,\lVert b\rVert}$. For unit-normalised embeddings, the dot product is the cosine similarity.

Q: Eigenvector and eigenvalue
A: $Av = \lambda v$: a direction the matrix only stretches, by factor $\lambda$. A symmetric matrix has real eigenvalues and orthogonal eigenvectors.

Q: Singular value decomposition
A: $A = U\Sigma V^\top$, with orthonormal $U$ and $V$ and non-negative singular values on the diagonal of $\Sigma$. Every matrix has one.

Q: Eckart–Young theorem
A: The best rank-$k$ approximation of a matrix (in Frobenius or spectral norm) keeps its top $k$ singular values and vectors. It's the basis of PCA and low-rank compression.

Q: Relationship between PCA and the SVD
A: The principal components are the right singular vectors of the centred data matrix, and each component's variance is $\sigma_i^2/(n - 1)$.

Q: The chain rule for a composition $f(g(x))$
A: $\frac{\d f}{\d x} = f'(g(x))\,g'(x)$. Backpropagation applies it through the computation graph, reusing intermediate results.

Q: Gradient of $\lVert Xw - y\rVert^2$
A: $2X^\top(Xw - y)$. Setting it to zero gives the normal equations $X^\top X w = X^\top y$.

Q: Gradient of softmax cross-entropy with respect to the logits
A: $p - y$: predicted probabilities minus the one-hot target.

Q: Derivative of the sigmoid
A: $\sigma'(x) = \sigma(x)(1 - \sigma(x))$, at most $\tfrac14$ (at $x = 0$).

Q: Convex function
A: $f(\lambda a + (1-\lambda)b) \le \lambda f(a) + (1-\lambda) f(b)$: the chord lies above the graph. Every local minimum is global. Linear and logistic regression losses are convex; neural network losses are not.

Q: Largest stable gradient descent step on a quadratic with Hessian eigenvalues $\lambda_i$
A: $\eta < 2/\lambda_{\max}$. The condition number $\lambda_{\max}/\lambda_{\min}$ sets how slowly the flattest direction converges.

Q: Newton's method update
A: $x \leftarrow x - H^{-1}\nabla f$. It solves quadratics in one step but needs the Hessian, which is impractical for large networks.

Q: The log-sum-exp trick
A: $\log\sum_i e^{z_i} = m + \log\sum_i e^{z_i - m}$ with $m = \max_i z_i$. It prevents overflow in softmax and cross-entropy computations.

Q: Jacobian
A: The matrix of all first partial derivatives of a vector function, $J_{ij} = \partial f_i/\partial x_j$. Backpropagation computes vector–Jacobian products without ever forming full Jacobians.
