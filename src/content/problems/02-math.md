---
topic: math
---

:::problem
id: math-matmul-flops
title: FLOPs of a Matrix Multiply
difficulty: 1
tags: linear algebra, flops
answer: 2*32*64*128
tolerance: 0
source: AIMLify
--- prompt
How many floating-point operations (count multiplies and adds separately) does it take to multiply a $32 \times 64$ matrix by a $64 \times 128$ matrix?
--- hint
Each output entry is a dot product of length 64.
--- solution
The result is $32 \times 128$, and each entry needs 64 multiplies and (about) 64 adds:
$$2 \times 32 \times 64 \times 128 = 524{,}288 \text{ FLOPs}.$$
The rule $2mnk$ for an $m \times k$ by $k \times n$ product is the basis of every FLOP estimate for neural networks.
:::

:::problem
id: math-least-squares-gradient
title: Gradient of the Squared Error
difficulty: 1
tags: calculus, gradients, linear regression
source: Classic
--- prompt
What is the gradient of $f(w) = \lVert Xw - y \rVert^2$ with respect to $w$?
--- choices
+ $2X^\top(Xw - y)$
- $2(Xw - y)X$
- $X^\top X w$
- $2X(Xw - y)^\top$
--- hint
Expand $f(w) = w^\top X^\top X w - 2y^\top X w + y^\top y$ and differentiate each term.
--- solution
Expanding, $\nabla_w f = 2X^\top X w - 2X^\top y = 2X^\top(Xw - y)$. Setting it to zero gives the normal equations $X^\top X w = X^\top y$. Check shapes: $X^\top$ is $d \times n$ and $Xw - y$ is $n \times 1$, so the gradient is $d \times 1$, like $w$.
:::

:::problem
id: math-softmax-ce-gradient
title: Gradient of Softmax Cross-Entropy
difficulty: 2
tags: calculus, softmax, cross-entropy
source: Classic
--- prompt
For logits $z$, softmax probabilities $p$ and a one-hot target $y$, what is the gradient of the cross-entropy loss $L = -\sum_k y_k \log p_k$ with respect to $z$?
--- choices
- $y - p$
+ $p - y$
- $p(1 - p)$
- $-y / p$
--- hint
Write $L = -z_c + \log\sum_k e^{z_k}$ for the true class $c$.
--- solution
With $L = -z_c + \log\sum_k e^{z_k}$, the derivative with respect to $z_j$ is $-\mathbb 1[j = c] + \frac{e^{z_j}}{\sum_k e^{z_k}} = p_j - y_j$. The gradient is simply "predicted minus target", which is why softmax and cross-entropy are fused in practice: the combination is cheap and numerically stable.
:::

:::problem
id: math-sigmoid-vanishing
title: Ten Sigmoids Deep
difficulty: 2
tags: calculus, vanishing gradients, sigmoid
answer: 0.25^10
tolerance: 1%
source: AIMLify
--- prompt
The sigmoid's derivative is $\sigma'(x) = \sigma(x)(1 - \sigma(x))$. Backpropagating through 10 sigmoid activations multiplies the gradient by 10 such derivatives (ignoring the weights). What is the **largest possible** value of that product?
--- hint
Where is $\sigma(x)(1 - \sigma(x))$ largest?
--- solution
$\sigma(x)(1 - \sigma(x))$ is maximised at $x = 0$, where $\sigma = \tfrac12$, giving $\tfrac14$. The product is at most $0.25^{10} \approx 9.5 \times 10^{-7}$. Even in the best case the gradient shrinks a millionfold: the vanishing-gradient problem that ReLU activations, careful initialisation and residual connections address.
:::

:::problem
id: math-gd-max-lr
title: The Largest Stable Learning Rate
difficulty: 2
tags: optimisation, eigenvalues, gradient descent
answer: 2/3
tolerance: 0.5%
source: Classic
--- prompt
Gradient descent minimises $f(w) = \tfrac12 w^\top A w$ with
$$A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}.$$
What is the largest learning rate below which gradient descent converges from every starting point?
--- hint
Each step multiplies the component along eigenvector $i$ by $(1 - \eta\lambda_i)$.
--- solution
The eigenvalues of $A$ are 3 and 1. Convergence needs $|1 - \eta\lambda_i| < 1$ for both, i.e. $\eta < 2/\lambda_{\max} = 2/3$. The ratio $\lambda_{\max}/\lambda_{\min} = 3$ is the condition number: the larger it is, the more slowly the flat direction converges at a learning rate that keeps the steep direction stable.
:::

:::problem
id: math-lora-fraction
title: How Small Is LoRA?
difficulty: 1
tags: low rank, lora, parameters
answer: 2*16/4096
tolerance: 0.5%
source: AIMLify
--- prompt
LoRA adapts a $4096 \times 4096$ weight matrix by adding $BA$, where $B$ is $4096 \times 16$ and $A$ is $16 \times 4096$. What fraction of the original matrix's parameter count does the adapter add?
--- hint
Count the entries of $A$ and $B$ and divide by $4096^2$.
--- solution
The adapter has $2 \times 4096 \times 16 = 131{,}072$ parameters, against $4096^2 \approx 16.8$ million: a fraction of $2r/d = 32/4096 \approx 0.0078$, under 1%. That's why LoRA cuts optimiser memory so dramatically.
:::

:::problem
id: math-svd-truncation
title: Error of the Best Rank-2 Approximation
difficulty: 2
tags: svd, low rank, eckart-young
answer: sqrt(5)
tolerance: 0.5%
source: Classic
--- prompt
A matrix has singular values 10, 5, 2 and 1. What is the Frobenius-norm error of its best rank-2 approximation?
--- hint
The Eckart–Young theorem says the best rank-$k$ approximation keeps the top $k$ singular values.
--- solution
The best rank-2 approximation keeps 10 and 5 and drops 2 and 1. The Frobenius error is the root of the sum of squares of the dropped singular values: $\sqrt{2^2 + 1^2} = \sqrt5 \approx 2.24$.
:::

:::problem
id: math-chain-rule
title: A Chain Rule Warm-Up
difficulty: 1
tags: calculus, chain rule
answer: 24
tolerance: 0
source: AIMLify
--- prompt
Let $f(x) = (3x + 1)^2$. What is $f'(1)$?
--- hint
Outer function $u^2$, inner function $u = 3x + 1$.
--- solution
By the chain rule, $f'(x) = 2(3x + 1) \cdot 3$. At $x = 1$: $2 \times 4 \times 3 = 24$. Backpropagation is this rule applied systematically through a computation graph.
:::

:::problem
id: math-nonconvex-loss
title: Which Loss Is Not Convex?
difficulty: 1
tags: convexity, optimisation
source: AIMLify
--- prompt
Which of these training objectives is **not** convex in the model's parameters?
--- choices
- Mean squared error of a linear regression model
- Logistic loss of a logistic regression model
- Ridge-regularised least squares
+ Mean squared error of a neural network with one hidden layer
--- hint
Swapping two hidden units gives a different parameter vector with exactly the same loss.
--- solution
The first three are convex, so any local minimum is global. A neural network's loss is not convex: permuting hidden units produces many equivalent minima, and averaging two of them generally gives a worse network, which violates convexity. Training still works well in practice thanks to overparameterisation and good optimisers, but guarantees from convex optimisation don't apply.
:::

:::problem
id: math-cosine-similarity
title: Cosine Similarity by Hand
difficulty: 1
tags: vectors, embeddings, similarity
answer: 4/(3*sqrt(5))
tolerance: 0.5%
source: AIMLify
--- prompt
What is the cosine similarity between the embeddings $a = (1, 2, 2)$ and $b = (2, 0, 1)$?
--- hint
$\cos\theta = \frac{a \cdot b}{\lVert a\rVert\,\lVert b\rVert}$.
--- solution
$a \cdot b = 2 + 0 + 2 = 4$, $\lVert a\rVert = 3$ and $\lVert b\rVert = \sqrt5$, so
$$\cos\theta = \frac{4}{3\sqrt5} \approx 0.596.$$
:::

:::problem
id: math-newton-step
title: One Newton Step
difficulty: 2
tags: optimisation, newton's method, second order
answer: 2
tolerance: 0
source: AIMLify
--- prompt
Minimise $f(x) = x^2 - 4x$ with Newton's method, $x \leftarrow x - f'(x)/f''(x)$, starting from $x_0 = 10$. Where are you after one step?
--- hint
$f'(x) = 2x - 4$ and $f''(x) = 2$.
--- solution
$x_1 = 10 - (2 \cdot 10 - 4)/2 = 10 - 8 = 2$, which is the exact minimiser. Newton's method solves any quadratic in one step because it uses the curvature. For neural networks the Hessian is far too large to invert, so optimisers like Adam rescale each weight by the size of its recent gradients instead, a cheap and only rough stand-in for curvature.
:::

:::problem
id: math-logdet-gradient
title: Gradient of the Log-Determinant
difficulty: 4
tags: matrix calculus, gaussians, likelihood
source: Classic
--- prompt
For an invertible matrix $X$ with positive determinant, what is $\nabla_X \log\det X$? (It appears whenever you fit a Gaussian's covariance by maximum likelihood.)
--- choices
+ $X^{-\top}$
- $\det(X)\,X^{-\top}$
- $\operatorname{tr}(X)\,I$
- $X^\top$
--- hint
Use Jacobi's formula: $d(\det X) = \det X \cdot \operatorname{tr}(X^{-1}\,dX)$.
--- solution
This is the inverse transpose, which is just $X^{-1}$ when $X$ is symmetric. By Jacobi's formula, $d \log\det X = \operatorname{tr}(X^{-1}\,dX)$, and $\operatorname{tr}(A^\top dX)$ corresponds to the gradient $A$, so $\nabla_X \log\det X = X^{-\top}$. In the Gaussian log-likelihood, combining this with the gradient of the quadratic term gives the familiar result that the MLE of the covariance is the sample covariance.
:::
