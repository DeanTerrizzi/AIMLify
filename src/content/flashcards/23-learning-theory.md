---
id: learning-theory
title: Learning Theory & Optimisation
description: Concentration, PAC and VC, Rademacher and PAC-Bayes, kernels, the NTK and convergence rates.
icon: Infinity
---

Q: Markov, Chebyshev and Hoeffding
A: Markov: $P(X \ge a) \le \E[X]/a$ for $X \ge 0$. Chebyshev: $P(|X - \mu| \ge k\sigma) \le 1/k^2$. Hoeffding: the mean of $n$ independent variables in $[0, 1]$ strays from its expectation by $t$ or more with probability at most $2e^{-2nt^2}$.

Q: Union bound
A: $P(\bigcup_i A_i) \le \sum_i P(A_i)$. It turns a guarantee for one hypothesis into one for a finite class, at the cost of a $\ln|H|$ term.

Q: PAC learning
A: A class is PAC-learnable if, for any $\varepsilon$ and $\delta$, enough samples give a hypothesis with error at most $\varepsilon$ with probability at least $1 - \delta$: "probably approximately correct".

Q: Sample complexity of a finite class (realisable case)
A: $n \ge (\ln|H| + \ln(1/\delta))/\varepsilon$ examples ensure that any hypothesis consistent with them has error at most $\varepsilon$, with probability at least $1 - \delta$.

Q: VC dimension
A: The size of the largest set of points the class can shatter (label in every possible way). Linear classifiers with a bias in $\mathbb{R}^d$ have VC dimension $d + 1$.

Q: Rademacher complexity
A: How well the class can correlate with random ±1 labels on your sample. The generalisation gap is at most about twice it plus a $\sqrt{\ln(1/\delta)/n}$ term, and unlike VC dimension it depends on the data.

Q: Why classic bounds fail for deep networks
A: Networks can fit random labels, so bounds that hold uniformly over the whole class are vacuous. Explanations focus on the particular solution found: norms, margins, flatness, compressibility and PAC-Bayes.

Q: The shape of a PAC-Bayes bound
A: For any posterior $Q$ over hypotheses, the expected test error is at most the expected training error plus a term of order $\sqrt{(D_{KL}(Q \parallel P) + \ln(n/\delta))/n}$, where the prior $P$ is fixed before seeing the data.

Q: Double descent
A: Test error rises as model size approaches the point where it can just fit the training data, then falls again beyond it. Label noise sharpens the peak; regularisation can remove it.

Q: Implicit regularisation of gradient descent
A: On underdetermined least squares started from zero, gradient descent converges to the minimum-norm solution. More generally, the optimiser chooses among the many solutions that fit the data.

Q: The kernel trick
A: An algorithm that only uses inner products can replace $x^\top x'$ with $k(x, x')$, working in a high- or infinite-dimensional feature space without ever computing it.

Q: What makes a valid kernel?
A: It's symmetric, and every Gram matrix it produces is positive semidefinite (Mercer's condition). Sums, products and positive multiples of kernels are kernels.

Q: Representer theorem
A: For a regularised loss over an RKHS, the minimiser is a weighted sum of kernels at the training points, $f(x) = \sum_i \alpha_i k(x_i, x)$, so an infinite-dimensional problem becomes an $n$-dimensional one.

Q: Neural tangent kernel
A: In the infinite-width limit with NTK scaling, gradient descent on a network behaves like kernel regression with a fixed kernel, because the weights barely move. It explains convergence, but not feature learning.

Q: Convergence rates of gradient descent
A: Convex and $L$-smooth: $O(1/T)$. Strongly convex: linear, at a rate set by the condition number $\kappa = L/\mu$. Nesterov momentum improves these to $O(1/T^2)$ and a dependence on $\sqrt\kappa$.

Q: SGD convergence rates
A: Convex with bounded gradients: $O(1/\sqrt{T})$; strongly convex: $O(1/T)$, both with decaying step sizes. Gradient noise rules out linear convergence unless the variance is reduced (SVRG, growing batches).

Q: KKT conditions
A: Stationarity of the Lagrangian, primal and dual feasibility, and complementary slackness. Under convexity and a constraint qualification they characterise the optimum; an SVM's support vectors come from complementary slackness.

Q: Jensen's inequality
A: For convex $f$: $f(\E[X]) \le \E[f(X)]$, and the reverse for concave $f$. It gives the ELBO, the non-negativity of KL divergence, and the AM–GM inequality.

Q: Cross-entropy, entropy and KL
A: $H(p, q) = H(p) + D_{KL}(p \parallel q)$. Since $H(p)$ is fixed by the data, minimising cross-entropy over the model $q$ is the same as minimising KL from the data distribution to the model.

Q: Mutual information
A: $I(X; Y) = H(X) - H(X \mid Y) = D_{KL}(p(x, y) \parallel p(x)p(y))$: how much knowing one variable reduces uncertainty about the other. Zero exactly when they're independent.
