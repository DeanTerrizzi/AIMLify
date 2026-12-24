---
topic: theory
---

:::problem
id: th-markov
title: Markov's Inequality
difficulty: 1
tags: concentration, markov inequality
answer: 2/10
tolerance: 0.001
source: Classic
added: 0.5.0
--- prompt
A non-negative random variable has mean 2. What is the best upper bound Markov's inequality gives on $P(X \ge 10)$?
--- hint
$P(X \ge a) \le E[X]/a$.
--- solution
$2/10 = 0.2$. Markov needs only non-negativity and a mean, so it's weak, but it's the starting point for the stronger bounds: applying it to $(X - \mu)^2$ gives Chebyshev, and to $e^{\lambda X}$ gives Chernoff bounds.
:::

:::problem
id: th-chebyshev
title: Chebyshev's Inequality
difficulty: 1
tags: concentration, chebyshev inequality
answer: 1/9
tolerance: 0.001
source: Classic
added: 0.5.0
--- prompt
A random variable has mean 0 and variance 1. What upper bound does Chebyshev's inequality give on $P(|X| \ge 3)$?
--- hint
$P(|X - \mu| \ge k\sigma) \le 1/k^2$.
--- solution
$1/9 \approx 0.11$. For a Gaussian the true probability is about 0.0027, so Chebyshev is very loose for light-tailed variables. Its strength is that it holds for any distribution with finite variance.
:::

:::problem
id: th-hoeffding-width
title: How Precise Is an Accuracy Estimate?
difficulty: 2
tags: concentration, hoeffding, evaluation
answer: sqrt(ln(2/0.05)/(2*10000))
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A classifier is evaluated on 10,000 independent test examples. By Hoeffding's inequality, $P(|\hat p - p| \ge t) \le 2e^{-2nt^2}$. What is the smallest $t$ that holds with probability at least 95%?
--- hint
Set $2e^{-2nt^2} = 0.05$ and solve for $t$.
--- solution
$t = \sqrt{\ln(40) / 20{,}000} \approx 0.0136$, about 1.4 percentage points. The normal approximation for an accuracy near 0.9 gives a narrower interval (about 0.6 points), because Hoeffding ignores the variance; Bernstein-type bounds use it.
:::

:::problem
id: th-finite-class-pac
title: Samples for a Finite Hypothesis Class
difficulty: 3
tags: pac learning, sample complexity, union bound
answer: 231
tolerance: 1
source: Classic
added: 0.5.0
--- prompt
A finite class contains 1,000 hypotheses, one of which is perfect (the realisable case). Any hypothesis consistent with $n \ge (\ln|H| + \ln(1/\delta))/\varepsilon$ examples has error at most $\varepsilon$ with probability at least $1 - \delta$. How many examples guarantee error at most 0.05 with probability 0.99?
--- hint
$\ln 1000 \approx 6.91$ and $\ln 100 \approx 4.61$.
--- solution
$(6.91 + 4.61) / 0.05 \approx 230.3$, so 231 examples. The class size enters only through its logarithm, thanks to the union bound, and the realisable case gives a $1/\varepsilon$ rate; without a perfect hypothesis, the rate becomes $1/\varepsilon^2$.
:::

:::problem
id: th-vc-halfspaces
title: VC Dimension of Linear Classifiers
difficulty: 2
tags: vc dimension, linear classifiers
answer: 3 + 1
tolerance: 0
source: Classic
added: 0.5.0
--- prompt
What is the VC dimension of linear classifiers with a bias term, $\mathrm{sign}(w^\top x + b)$, on inputs in $\mathbb{R}^3$?
--- hint
In the plane, any 3 points in general position can be shattered by a line, but no set of 4 can.
--- solution
$d + 1 = 4$. The VC dimension of halfspaces grows with the input dimension, which is why classic VC bounds look hopeless for very high-dimensional data, and why margin-based bounds, which don't depend on the dimension, were such an advance.
:::

:::problem
id: th-vc-intervals
title: VC Dimension of Intervals
difficulty: 2
tags: vc dimension, shattering
answer: 2
tolerance: 0
source: Classic
added: 0.5.0
--- prompt
A hypothesis labels points on the real line positive if they lie inside an interval $[a, b]$, and negative otherwise. What is the VC dimension of this class?
--- hint
Try to label three points $x_1 < x_2 < x_3$ as positive, negative, positive.
--- solution
Any two points can be labelled every way (an interval can cover neither, either or both), but for three ordered points, no interval can include the outer two without the middle one. So the VC dimension is 2.
:::

:::problem
id: th-more-data
title: How the Generalisation Gap Shrinks
difficulty: 2
tags: generalisation bounds, sample size
source: AIMLify
added: 0.5.0
--- prompt
A uniform convergence bound says the gap between test and training error is at most about $\sqrt{C/n}$, where $C$ measures the class's complexity. By how much does quadrupling the training data shrink the bound?
--- choices
+ It halves it
- It quarters it
- It shrinks it by a factor of 16
- It doesn't change it
--- hint
$\sqrt{C/(4n)} = \frac{1}{2}\sqrt{C/n}$.
--- solution
The square root means diminishing returns: each halving of the gap costs four times the data. The same $1/\sqrt{n}$ rate appears in standard errors of averages, which is no coincidence: both come from concentration of sums of independent terms.
:::

:::problem
id: th-sgd-rates
title: SGD Rates for Convex Problems
difficulty: 3
tags: sgd, convergence rates, convexity
source: AIMLify
added: 0.5.0
--- prompt
For SGD on a convex problem with bounded gradients, which pair of rates for the expected suboptimality after $T$ steps (with suitable step sizes) is correct?
--- choices
+ $O(1/\sqrt{T})$ in general, and $O(1/T)$ when the objective is strongly convex
- $O(1/T)$ in general, and linear convergence when strongly convex
- $O(1/T^2)$ in both cases
- $O(e^{-T})$ in both cases
--- hint
Gradient noise doesn't vanish at the optimum, so step sizes must shrink.
--- solution
Noisy gradients force decaying step sizes, which slows SGD compared with full-batch gradient descent: $1/\sqrt{T}$ with steps $\propto 1/\sqrt{t}$, and $1/T$ with strong convexity and steps $\propto 1/t$. These rates match lower bounds for stochastic first-order methods, so SGD is optimal in that sense, and each step is far cheaper than a full gradient.
:::

:::problem
id: th-gd-contraction
title: Gradient Descent on an Ill-Conditioned Quadratic
difficulty: 3
tags: gradient descent, condition number, convergence
answer: 99/101
tolerance: 0.1%
source: AIMLify
added: 0.5.0
--- prompt
Gradient descent minimises a quadratic whose Hessian has eigenvalues 1 and 100, with the best fixed step size $2/(L + \mu)$. By what factor does the distance to the minimum shrink per step, at worst? It's $(\kappa - 1)/(\kappa + 1)$.
--- hint
$\kappa = L/\mu = 100$.
--- solution
$99/101 \approx 0.980$, so about 50 steps to shrink the error by $e$. The step size is limited by the steepest direction, so progress along the flattest one crawls. Preconditioning, momentum and adaptive methods all attack this gap.
:::

:::problem
id: th-heavy-ball-rate
title: What Momentum Buys on a Quadratic
difficulty: 3
tags: momentum, acceleration, condition number
answer: (10-1)/(10+1)
tolerance: 0.1%
source: AIMLify
added: 0.5.0
--- prompt
On the same quadratic with $\kappa = 100$, heavy-ball momentum with optimal settings shrinks the error by a factor of $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ per step. What is that factor?
--- hint
$\sqrt{100} = 10$.
--- solution
$9/11 \approx 0.818$: about 5 steps per factor of $e$, against about 50 without momentum. Replacing $\kappa$ by $\sqrt\kappa$ is the essence of acceleration, and it matches the lower bound for first-order methods on this problem class.
:::

:::problem
id: th-invalid-kernel
title: Which Is Not a Kernel?
difficulty: 3
tags: kernels, positive semidefinite
source: AIMLify
added: 0.5.0
--- prompt
Which of these functions is **not** a valid (positive semidefinite) kernel on $\mathbb{R}^d$?
--- choices
+ $k(x, y) = -\lVert x - y \rVert^2$
- $k(x, y) = e^{-\lVert x - y \rVert^2}$
- $k(x, y) = (x^\top y + 1)^2$
- $k(x, y) = x^\top y$
--- hint
What is $k(x, x)$ for the first one, and what must it be for a kernel?
--- solution
A kernel is an inner product of features, so $k(x, x) = \lVert\phi(x)\rVert^2 \ge 0$, and Gram matrices must be positive semidefinite. $-\lVert x - y \rVert^2$ is 0 on the diagonal and negative elsewhere, so its Gram matrix has trace 0 and negative off-diagonal entries, which forces a negative eigenvalue. (It is "conditionally" positive definite, which is enough for some methods, but not a kernel.)
:::

:::problem
id: th-kernel-closure
title: Building New Kernels
difficulty: 2
tags: kernels, closure properties
source: AIMLify
added: 0.5.0
--- prompt
$k_1$ and $k_2$ are valid kernels. Which combination is **not** guaranteed to be a valid kernel?
--- choices
+ $k_1 - k_2$
- $k_1 + k_2$
- $k_1 \cdot k_2$
- $3k_1$
--- hint
Sums of positive semidefinite matrices are positive semidefinite. What about differences?
--- solution
Sums, positive multiples and products (by the Schur product theorem) of kernels are kernels, so you can build kernels for structured data from simple pieces. A difference can have negative eigenvalues: take $k_2 = 2k_1$.
:::

:::problem
id: th-double-descent
title: Double Descent
difficulty: 3
tags: double descent, overparameterisation, generalisation
source: AIMLify
added: 0.5.0
--- prompt
As a model's number of parameters grows past the number of training examples, its test error first rises to a peak and then falls again. Where is the peak, and why?
--- choices
+ Near the interpolation threshold, where the model has just enough capacity to fit the training data exactly, so the only fitting solution is forced and very sensitive to noise
- At the smallest model, which underfits
- At the largest model, which overfits most
- There's no peak; error always falls with size
--- hint
How many ways are there to fit the training data exactly when parameters barely outnumber examples?
--- solution
At the threshold there's essentially one interpolating solution, and it contorts itself to fit the noise, with a huge norm. With many more parameters, there are many interpolating solutions, and gradient descent (or minimum-norm least squares) picks a smooth one. Regularisation or more data can remove the peak, and it's most visible with label noise.
:::

:::problem
id: th-flat-pac-bayes
title: Flat Minima and PAC-Bayes
difficulty: 4
tags: pac-bayes, flat minima, generalisation
source: AIMLify
added: 0.5.0
--- prompt
Why do PAC-Bayes bounds tend to be tighter for networks found in flat minima?
--- choices
+ In a flat minimum, the weights can be perturbed a lot without raising the training loss, so a broad posterior around them still fits the data, and a broad posterior can be much closer in KL to a broad prior
- Flat minima have fewer parameters
- Flat minima always have zero training loss
- PAC-Bayes bounds don't depend on the posterior
--- hint
The bound's complexity term is $D_{KL}(Q \parallel P)$.
--- solution
The bound charges for how far the posterior is from the prior. A sharp minimum needs a narrow posterior to keep the training loss low, which is far from any broad prior; a flat one doesn't. This is one formal link between flatness and generalisation, though flatness alone can be changed by reparameterising the network, so it needs care.
:::

:::problem
id: th-ntk-lazy
title: The Lazy Regime
difficulty: 4
tags: neural tangent kernel, infinite width, feature learning
source: AIMLify
added: 0.5.0
--- prompt
In the neural tangent kernel analysis, a very wide network (with the standard NTK scaling) is trained by gradient descent on squared loss. Which statement describes what happens as the width goes to infinity?
--- choices
+ The weights barely move from initialisation, so the network behaves like its first-order Taylor expansion, and training is kernel regression with a fixed kernel set at initialisation
- The network learns new features in every layer, more so as it gets wider
- Training diverges, because the loss surface becomes non-convex everywhere
- The network becomes a linear model in its inputs
--- hint
If each weight moves by a vanishing amount, what does the gradient of the output with respect to the weights do during training?
--- solution
With enough width, each weight changes very little, so the tangent features $\nabla_\theta f(x)$ stay fixed and the model is linear in its parameters (not its inputs). That makes the analysis tractable, with convergence guarantees, but it also means no feature learning, which real networks clearly do. Other scalings (such as mean-field or $\mu$P) keep feature learning at infinite width, which is one reason the NTK explains less of practice than first hoped.
:::

:::problem
id: th-jensen-elbo
title: Why the ELBO Is a Lower Bound
difficulty: 3
tags: jensen's inequality, variational inference, elbo
source: Classic
added: 0.5.0
--- prompt
The evidence lower bound comes from $\log p(x) = \log \mathbb{E}_{q(z)}\left[\frac{p(x, z)}{q(z)}\right] \ge \mathbb{E}_{q(z)}\left[\log \frac{p(x, z)}{q(z)}\right]$. Which fact justifies the inequality?
--- choices
+ Jensen's inequality, since the logarithm is concave
- The Cauchy–Schwarz inequality
- Markov's inequality
- The triangle inequality
--- hint
For a concave function $f$, $f(\mathbb{E}[X]) \ge \mathbb{E}[f(X)]$.
--- solution
The log of an average is at least the average of the logs. The gap is exactly $D_{KL}(q(z) \parallel p(z \mid x))$, so maximising the ELBO over $q$ both tightens the bound and pushes $q$ towards the true posterior.
:::

:::problem
id: th-kl-gaussians
title: KL Between Two Gaussians
difficulty: 2
tags: kl divergence, gaussians
answer: 0.5
tolerance: 0.001
source: Classic
added: 0.5.0
--- prompt
What is $D_{KL}(\mathcal{N}(0, 1) \parallel \mathcal{N}(1, 1))$, in nats? For equal variances $\sigma^2$, it's $(\mu_1 - \mu_2)^2 / (2\sigma^2)$.
--- hint
The means differ by 1 and the variance is 1.
--- solution
$1/2$. For equal variances, KL is symmetric and is half the squared distance between the means in units of the standard deviation. In general it isn't symmetric: Gaussians with different variances give different values in the two directions.
:::

:::problem
id: th-max-entropy
title: The Maximum Entropy Distribution
difficulty: 1
tags: entropy, maximum entropy
answer: log2(4)
tolerance: 0.001
source: Classic
added: 0.5.0
--- prompt
Over all probability distributions on 4 outcomes, what is the largest possible entropy, in bits?
--- hint
With no constraints except summing to 1, the uniform distribution maximises entropy.
--- solution
$\log_2 4 = 2$ bits, reached by the uniform distribution. Adding constraints on expected values changes the answer to an exponential-family distribution: maximum entropy with a fixed mean and variance on the real line gives a Gaussian, which is one justification for softmax and Gaussian models.
:::

:::problem
id: th-code-rademacher
title: Exact Empirical Rademacher Complexity
difficulty: 3
tags: rademacher complexity, generalisation, numpy
source: AIMLify
added: 0.5.0
--- prompt
Write `rademacher(F)`. `F` is a NumPy array of shape `(num_functions, n)`: row $f$ holds one function's values on the $n$ sample points. Return the exact empirical Rademacher complexity
$$\mathbb{E}_\sigma\left[\max_f \frac{1}{n}\sum_{i=1}^n \sigma_i F_{f,i}\right],$$
where each $\sigma_i$ is $+1$ or $-1$ with equal probability, by averaging over all $2^n$ sign vectors ($n$ is at most 12).
--- starter
import itertools
import numpy as np

def rademacher(F):
    # TODO: this ignores the random signs entirely
    return float(F.mean(axis=1).max())
--- reference
import itertools
import numpy as np

def rademacher(F):
    F = np.asarray(F, dtype=float)
    n = F.shape[1]
    total = 0.0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        total += (F @ np.array(signs)).max() / n
    return total / 2 ** n
--- tests
import itertools
import numpy as np
one = np.ones((1, 4))
assert abs(rademacher(one)) < 1e-12, "A single function can't correlate with random signs on average"
assert abs(rademacher(np.vstack([one, -one])) - 0.375) < 1e-12, "E|sum of 4 signs| / 4 = 1.5 / 4"
every = np.array(list(itertools.product((-1.0, 1.0), repeat=4)))
assert abs(rademacher(every) - 1.0) < 1e-12, "A class that can produce every labelling fits any noise perfectly"
assert rademacher(np.vstack([every[:5], one])) >= rademacher(every[:5]) - 1e-12, "Adding functions can't lower the complexity"
--- hint
`itertools.product((-1.0, 1.0), repeat=n)` lists every sign vector.
--- hint
For each sign vector, `F @ signs` gives every function's correlation at once; take the max and divide by $n$.
--- solution
Rademacher complexity measures how well the class can fit pure noise on these particular inputs: a class that can produce any labelling scores 1, a single function scores 0. The max over functions is what makes richer classes score higher. In practice, the expectation is estimated by sampling sign vectors, or bounded analytically, since $2^n$ terms are only feasible for tiny samples.
:::

:::problem
id: th-code-kernel-ridge
title: Kernel Ridge Regression
difficulty: 3
tags: kernels, ridge regression, rbf
source: AIMLify
added: 0.5.0
--- prompt
Write `krr_predict(X, y, X_test, lam, gamma)`, which fits kernel ridge regression with the RBF kernel $k(x, x') = e^{-\gamma\lVert x - x' \rVert^2}$ and returns predictions for `X_test`. Solve $\alpha = (K + \lambda I)^{-1} y$, where $K$ is the training kernel matrix, and predict $\hat y = K_{\text{test}}\,\alpha$, where $K_{\text{test}}[i, j] = k(x^{\text{test}}_i, x_j)$.
--- starter
import numpy as np

def krr_predict(X, y, X_test, lam, gamma):
    # TODO: this is linear ridge regression, not kernel ridge regression
    w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
    return X_test @ w
--- reference
import numpy as np

def rbf(A, B, gamma):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d, 0))

def krr_predict(X, y, X_test, lam, gamma):
    K = rbf(X, X, gamma)
    alpha = np.linalg.solve(K + lam * np.eye(len(X)), y)
    return rbf(X_test, X, gamma) @ alpha
--- tests
import numpy as np
rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, size=(40, 1))
y = np.sin(X[:, 0]) + rng.normal(scale=0.1, size=40)
Xt = np.linspace(-2.5, 2.5, 7)[:, None]
pred = krr_predict(X, y, Xt, 0.1, 1.0)
from sklearn.kernel_ridge import KernelRidge
ref = KernelRidge(alpha=0.1, kernel="rbf", gamma=1.0).fit(X, y).predict(Xt)
assert np.allclose(pred, ref, atol=1e-6), "Should match scikit-learn's KernelRidge"
assert np.max(np.abs(pred - np.sin(Xt[:, 0]))) < 0.2, "It should learn the sine curve"
Xs = np.linspace(-3, 3, 8)[:, None]
ys = rng.normal(size=8)
assert np.allclose(krr_predict(Xs, ys, Xs, 1e-8, 1.0), ys, atol=1e-6), "With almost no regularisation it interpolates well-spaced training points"
assert np.allclose(krr_predict(X, y, Xt, 1e8, 1.0), 0, atol=1e-5), "A huge penalty shrinks predictions to 0"
X3, X3t = rng.normal(size=(30, 3)), rng.normal(size=(5, 3))
y3 = X3[:, 0] * X3[:, 1] + X3[:, 2]
ref = KernelRidge(alpha=0.5, kernel="rbf", gamma=0.3).fit(X3, y3).predict(X3t)
assert np.allclose(krr_predict(X3, y3, X3t, 0.5, 0.3), ref, atol=1e-6), "With several features, the squared distance adds up over all of them"
--- hint
Squared distances for all pairs: $\lVert a \rVert^2 + \lVert b \rVert^2 - 2a^\top b$, computed with broadcasting.
--- hint
Solve the linear system with `np.linalg.solve` rather than inverting the matrix.
--- solution
By the representer theorem, the solution is a weighted sum of kernels centred on the training points, so fitting reduces to an $n \times n$ linear system. $\lambda$ trades fit against smoothness in the RKHS norm; $\gamma$ sets the length-scale. When many training points sit close together relative to the length-scale, $K$ is nearly singular, and $\lambda$ also keeps the solve numerically stable; that's why the interpolation test uses a few well-spaced points. Exact solving costs $O(n^3)$, which is why large-scale kernel methods use random features or Nyström approximations.
:::

:::problem
id: th-assist-rbf
title: The Assistant's RBF Kernel Matrix
difficulty: 2
tags: kernels, rbf, numpy, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for `rbf_gram(X, Y, gamma)`, the matrix of $e^{-\gamma\lVert x_i - y_j \rVert^2}$ for every row $x_i$ of `X` and $y_j$ of `Y`, computed without Python loops. It should also be safe when rounding makes a squared distance come out slightly negative.

The draft runs and returns a matrix of the right shape, but its values are wrong. Find the bugs and fix them.
--- assistant
import numpy as np

def rbf_gram(X, Y, gamma):
    d = (X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None, :] - X @ Y.T
    return np.exp(-gamma * np.sqrt(np.abs(d)))
--- reference
import numpy as np

def rbf_gram(X, Y, gamma):
    d = (X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None, :] - 2 * X @ Y.T
    return np.exp(-gamma * np.maximum(d, 0))
--- tests
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(5, 3))
Y = rng.normal(size=(4, 3))
direct = np.array([[np.exp(-0.5 * np.sum((x - y) ** 2)) for y in Y] for x in X])
assert np.allclose(rbf_gram(X, Y, 0.5), direct), "Use the squared distance: |x|^2 + |y|^2 - 2 x.y"
K = rbf_gram(X, X, 0.5)
assert np.allclose(np.diag(K), 1.0), "Every point has kernel value 1 with itself"
assert np.linalg.eigvalsh(K).min() > -1e-10, "An RBF Gram matrix is positive semidefinite"
big = np.array([[1e4, 1e4], [1e4 + 1e-4, 1e4]])
Kb = rbf_gram(big, big, 1.0)
assert np.all(Kb <= 1.0) and np.all(np.isfinite(Kb)), "Rounding can make distances slightly negative; clip them at 0"
near = np.array([[100_000_001.0], [100_000_001.0 + 1 / 64]])
assert 0.99 < rbf_gram(near, near, 1.0)[0, 1] <= 1, "These two points are 1/64 apart, but far from 0 the rounding error is larger than that and makes the squared distance -4: clip it at 0 (np.abs would turn it into a real distance)"
--- hint
Expand $\lVert x - y \rVert^2$. How many times does the cross term $x^\top y$ appear?
--- hint
The RBF kernel uses the squared distance, not the distance.
--- solution
Three problems, all silent:

1. **The cross term is missing its factor 2.** $\lVert x - y \rVert^2 = \lVert x \rVert^2 + \lVert y \rVert^2 - 2x^\top y$.
2. **The square root.** $e^{-\gamma\lVert x - y \rVert}$ is the Laplacian kernel, a different (also valid) kernel; the RBF kernel uses the squared distance.
3. **`np.abs` hides rounding errors instead of fixing them.** For points that are nearly equal, the expansion can give a tiny negative number; clipping at 0 is right, while `abs` turns it into a spurious positive distance.

The expanded form is fast because it's one matrix product, but it loses precision when points are far from the origin and close to each other; centring the data first helps.
:::
