---
id: rademacher
title: Rademacher Complexity and Uniform Convergence
summary: The workhorse of modern generalisation bounds, derived properly. Uniform convergence via bounded differences and symmetrisation, the Rademacher bound, how to compute the complexity for finite, linear and Lipschitz-composed classes, margin bounds that ignore dimension, and why norm-based bounds for neural networks remain vacuous.
minutes: 30
xp: 140
tags: learning theory, rademacher complexity, uniform convergence, margins, generalisation bounds
added: 0.5.0
---

The Latent Space track introduced generalisation bounds through the union bound and VC dimension, and mentioned Rademacher complexity in passing. This lesson derives the Rademacher bound properly and puts it to work. It's the most widely used tool in statistical learning theory, and it explains something parameter counting can't: why a classifier with large margins can generalise in a million dimensions.

## The goal: uniform convergence

Write $R(h)$ for a hypothesis's true risk and $\hat R(h)$ for its average loss on $n$ i.i.d. training examples, with losses in $[0, 1]$. Your algorithm picks $h$ after seeing the data, so a bound for a fixed $h$ isn't enough. You need the worst gap over the whole class:

$$\Phi(S) = \sup_{h \in H} \big(R(h) - \hat R(h)\big)$$

The proof has two steps:
1. **Concentration.** Changing one training example changes each $\hat R(h)$ by at most $1/n$, so it changes $\Phi$ by at most $1/n$. McDiarmid's inequality, from the concentration lesson, says that with probability at least $1 - \delta$, $\Phi$ is within $\sqrt{\ln(1/\delta)/(2n)}$ of its expectation.
2. **Symmetrisation.** Bound the expectation $\mathbb{E}\,\Phi$.

## Symmetrisation and the Rademacher complexity

Imagine an independent "ghost" sample $S'$ of the same size. The true risk is the expected loss on $S'$, so $\mathbb{E}\,\Phi$ is at most the expected worst gap between the losses on two samples. Each pair of examples $z_i$ and $z'_i$ could equally have been drawn in either order. So swapping them at random, which multiplies their difference by a random sign $\sigma_i = \pm 1$, doesn't change the expectation. Splitting the two halves gives

$$\mathbb{E}\,\Phi \le 2\,\mathfrak{R}_n(\ell \circ H)$$

where the **Rademacher complexity** of a class of functions $F$ is

$$\mathfrak{R}_n(F) = \mathbb{E}_{S, \sigma}\Big[\sup_{f \in F} \frac1n \sum_i \sigma_i f(z_i)\Big]$$

It measures how well the class can **correlate with random noise** on samples from the real data distribution. A class that can match any pattern of random signs has complexity near 1 and can't be trusted. A class that can't follow noise has complexity near 0.

## The bound

Putting the steps together: with probability at least $1 - \delta$, every $h \in H$ satisfies

$$R(h) \le \hat R(h) + 2\,\mathfrak{R}_n(\ell \circ H) + \sqrt{\frac{\ln(1/\delta)}{2n}}$$

A version with the **empirical** Rademacher complexity $\hat{\mathfrak{R}}_S$, computed on your actual sample by averaging over random signs, holds at the cost of a slightly larger last term. It adapts to your data: if your inputs happen to lie near a low-dimensional subspace, the bound benefits automatically.

## Computing the complexity

- **Finite classes.** Massart's lemma: if every function's values on the sample lie in $[-1, 1]$, then $\hat{\mathfrak{R}}_S \le \sqrt{2\ln|F| / n}$. This recovers the union bound.
- **VC classes.** For a binary class of VC dimension $d$, the Sauer–Shelah lemma limits the distinct labellings of $n$ points to at most $(en/d)^d$, and Massart then gives $\sqrt{2d\ln(en/d)/n}$. The VC bound is a special case.
- **Lipschitz losses.** Talagrand's **contraction lemma**: composing with a $\rho$-Lipschitz function multiplies the complexity by at most $\rho$. So bounds for the function class transfer directly to the hinge, logistic or ramp loss.

**Norm-bounded linear functions** are the most instructive case. For $F = \{x \mapsto w^\top x : \|w\| \le B\}$, the supremum has a closed form: $\sup_w \frac1n\sum_i \sigma_i w^\top x_i = \frac{B}{n}\|\sum_i \sigma_i x_i\|$. By Jensen's inequality, and because the cross terms $\sigma_i\sigma_j$ average to zero,

$$\hat{\mathfrak{R}}_S(F) \le \frac{B}{n}\sqrt{\textstyle\sum_i \|x_i\|^2} \le \frac{BX}{\sqrt n}$$

when every $\|x_i\| \le X$. **The dimension doesn't appear.** A linear model in a million dimensions has small complexity if its weight norm is small.

## Margins

Combine the last two facts. Use a ramp loss that charges 1 when the margin $y\,w^\top x$ is below 0, nothing above $\gamma$, and interpolates linearly between. It's $1/\gamma$-Lipschitz and upper-bounds the 0–1 loss. With probability at least $1 - \delta$:

$$\text{error} \le \text{margin errors at } \gamma + \frac{2BX}{\gamma\sqrt n} + \sqrt{\frac{\ln(1/\delta)}{2n}}$$

where "margin errors" is the fraction of training points with margin below $\gamma$. A classifier that separates the data with a large margin *relative to its norm* generalises, however many dimensions it uses. That's the theory behind support vector machines, and it explains an old puzzle about boosting. Its test error often keeps falling after the training error hits zero, because the margins keep growing (Schapire and others, 1998).

## What it says about neural networks

Margin-based bounds for deep networks exist. Bartlett and others (2017) proved one that scales with the product of the layers' spectral norms divided by the margin, and later work refined it. These bounds capture real trends: networks trained on random labels need much larger norms to fit them, and the bounds grow accordingly. But for real networks the numbers come out far above 1, so the bounds are **vacuous**.

There are deeper obstacles:
- **Random labels.** Zhang and others (2017) showed standard networks trained by SGD can fit random labels perfectly. In Rademacher terms, the class of networks SGD can reach has complexity near its maximum, so no bound based on that class alone can explain why the same networks generalise on real labels.
- **Uniform convergence itself.** Nagarajan and Kolter (2019) constructed settings where gradient descent generalises well, yet *any* uniform-convergence bound, even one restricted to the hypotheses the algorithm actually outputs, is provably vacuous.

That pushes theory towards bounds that depend on the **algorithm and the specific solution**, not just the class: PAC-Bayes, stability and compression. They're the subject of the third lesson in this module.

:::exercise
id: rademacher
title: Measuring how well a class fits noise
--- prompt
Implement the following, using `rng = np.random.default_rng(seed)` and `rng.choice([-1, 1], size=...)` for random signs:

- `empirical_rademacher(outputs, draws=2000, seed=0)` takes an array of shape `(num_functions, n)`, each row one function's values on the sample, and estimates $\mathbb{E}_\sigma \max_f \frac1n\sum_i \sigma_i f(z_i)$ by averaging over `draws` sign vectors.
- `massart_bound(num_functions, n)` returns $\sqrt{2\ln|F| / n}$.
- `threshold_outputs(xs)` returns the outputs of the threshold classifiers $h_t(x) = +1$ if $x \ge t$ else $-1$ on the points `xs`. Use one threshold below every point and one just above each point, so there are `len(xs) + 1` rows.
- `linear_rademacher(X, B, draws=2000, seed=0)` estimates the complexity of $\{x \mapsto w^\top x : \|w\| \le B\}$ on the rows of `X` using the closed form $\frac{B}{n}\|\sum_i \sigma_i x_i\|$.
- `linear_bound(X, B)` returns $\frac{B}{n}\sqrt{\sum_i \|x_i\|^2}$.
- `rademacher_bound(train_loss, complexity, n, delta)` returns $\hat R + 2\mathfrak{R} + \sqrt{\ln(1/\delta)/(2n)}$.
--- starter
import math
import numpy as np

def empirical_rademacher(outputs, draws=2000, seed=0):
    return 0.0

def massart_bound(num_functions, n):
    return math.log(num_functions) / n

def threshold_outputs(xs):
    return np.ones((len(xs) + 1, len(xs)))

def linear_rademacher(X, B, draws=2000, seed=0):
    return 0.0

def linear_bound(X, B):
    return B * np.sqrt(X.shape[1] / X.shape[0])

def rademacher_bound(train_loss, complexity, n, delta):
    return train_loss + complexity
--- solution
import math
import numpy as np

def empirical_rademacher(outputs, draws=2000, seed=0):
    F = np.asarray(outputs, float)
    n = F.shape[1]
    sigma = np.random.default_rng(seed).choice([-1, 1], size=(draws, n))
    return float(np.mean(np.max(sigma @ F.T, axis=1)) / n)

def massart_bound(num_functions, n):
    return math.sqrt(2 * math.log(num_functions) / n)

def threshold_outputs(xs):
    xs = np.sort(np.asarray(xs, float))
    ts = np.concatenate([[xs[0] - 1], xs + 1e-9])
    return np.where(xs[None, :] >= ts[:, None], 1.0, -1.0)

def linear_rademacher(X, B, draws=2000, seed=0):
    X = np.asarray(X, float)
    sigma = np.random.default_rng(seed).choice([-1, 1], size=(draws, len(X)))
    return float(B * np.mean(np.linalg.norm(sigma @ X, axis=1)) / len(X))

def linear_bound(X, B):
    X = np.asarray(X, float)
    return float(B * np.sqrt(np.sum(X ** 2)) / len(X))

def rademacher_bound(train_loss, complexity, n, delta):
    return train_loss + 2 * complexity + math.sqrt(math.log(1 / delta) / (2 * n))
--- tests
import itertools
import math
import numpy as np
one = np.random.default_rng(1).choice([-1.0, 1.0], size=(1, 200))
assert abs(empirical_rademacher(one)) < 0.01, "A single fixed function can't follow random signs: complexity near 0"
everything = np.array(list(itertools.product([-1.0, 1.0], repeat=8)))
assert abs(empirical_rademacher(everything) - 1.0) < 1e-12, "A class that realises every labelling matches every sign pattern: complexity 1, and any bound is vacuous"
xs = np.random.default_rng(2).uniform(0, 1, 100)
T = threshold_outputs(xs)
assert T.shape == (101, 100) and len({tuple(r) for r in T}) == 101, "101 distinct threshold labellings of 100 points"
r_thr = empirical_rademacher(T)
assert 0.03 < r_thr < massart_bound(101, 100), f"Thresholds: {r_thr:.3f}, below Massart's {massart_bound(101, 100):.3f}"
assert abs(massart_bound(101, 100) - math.sqrt(2 * math.log(101) / 100)) < 1e-12, "√(2 ln|F| / n)"
for d in (10, 1000):
    X = np.random.default_rng(d).normal(size=(200, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    est, bound = linear_rademacher(X, 1.0), linear_bound(X, 1.0)
    assert abs(bound - 1 / math.sqrt(200)) < 1e-12 and est <= bound + 1e-3, f"Unit-norm inputs: the bound is 1/√n = {bound:.4f} in {d} dimensions; estimate {est:.4f}"
assert abs(linear_rademacher(X, 3.0) - 3 * linear_rademacher(X, 1.0)) < 1e-12, "The complexity scales with the norm bound B"
assert abs(rademacher_bound(0.05, 0.02, 10000, 0.05) - (0.05 + 0.04 + math.sqrt(math.log(20) / 20000))) < 1e-12, "Training loss + 2ℜ + √(ln(1/δ)/(2n))"
assert abs(linear_rademacher(np.eye(16), 1.0) - 0.25) < 1e-12, "For 16 perpendicular unit vectors, any signs give a sum of length 4"
--- hint
Stack all the sign vectors into one matrix of shape `(draws, n)`. Then `sigma @ F.T` has the correlation of every sign vector with every function, and you take the maximum along the function axis.
:::

:::quiz
Q: What does a Rademacher complexity near 1 tell you about a class of ±1-valued functions on your sample?
+ It can match almost any pattern of random labels
- It generalises perfectly, because the complexity can't go any higher
- It contains exactly one function
E: Uniform convergence bounds are then vacuous: the bound adds twice the complexity to the training loss, giving a number larger than any error rate.

Q: Inputs have norm at most 1 and you train a linear model with ‖w‖ ≤ 5 on 10,000 examples in 100,000 dimensions. What is the bound BX/√n on the Rademacher complexity?
= 0.05
E: 5 × 1 / √10,000 = 0.05. The dimension doesn't enter.

Q: What does Talagrand's contraction lemma let you do?
+ Go from a bound for the functions to one for their loss
- Remove the dependence on the sample size from any generalisation bound
- Replace the Rademacher complexity with the VC dimension of the same class
E: The bound is multiplied by the loss's Lipschitz constant. That's how bounds for linear functions become bounds for the hinge or logistic loss.

Q: Why does boosting's test error sometimes keep improving after its training error reaches zero?
+ The margins on the training set keep growing, which tightens margin-based bounds
- Boosting stops updating once training error is zero
- The training error is measured incorrectly
E: Schapire and others (1998) explained it with a margin bound of exactly this form.

Q: What did Nagarajan and Kolter (2019) show about uniform convergence?
+ Its bounds can be vacuous even where gradient descent generalises
- Uniform convergence explains the generalisation of deep networks completely
- Rademacher complexity is always smaller than VC dimension
E: In their examples, this holds even for bounds restricted to the functions that the algorithm is likely to output. This motivates algorithm-dependent bounds such as PAC-Bayes and stability.
:::
