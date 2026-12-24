---
id: concentration
title: Concentration of Measure
summary: How averages of many random quantities pile up near their mean, and how fast. Markov, Chebyshev and the Chernoff method, sub-Gaussian variables and Hoeffding, Bernstein's variance-aware bound, bounded differences and Gaussian concentration, maxima and the union bound, and the strange geometry of high dimensions, including the Johnson–Lindenstrauss lemma.
minutes: 30
xp: 140
tags: concentration inequalities, hoeffding, bernstein, johnson-lindenstrauss, high-dimensional probability, mathematical maturity
added: 0.5.0
---

Learning from data works because averages of many independent quantities are predictable even when each quantity isn't. **Concentration inequalities** make that precise: they bound the probability that an average strays far from its mean. The Latent Space track used Hoeffding's inequality once. This lesson covers the whole toolbox: where the bounds come from, which one to use when, and what concentration does to geometry in high dimensions.

## From Markov to Chernoff

Every bound starts from **Markov's inequality**: for a non-negative $X$, $\mathbb{P}(X \ge t) \le \mathbb{E}[X]/t$. Apply it to $(X - \mu)^2$ and you get **Chebyshev's inequality**, $\mathbb{P}(|X - \mu| \ge t) \le \sigma^2/t^2$. For the mean of $n$ independent copies the variance is $\sigma^2/n$, so

$$\mathbb{P}(|\bar X_n - \mu| \ge t) \le \frac{\sigma^2}{n t^2}$$

That decays only like $1/n$. The **Chernoff method** does much better whenever the moment generating function exists. Apply Markov to $e^{\lambda X}$ for any $\lambda > 0$:

$$\mathbb{P}(X \ge t) \le e^{-\lambda t}\, \mathbb{E}[e^{\lambda X}]$$

then choose the $\lambda$ that makes the right-hand side smallest. For sums of independent variables the moment generating function factorises, and the result decays *exponentially* in $n$.

## Sub-Gaussian variables and Hoeffding

A centred variable is **sub-Gaussian** with parameter $\sigma$ if its moment generating function is at most a Gaussian's: $\mathbb{E}[e^{\lambda(X - \mu)}] \le e^{\lambda^2\sigma^2/2}$ for all $\lambda$. Gaussians qualify, and so does every bounded variable: **Hoeffding's lemma** says a variable in $[a, b]$ is sub-Gaussian with $\sigma = (b - a)/2$. Parameters add in squares under independent sums, so the Chernoff method gives **Hoeffding's inequality**:

$$\mathbb{P}(|\bar X_n - \mu| \ge t) \le 2\exp\!\left(-\frac{2nt^2}{(b-a)^2}\right)$$

Set the right-hand side to $\delta$ and solve. With probability at least $1 - \delta$, the mean is within $t$ of its expectation once $n \ge (b - a)^2 \ln(2/\delta) / (2t^2)$. For a [0, 1] variable, ±0.01 at 95% confidence needs about 18,000 samples.

## Using the variance: Bernstein

Hoeffding only knows the range. It treats every variable in $[0, 1]$ as if it had the largest possible variance, $\tfrac14$. A rare event with probability 0.01 has variance 0.0099, about 25 times smaller. **Bernstein's inequality** uses the actual variance $\sigma^2$, together with a bound $|X - \mu| \le M$:

$$\mathbb{P}(|\bar X_n - \mu| \ge t) \le 2\exp\!\left(-\frac{n t^2}{2(\sigma^2 + Mt/3)}\right)$$

For small $t$ it behaves like a Gaussian tail with the *true* variance. For large $t$ the $Mt$ term takes over and the tail is exponential rather than Gaussian. Variables with that kind of tail, such as squares of Gaussians, are called **sub-exponential**. When the variance is unknown, **empirical Bernstein** bounds (Maurer and Pontil, 2009) use the sample variance and pay a small extra term. For error rates near zero, such as a good classifier's test error or a rare failure, Bernstein-type bounds need far fewer samples than Hoeffding.

The lab below draws thousands of sample means and plots their actual tail probabilities against all three bounds.

:::widget concentration
:::

## Functions of many variables

Averages aren't the only quantities that concentrate. **McDiarmid's bounded-differences inequality**: if changing any single input $x_i$ changes $f(x_1, \dots, x_n)$ by at most $c_i$, then

$$\mathbb{P}(f - \mathbb{E}f \ge t) \le \exp\!\left(-\frac{2t^2}{\sum_i c_i^2}\right)$$

The most important example in learning theory is $f = \sup_{h \in H}(R(h) - \hat R(h))$, the *worst* generalisation gap over a whole class. Changing one training example moves each empirical risk by at most $1/n$, so the worst gap concentrates around its *expectation*. Bounding that expectation is the job of Rademacher complexity, in the learning theory module.

**Gaussian concentration** is even stronger. If $f$ is $L$-Lipschitz and $Z$ is a standard Gaussian vector in *any* dimension, then $\mathbb{P}(|f(Z) - \mathbb{E}f(Z)| \ge t) \le 2e^{-t^2/(2L^2)}$. The dimension doesn't appear.

## Maxima and the union bound

For $N$ events, the **union bound** says the probability that any of them happens is at most the sum of their probabilities. Combined with sub-Gaussian tails, it controls maxima. For $N$ centred $\sigma$-sub-Gaussian variables, independent or not:

$$\mathbb{E}\Big[\max_{i \le N} X_i\Big] \le \sigma\sqrt{2\ln N}$$

The maximum of a million standard Gaussians is only about 5. This is why learning theory can afford to search over enormous classes: the price is logarithmic in their size. The same fact has a darker side. Report the best of $N$ random seeds, or the best of $N$ hyperparameter settings evaluated on the test set, and luck alone can inflate your result by up to about $\sigma\sqrt{2\ln N}$.

## The geometry of high dimensions

Concentration makes high-dimensional space behave strangely:
- **Gaussians live on a shell.** A standard Gaussian vector in $d$ dimensions has squared length with mean $d$ and standard deviation $\sqrt{2d}$, so its length is $\sqrt d \pm O(1)$. In 10,000 dimensions almost all the mass is at radius between 98 and 102, and almost none is near the centre where the density is highest.
- **Random directions are nearly orthogonal.** The cosine between two random directions is roughly $N(0, 1/d)$. A $d$-dimensional space holds exponentially many directions that are all nearly orthogonal to each other, which is how models can store far more features than dimensions (superposition, from the interpretability module).
The most useful consequence is the **Johnson–Lindenstrauss lemma**. Any $n$ points, in any dimension, can be mapped to $k$ dimensions with every pairwise squared distance preserved within a factor $1 \pm \varepsilon$, as long as

$$k \ge \frac{4 \ln n}{\varepsilon^2/2 - \varepsilon^3/3}$$

That bound is from Dasgupta and Gupta (2003). The map is simply a random Gaussian matrix scaled by $1/\sqrt k$, and $k$ doesn't depend on the original dimension at all. Random projections power sketching, approximate nearest-neighbour search and random-feature methods.

**Matrix concentration** extends all this to sums of random matrices. A sample covariance from $n$ Gaussian vectors in $d$ dimensions has relative spectral-norm error of order $\sqrt{d/n} + d/n$, so you need well over $d$ samples before its eigenvectors mean anything. Tropp's *An Introduction to Matrix Concentration Inequalities* (2015) is the standard reference, and Vershynin's *High-Dimensional Probability* covers this whole lesson in depth.

:::exercise
id: concentration-bounds
title: Bounds, maxima and random projections
--- prompt
Implement the bounds from the lesson, each capped at 1 where it is a probability:

- `chebyshev_bound(var, n, t)`, `hoeffding_bound(n, t, a, b)` and `bernstein_bound(n, t, var, M)` bound $\mathbb{P}(|\bar X_n - \mu| \ge t)$.
- `samples_needed(t, delta, a=0.0, b=1.0)` returns the smallest whole $n$ for which Hoeffding guarantees accuracy `t` with probability at least `1 - delta`.
- `max_gaussian_bound(N, sigma=1.0)` returns $\sigma\sqrt{2\ln N}$.
- `jl_dimension(n, eps)` returns the smallest whole $k$ satisfying the Dasgupta–Gupta condition.
- `projection_distortion(X, k, seed=0)` projects the rows of `X` with a random Gaussian matrix of shape `(d, k)` whose entries have standard deviation $1/\sqrt k$ (draw it with `np.random.default_rng(seed).normal`). It returns the worst relative distortion of a squared pairwise distance: the largest $\big|\,\|y_i - y_j\|^2 / \|x_i - x_j\|^2 - 1\big|$ over all pairs.
--- starter
import math
import numpy as np

def chebyshev_bound(var, n, t):
    return var / (n * t * t)

def hoeffding_bound(n, t, a, b):
    return math.exp(-n * t * t)

def bernstein_bound(n, t, var, M):
    return 1.0

def samples_needed(t, delta, a=0.0, b=1.0):
    return 0

def max_gaussian_bound(N, sigma=1.0):
    return sigma * math.sqrt(N)

def jl_dimension(n, eps):
    return n

def projection_distortion(X, k, seed=0):
    return 0.0
--- solution
import math
import numpy as np

def chebyshev_bound(var, n, t):
    return min(1.0, var / (n * t * t))

def hoeffding_bound(n, t, a, b):
    return min(1.0, 2 * math.exp(-2 * n * t * t / (b - a) ** 2))

def bernstein_bound(n, t, var, M):
    return min(1.0, 2 * math.exp(-n * t * t / (2 * (var + M * t / 3))))

def samples_needed(t, delta, a=0.0, b=1.0):
    return math.ceil((b - a) ** 2 * math.log(2 / delta) / (2 * t * t))

def max_gaussian_bound(N, sigma=1.0):
    return sigma * math.sqrt(2 * math.log(N))

def jl_dimension(n, eps):
    return math.ceil(4 * math.log(n) / (eps ** 2 / 2 - eps ** 3 / 3))

def projection_distortion(X, k, seed=0):
    X = np.asarray(X, float)
    R = np.random.default_rng(seed).normal(0, 1 / math.sqrt(k), size=(X.shape[1], k))
    Y = X @ R
    worst = 0.0
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            ratio = np.sum((Y[i] - Y[j]) ** 2) / np.sum((X[i] - X[j]) ** 2)
            worst = max(worst, abs(ratio - 1))
    return float(worst)
--- tests
import math
import numpy as np
assert abs(hoeffding_bound(100, 0.1, 0, 1) - 2 * math.exp(-2)) < 1e-12, "Fair coin, n = 100, t = 0.1: 2e⁻² ≈ 0.27"
assert hoeffding_bound(10, 0.01, 0, 1) == 1.0 and chebyshev_bound(0.25, 10, 0.01) == 1.0, "Bounds above 1 are capped"
p, n, t = 0.01, 2000, 0.01
rng = np.random.default_rng(0)
means = rng.binomial(n, p, size=200000) / n
actual = np.mean(np.abs(means - p) >= t)
cheb, hoef, bern = chebyshev_bound(p * (1 - p), n, t), hoeffding_bound(n, t, 0, 1), bernstein_bound(n, t, p * (1 - p), 1 - p)
assert actual <= bern < cheb < hoef, f"For a rare event Bernstein is far tighter: actual {actual:.1e}, Bernstein {bern:.1e}, Chebyshev {cheb:.3f}, Hoeffding {hoef:.2f}"
assert abs(bern - 1.03e-3) < 2e-5, f"Bernstein gives about 0.001 here; got {bern:.2e}"
assert hoeffding_bound(100, 0.2, 0, 1) < bernstein_bound(100, 0.2, 0.25, 0.5) < chebyshev_bound(0.25, 100, 0.2), "For a fair coin the variance is already the worst case, so Hoeffding wins"
assert samples_needed(0.01, 0.05) == 18445, f"±0.01 at 95% needs 18,445 samples; got {samples_needed(0.01, 0.05)}"
assert samples_needed(0.02, 0.05) == 4612, "Doubling t cuts n by four"
maxima = [np.random.default_rng(s).standard_normal(100000).max() for s in range(30)]
assert np.mean(maxima) < max_gaussian_bound(100000) < 4.9 and np.mean(maxima) > 4.0, f"The largest of 100,000 Gaussians averages about 4.4, under the bound of {max_gaussian_bound(100000):.2f}"
assert jl_dimension(10000, 0.1) == 7895 and jl_dimension(10000, 0.5) == 443, "4 ln n / (ε²/2 − ε³/3)"
assert jl_dimension(10 ** 6, 0.5) < 700, "A million points need fewer than 700 dimensions at ε = 0.5, whatever their original dimension"
X = np.random.default_rng(1).normal(size=(50, 2000))
k = jl_dimension(50, 0.5)
d_good = projection_distortion(X, k)
d_bad = projection_distortion(X, 5)
assert d_good < 0.5 and d_bad > 1.0, f"With k = {k} every distance survives within 50%; with k = 5 some are badly distorted ({d_good:.2f} vs {d_bad:.2f})"
assert abs(hoeffding_bound(100, 1.0, -5, 5) - 2 * math.exp(-2)) < 1e-12 and samples_needed(0.1, 0.05, 0, 10) == 18445, "A range ten times as wide is like asking for ten times the accuracy"
points = np.array([[1.0, 0, 2], [1, 1, 0], [3, 2, 1]])
images = points @ np.random.default_rng(0).normal(0, 1 / math.sqrt(8), size=(3, 8))
ratios = [np.sum((images[i] - images[j]) ** 2) / np.sum((points[i] - points[j]) ** 2) for i, j in ((0, 1), (0, 2), (1, 2))]
assert abs(projection_distortion(points, 8) - (1 - min(ratios))) < 1e-12, "Here every distance shrinks, by up to 46%: a shrunken distance is distorted too"
--- hint
Solve 2·exp(−2nt²/(b − a)²) = δ for n and round up with `math.ceil`. For the projection, `X @ R` maps each row to k dimensions.
:::

:::quiz
Q: You need to estimate a [0, 1]-valued metric to within ±0.02 with 95% confidence. How many samples does Hoeffding require?
= 4612
E: (b − a)² ln(2/δ) / (2t²) = ln 40 / 0.0008 ≈ 4,611.1, rounded up.

Q: Why does Bernstein's inequality beat Hoeffding's for estimating a 1% error rate?
+ It uses the actual variance, which is small here
- It needs fewer assumptions than Hoeffding, so it applies more often
- It works for unbounded variables without any conditions
E: The variance is about 0.0099, while Hoeffding assumes the worst case for [0, 1] variables, 0.25. For small deviations the exponent scales with nt²/σ², so a 25-times-smaller variance means roughly 25 times fewer samples.

Q: You try 1,000 random seeds and report the best. If seed-to-seed variation is roughly Gaussian with standard deviation σ, by about how much does luck alone inflate the reported score?
+ By more than 3σ: at most 3.7σ, from √(2 ln 1000), and about 3.2σ on average
- About σ/1000
- Not at all, because the seeds are independent
E: The expected maximum of N sub-Gaussian variables is at most σ√(2 ln N), and for Gaussians it comes close. Report the mean and spread over seeds instead.

Q: What does the Johnson–Lindenstrauss lemma say about the dimension needed to preserve all pairwise distances among n points?
+ It grows like log n and doesn't depend on the original dimension
- It must equal the original dimension
- It grows linearly with n
E: k = O(log n / ε²) suffices, and a random Gaussian projection achieves it with high probability.

Q: A standard Gaussian vector in 10,000 dimensions is drawn. Where is it almost certainly found?
+ At distance about 100 from the origin, give or take a couple of units
- Close to the origin, where the density is highest
- Uniformly spread between 0 and 100
E: Its length is √d ± O(1). The density peaks at the origin, but there is very little volume there.
:::
