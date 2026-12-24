---
id: pac-bayes-stability
title: PAC-Bayes and Algorithmic Stability
summary: Two ways to bound generalisation that look at the solution and the algorithm instead of the whole class. PAC-Bayes bounds and the KL divergence from a prior, the first non-vacuous bounds for deep networks and the link to flat minima, uniform stability, why ridge regression and short SGD runs are stable, and information-theoretic bounds.
minutes: 28
xp: 130
tags: learning theory, pac-bayes, algorithmic stability, flat minima, generalisation bounds
added: 0.5.0
---

The Rademacher lesson ended with a dead end: bounds that depend only on the hypothesis class can't explain why deep networks generalise, because the class is rich enough to fit random labels. The way forward is to ask about **this** solution, found by **this** algorithm. PAC-Bayes bounds measure how far training moved you from what you expected beforehand. Stability bounds measure how much the output depends on any single example. Both have produced bounds for real networks that say something.

## The PAC-Bayes bound

Choose a **prior** distribution $P$ over hypotheses *before* seeing the data. After training, pick any **posterior** $Q$, typically Gaussian noise around the trained weights. Consider the randomised predictor that draws $h \sim Q$ for each prediction, with true risk $R(Q)$ and training risk $\hat R(Q)$. Write $\mathrm{kl}(q \,\|\, p)$ for the KL divergence between Bernoulli distributions with means $q$ and $p$. The PAC-Bayes theorem, in the form due to McAllester, Seeger and Maurer, says that with probability at least $1 - \delta$, *simultaneously for every posterior $Q$*:

$$\mathrm{kl}\big(\hat R(Q) \,\|\, R(Q)\big) \le \frac{\mathrm{KL}(Q \,\|\, P) + \ln(2\sqrt n / \delta)}{n}$$

To get a bound on $R(Q)$, find the largest $p$ whose Bernoulli KL from $\hat R(Q)$ fits under the right-hand side. A looser but more readable consequence is

$$R(Q) \le \hat R(Q) + \sqrt{\frac{\mathrm{KL}(Q \,\|\, P) + \ln(2\sqrt n/\delta)}{2n}}$$

The complexity term is now $\mathrm{KL}(Q \,\|\, P)$: **how much information training put into the weights beyond what the prior already said**. For a finite class with a uniform prior and a posterior on a single hypothesis, the KL is $\ln|H|$, and the old union bound reappears. But a posterior can be broad, and a broad posterior near the prior costs little.

When the training error is small, the kl form is much tighter than the square-root form. It behaves like $\hat R + O(\text{KL}/n)$ rather than $\hat R + O(\sqrt{\text{KL}/n})$, which is the difference between a useful bound and a vacuous one.

## Non-vacuous bounds for deep networks

Dziugaite and Roy (2017) took networks trained by SGD on a two-class version of MNIST and optimised a Gaussian posterior around their weights to minimise the PAC-Bayes bound. The result certified test errors of 16–22%, depending on the architecture. That's loose, but it was a real guarantee for networks with far more parameters than training examples, where bounds based on the VC dimension come out well above 100%. Later work pushed further. Zhou and others (2019) obtained non-vacuous bounds on ImageNet by compressing the network first. Lotfi and others tightened the compression approach (2022) and extended it to large language models (2024).

The bounds explain a long-standing intuition about **flat minima**. For Gaussians, $\mathrm{KL}(Q \,\|\, P)$ shrinks as the posterior's variance grows towards the prior's. A posterior can only be broad if the training loss stays low when the weights are perturbed, which is what a flat minimum means. Flatness buys a small KL, and a small KL buys a tight bound. There's a catch: flatness as usually measured isn't invariant to rescaling the weights, so it has to be measured relative to the prior (Dinh and others, 2017).

## Uniform stability

Bousquet and Elisseeff (2002) took a different route. An algorithm is **$\beta$-uniformly stable** if replacing any one training example changes the loss of its output, at every test point, by at most $\beta$. Stability alone bounds the expected generalisation gap:

$$\mathbb{E}\big[R(A(S)) - \hat R(A(S))\big] \le \beta$$

The intuition: if the output barely depends on any one example, the training examples behave like test examples. High-probability versions need $\beta$ to shrink faster than $1/\sqrt n$, and refinements by Feldman and Vondrák (2019) and Bousquet and others (2020) give nearly optimal rates.

Two examples:
- **Regularised empirical risk minimisation.** If the objective is $\lambda$-strongly convex and the loss is Lipschitz, replacing one example moves the minimiser by $O(1/(\lambda n))$. So ridge regression and regularised logistic regression are stable with $\beta = O(1/(\lambda n))$. Strong regularisation buys stability.
- **SGD.** Hardt and others (2016) showed that SGD on convex, smooth, $\rho$-Lipschitz losses with steps $\eta_t \le 2/L$ is stable with $\beta \le \tfrac{2\rho^2}{n}\sum_t \eta_t$. On a convex loss, a gradient step never amplifies the difference one example has made, and only the steps that sample that example add to it. The slogan is *train faster, generalise better*: fewer passes and smaller steps mean more stability. Non-convex versions hold with worse constants.

Stability connects to **differential privacy**: a differentially private algorithm can't depend much on any single example, so it's automatically stable, and DP-SGD generalises by construction.

## Information-theoretic bounds

Xu and Raginsky (2017) gave a bound that unifies these ideas. If the loss is $\sigma$-sub-Gaussian, the expected generalisation gap is at most $\sqrt{2\sigma^2 I(S; W)/n}$, where $I(S; W)$ is the mutual information between the training sample and the learned weights. An algorithm that memorises its data has large mutual information. One that adds noise, regularises strongly or stops early has little. PAC-Bayes, stability and compression bounds can all be read as different ways of limiting how much the weights know about the specific sample.

| Approach | What it measures | Typical use |
|---|---|---|
| Uniform convergence | Size of the whole class | Classical bounds, margins |
| PAC-Bayes | Distance of the posterior from a prior | Non-vacuous bounds for networks |
| Stability | Sensitivity to one example | Regularised ERM, SGD, privacy |
| Information | Mutual information of data and weights | Unifying view, noisy algorithms |

:::exercise
id: pac-bayes
title: Certifying a network and measuring stability
--- prompt
Implement the following:

- `kl_bernoulli(q, p)` returns $q\ln\frac{q}{p} + (1 - q)\ln\frac{1 - q}{1 - p}$, treating $0 \ln 0$ as 0.
- `kl_inverse(q, c, iters=100)` returns the largest $p \in [q, 1)$ with $\mathrm{kl}(q \,\|\, p) \le c$, by bisection between $q$ and $1 - 10^{-12}$.
- `pac_bayes_bound(emp, kl_qp, n, delta)` returns the kl-form bound: `kl_inverse(emp, (kl_qp + ln(2√n/δ)) / n)`.
- `pac_bayes_sqrt_bound(emp, kl_qp, n, delta)` returns the square-root form.
- `gaussian_kl(mu_q, s_q, mu_p, s_p)` returns $\mathrm{KL}(Q \,\|\, P)$ for isotropic Gaussians in $d$ dimensions, with mean vectors and scalar standard deviations: $\tfrac12\big[d\,s_q^2/s_p^2 + \|\mu_q - \mu_p\|^2/s_p^2 - d + 2d\ln(s_p/s_q)\big]$.
- `ridge_sensitivity(X, y, lam, X_test, trials=20, seed=0)` measures stability. Fit ridge regression $w = (X^\top X/n + \lambda I)^{-1}X^\top y/n$. Then, in each of `trials` rounds, replace one random example with a fresh one ($x \sim N(0, I)$, $y \sim N(0, 1)$), refit, and record the largest absolute change in predictions on `X_test`. Return the mean of those changes. Draw, in order, the index, then $x$, then $y$ from `np.random.default_rng(seed)`.
- `sgd_stability(rho, etas, n)` returns $2\rho^2\sum_t \eta_t / n$.
--- starter
import math
import numpy as np

def kl_bernoulli(q, p):
    return (q - p) ** 2

def kl_inverse(q, c, iters=100):
    return q + c

def pac_bayes_bound(emp, kl_qp, n, delta):
    return emp + kl_qp / n

def pac_bayes_sqrt_bound(emp, kl_qp, n, delta):
    return emp + math.sqrt(kl_qp / n)

def gaussian_kl(mu_q, s_q, mu_p, s_p):
    return 0.0

def ridge_sensitivity(X, y, lam, X_test, trials=20, seed=0):
    return 0.0

def sgd_stability(rho, etas, n):
    return 0.0
--- solution
import math
import numpy as np

def kl_bernoulli(q, p):
    total = 0.0
    if q > 0:
        total += q * math.log(q / p)
    if q < 1:
        total += (1 - q) * math.log((1 - q) / (1 - p))
    return total

def kl_inverse(q, c, iters=100):
    lo, hi = q, 1 - 1e-12
    for _ in range(iters):
        mid = (lo + hi) / 2
        if kl_bernoulli(q, mid) <= c:
            lo = mid
        else:
            hi = mid
    return lo

def pac_bayes_bound(emp, kl_qp, n, delta):
    return kl_inverse(emp, (kl_qp + math.log(2 * math.sqrt(n) / delta)) / n)

def pac_bayes_sqrt_bound(emp, kl_qp, n, delta):
    return emp + math.sqrt((kl_qp + math.log(2 * math.sqrt(n) / delta)) / (2 * n))

def gaussian_kl(mu_q, s_q, mu_p, s_p):
    mu_q, mu_p = np.asarray(mu_q, float), np.asarray(mu_p, float)
    d = mu_q.size
    return 0.5 * (d * s_q ** 2 / s_p ** 2 + np.sum((mu_q - mu_p) ** 2) / s_p ** 2 - d + 2 * d * math.log(s_p / s_q))

def _ridge(X, y, lam):
    n, d = X.shape
    return np.linalg.solve(X.T @ X / n + lam * np.eye(d), X.T @ y / n)

def ridge_sensitivity(X, y, lam, X_test, trials=20, seed=0):
    rng = np.random.default_rng(seed)
    base = X_test @ _ridge(X, y, lam)
    changes = []
    for _ in range(trials):
        i = rng.integers(len(y))
        X2, y2 = X.copy(), y.copy()
        X2[i] = rng.normal(size=X.shape[1])
        y2[i] = rng.normal()
        changes.append(np.max(np.abs(X_test @ _ridge(X2, y2, lam) - base)))
    return float(np.mean(changes))

def sgd_stability(rho, etas, n):
    return 2 * rho ** 2 * sum(etas) / n
--- tests
import math
import numpy as np
assert abs(kl_bernoulli(0.1, 0.2) - (0.1 * math.log(0.5) + 0.9 * math.log(0.9 / 0.8))) < 1e-12, "Bernoulli KL"
assert abs(kl_bernoulli(0.0, 0.3) + math.log(0.7)) < 1e-12 and kl_bernoulli(0.2, 0.2) == 0, "0 ln 0 counts as 0; equal means give 0"
assert abs(kl_inverse(0.1, kl_bernoulli(0.1, 0.2)) - 0.2) < 1e-9, "Inverting recovers p = 0.2"
tight = pac_bayes_bound(0.02, 5000, 60000, 0.05)
loose = pac_bayes_sqrt_bound(0.02, 5000, 60000, 0.05)
assert abs(tight - 0.1345) < 0.002 and abs(loose - 0.2243) < 0.002, f"KL of 5,000 nats on 60,000 examples: the kl form certifies {tight:.3f}, the square-root form only {loose:.3f}"
assert pac_bayes_bound(0.02, 500, 60000, 0.05) < 0.05, "With a posterior closer to the prior the certificate is under 5%"
kl = gaussian_kl([1.0, 0.0, 0.0], 0.5, np.zeros(3), 1.0)
assert abs(kl - 0.5 * (0.75 + 1 - 3 + 6 * math.log(2))) < 1e-12, f"KL between isotropic Gaussians; got {kl:.4f}"
assert gaussian_kl(np.zeros(4), 1.0, np.zeros(4), 1.0) == 0, "Posterior equal to prior costs nothing"
narrow = gaussian_kl(np.full(1000, 0.05), 0.01, np.zeros(1000), 0.1)
broad = gaussian_kl(np.full(1000, 0.05), 0.08, np.zeros(1000), 0.1)
assert broad < narrow / 5, f"A broader posterior around the same weights, possible only at a flat minimum, costs far less: {broad:.0f} vs {narrow:.0f} nats"
rng = np.random.default_rng(3)
X_test = rng.normal(size=(50, 5))
sens = {}
for n in (100, 1600):
    X = rng.normal(size=(n, 5))
    y = X @ np.ones(5) + rng.normal(size=n)
    sens[n] = ridge_sensitivity(X, y, 0.1, X_test)
assert 8 < sens[100] / sens[1600] < 32, f"Replacing one example moves ridge regression by O(1/n): sixteen times the data, about a sixteenth of the change ({sens[100]:.4f} vs {sens[1600]:.5f})"
X = rng.normal(size=(200, 5)); y = X @ np.ones(5) + rng.normal(size=200)
assert ridge_sensitivity(X, y, 10.0, X_test) < ridge_sensitivity(X, y, 0.01, X_test), "Stronger regularisation is more stable"
assert abs(sgd_stability(1.0, [0.1] * 1000, 50000) - 0.004) < 1e-12, "2ρ² Σηₜ / n"
assert abs(kl_bernoulli(1.0, 0.5) - math.log(2)) < 1e-12, "With q = 1 only the first term counts"
assert abs(pac_bayes_bound(0.0, 0.0, 100, 0.05) - (1 - 400 ** (-1 / 100))) < 1e-9 and abs(pac_bayes_sqrt_bound(0.0, 0.0, 100, 0.05) - math.sqrt(math.log(400) / 200)) < 1e-12, "With no KL cost the confidence term is left: ln(2√100 / 0.05) = ln 400"
assert abs(gaussian_kl([3.0, 4.0], 1.0, [0.0, 0.0], 2.0) - 0.5 * (0.5 + 6.25 - 2 + 4 * math.log(2))) < 1e-12, "½[2 × 1/4 + 25/4 - 2 + 2 × 2 × ln(2/1)]"
def ridge_by_lstsq(X, y, lam):
    n, d = X.shape
    return np.linalg.lstsq(np.vstack([X / np.sqrt(n), np.sqrt(lam) * np.eye(d)]), np.r_[y / np.sqrt(n), np.zeros(d)], rcond=None)[0]
draw, moves = np.random.default_rng(5), []
for _ in range(3):
    i, new_x, new_y = draw.integers(200), draw.normal(size=5), draw.normal()
    Xr, yr = X.copy(), y.copy()
    Xr[i], yr[i] = new_x, new_y
    moves.append(np.abs(X_test @ (ridge_by_lstsq(Xr, yr, 0.1) - ridge_by_lstsq(X, y, 0.1))).max())
assert np.isclose(ridge_sensitivity(X, y, 0.1, X_test, trials=3, seed=5), np.mean(moves)), "Each round replaces one example of the original data, refits, and records the largest change in a prediction"
assert abs(sgd_stability(2.0, [0.1, 0.2], 10) - 0.24) < 1e-12, "2 × 2² × 0.3 / 10"
--- hint
`kl_bernoulli(q, p)` increases as p moves above q, so bisection works: keep the lower end where the KL is still within the budget. For `ridge_sensitivity`, copy X and y before replacing a row, so every trial starts from the original data.
:::

:::quiz
Q: In the PAC-Bayes bound, what plays the role that ln|H| plays in the union bound?
+ The KL divergence of the posterior from the prior
- The number of parameters of the network, times the logarithm of n
- The VC dimension of the network, divided by the sample size
E: That's KL(Q ‖ P), with the prior P fixed before seeing the data. With a uniform prior over a finite class and a posterior concentrated on one hypothesis, KL(Q ‖ P) is exactly ln|H|.

Q: Why does a flat minimum help a PAC-Bayes bound?
+ A broad posterior there still has a low training error
- Flat minima have fewer parameters
- It makes the prior depend on the data, which the bound then rewards
E: A broad posterior has a small KL from a broad prior. Gaussian KL shrinks as the posterior variance approaches the prior's, but only flat regions keep the training loss low under that noise.

Q: Ridge regression with regularisation λ is β-uniformly stable. How does β scale with the number of examples n?
+ Like 1/(λn)
- Like 1/√n, independent of λ
- It doesn't depend on n
E: Strong convexity of the objective limits how far one changed example can move the minimiser.

Q: According to Hardt and others (2016), which change makes SGD on a convex problem more stable?
+ Fewer steps or smaller step sizes
- More epochs, with the same step sizes
- Larger step sizes, for the same number of steps
E: The bound is 2ρ²Σηₜ/n, so the total step length is what counts: "train faster, generalise better".

Q: A PAC-Bayes certificate has empirical error 0.02 and complexity term (KL + ln(2√n/δ))/n = 0.08. Which form of the bound is tighter?
+ The kl form, at about 0.13
- The square-root form, at about 0.10
- They are always equal
E: The square-root form gives about 0.22. When the empirical error is small, inverting the Bernoulli KL gives a bound that grows roughly linearly rather than as a square root.
:::
