---
id: double-descent
title: Double Descent and Overparameterisation
summary: When bigger models get better after the interpolation threshold. The peak at the threshold, minimum-norm solutions, and what double descent means for practice.
minutes: 22
xp: 100
tags: double descent, overparameterisation, learning theory
---

Classical statistics draws a U: as a model grows, test error falls (less bias) then rises (more variance). Modern deep learning keeps making models bigger and they keep getting better. **Double descent** reconciles the two pictures.

## The curve

Plot test error against model size (parameters, or features in a regression):

1. **Classical regime**: the U-shape you know.
2. **Interpolation threshold**: when the number of parameters roughly equals the number of training examples, the model can just barely fit the training data exactly. It's forced to contort itself through every noisy point, and test error **peaks**, often dramatically.
3. **Overparameterised regime**: beyond the threshold, there are infinitely many ways to fit the data exactly. The training procedure picks a particularly *smooth* one, and test error **descends again**, often below the classical minimum.

Belkin et al. (2019) documented the phenomenon across model families; Nakkiran et al. (2019) showed it in deep networks, as a function of model size, and even of training time and dataset size.

:::widget bias-variance
{"degree": 12}
:::

## Why the peak happens

Take linear regression with $p$ features and $n$ examples. When $p = n$, the system $X w = y$ has exactly one solution, and $X$ is typically **ill-conditioned**: its smallest singular values are tiny, so the solution $w = X^{-1}y$ amplifies noise enormously. A little label noise produces huge weights and wild predictions.

## Why it descends again

When $p > n$, many weight vectors fit the data exactly. Least squares computed with the pseudo-inverse, or gradient descent started from zero, returns the **minimum-norm** interpolating solution:

$$\hat w = X^\top (XX^\top)^{-1} y = X^+ y.$$

As $p$ grows, there's more room to fit the data with small weights, the minimum norm falls, and the predictor becomes smoother: an implicit form of regularisation. The extra parameters aren't fitting more noise; they let the noise be absorbed harmlessly.

## What it means in practice

- **The peak is avoidable.** Explicit regularisation (ridge, weight decay), early stopping or more data smooths it out; with well-tuned regularisation the curve is often monotone.
- **Bigger can be better** even past the point of fitting the training data perfectly, which is consistent with large models' practical success.
- **More data can hurt** near the threshold: adding samples moves the threshold, which can temporarily increase test error for a fixed model size. It's a reminder to tune regularisation whenever data size changes.

:::exercise
id: theory-double-descent
title: Watch the interpolation peak
--- prompt
Write `test_error(p, n=40, noise=0.5, seed=0)`: draw `n` training and 500 test inputs of dimension 100 from a standard normal (use `np.random.default_rng(seed)`, training inputs first), make targets $y = x^\top \beta + \text{noise}$ with $\beta$ drawn as `rng.normal(size=100) / 10` **after** the inputs, and noise `noise * rng.normal(...)` for the training targets only. Fit a model that uses only the first `p` features with the **minimum-norm** least-squares solution (`np.linalg.pinv`), and return its mean squared error on the test set against the noiseless test targets.
--- starter
import numpy as np

def test_error(p, n=40, noise=0.5, seed=0):
    return 0.0
--- solution
import numpy as np

def test_error(p, n=40, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    Xtr = rng.normal(size=(n, 100))
    Xte = rng.normal(size=(500, 100))
    beta = rng.normal(size=100) / 10
    ytr = Xtr @ beta + noise * rng.normal(size=n)
    yte = Xte @ beta
    w = np.linalg.pinv(Xtr[:, :p]) @ ytr
    return float(np.mean((Xte[:, :p] @ w - yte) ** 2))
--- tests
import numpy as np
errs = {p: np.mean([test_error(p, seed=s) for s in range(20)]) for p in (10, 20, 38, 40, 42, 60, 100)}
assert errs[40] > 3 * errs[20], "Test error should spike at the interpolation threshold p = n = 40"
assert errs[100] < errs[40] / 3, "…and come back down when the model is heavily overparameterised"
assert errs[42] < errs[40] and errs[38] < errs[40], "The peak sits at p = n"
many = np.mean([test_error(100, n=400, seed=s) for s in range(20)])
assert abs(many - 0.084) < 0.015, f"With 400 examples and every feature, the error should be close to noise² × p / (n - p - 1) = 0.084; got {many:.3f}"
assert test_error(100, n=200, noise=0.0) < 1e-12, "Without noise, 200 examples pin down all 100 coefficients"
missing = np.mean([test_error(50, n=400, noise=0.0, seed=s) for s in range(20)])
assert abs(missing - 0.57) < 0.08, f"Half the features are missing, and they carry 50 × 0.1² = 0.5 of the variance; got {missing:.3f}"
--- hint
`w = np.linalg.pinv(Xtr[:, :p]) @ ytr` gives the minimum-norm least-squares fit for any p.
:::

:::quiz
Q: Where does the double-descent peak in test error occur?
+ Where the model can just barely fit the data
- At the smallest model size that can be trained
- Where the training error is at its highest point
E: This is called the interpolation threshold. Around p ≈ n the fit is forced through every noisy point with ill-conditioned weights.

Q: Which solution does gradient descent from zero find for underdetermined least squares?
+ The minimum-norm interpolating solution
- A random interpolating solution
- The solution with the largest weights
E: Gradient descent never leaves the row space of X, which pins it to the minimum-norm solution.

Q: What reliably removes the double-descent peak?
+ Well-tuned ridge or weight decay
- Removing training data, until the model has more parameters than examples
- Increasing the learning rate
E: Regularisation tames the ill-conditioning at the threshold.

Q: Near the interpolation threshold, adding more training data to a fixed-size model can…
+ Raise the test error for a while
- Never hurt, because more data always helps
- Always halve the test error, as noise averages out
E: It moves the threshold. This "sample-wise" double descent is why regularisation should be retuned when data size changes.
:::
