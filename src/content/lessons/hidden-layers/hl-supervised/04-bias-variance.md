---
id: bias-variance
title: Overfitting and the Bias–Variance Trade-off
summary: Why training error lies, how model capacity trades bias for variance, learning curves, and choosing complexity with validation data.
minutes: 18
xp: 70
tags: overfitting, bias-variance, generalisation
---

A model that scores 99% on its training data and 70% on new data hasn't learned the pattern; it has memorised the examples. This is **overfitting**, and fighting it is a large part of every ML engineer's job.

## Training error lies

Training error measures how well the model fits data it has already seen. Make the model flexible enough and the training error can always reach zero: a polynomial of degree $n - 1$ passes through any $n$ points. What we care about is the **generalisation error** on new data from the same distribution, which we estimate on a held-out set.

:::widget bias-variance
{"degree": 9}
:::

## Bias and variance

Imagine retraining your model many times on different random training sets drawn from the same source. For squared error, the expected test error at a point decomposes into three parts:

$$\begin{aligned} \E\big[(y - \hat f(x))^2\big] &= \underbrace{\big(\E[\hat f(x)] - f(x)\big)^2}_{\text{bias}^2} \\[0.8em] &\quad + \underbrace{\E\Big[\big(\hat f(x) - \E[\hat f(x)]\big)^2\Big]}_{\text{variance}} \\[0.8em] &\quad + \underbrace{\sigma^2}_{\text{noise}} \end{aligned}$$

- **Bias**: error from the model being too simple to capture the truth, even on average. A straight line fitted to a sine wave is biased however much data you have.
- **Variance**: error from the model being so flexible that it changes a lot with the particular training sample, chasing noise.
- **Noise**: irreducible error in the labels themselves. No model can beat it.

Simple models have high bias and low variance; flexible models the reverse. The best test error sits in between, and where "in between" falls depends on how much data you have and how noisy it is.

## Diagnosing with learning curves

Plot training and validation error as the training set grows:

| Pattern | Diagnosis | What helps |
|---|---|---|
| Both errors high and close together | **High bias** (underfitting) | A bigger model, better features, less regularisation |
| Low training error, much higher validation error | **High variance** (overfitting) | More data, regularisation, a simpler model, early stopping |

More data is the cure for variance, not for bias: if both curves have flattened out at a high error, collecting more data won't help.

## Choosing complexity: the validation set

Split your data three ways:

1. **Training set**: fit the parameters.
2. **Validation set**: choose hyperparameters (degree, regularisation strength, architecture) by comparing validation error.
3. **Test set**: touch it **once**, at the end, to report the final estimate.

If you tune on the test set, it stops being an honest estimate: you've overfit to it. When data is scarce, cross-validation (next module) reuses it more efficiently.

:::callout note A modern twist
Classical theory draws a U-shaped test-error curve. Very large neural networks sometimes show a second descent: test error falls again once the model is big enough to interpolate the training data smoothly. You'll meet this **double descent** in the Latent Space track. The bias–variance picture is still the right first tool.
:::

:::exercise
id: bv-choose-degree
title: Choose the degree on validation data
--- prompt
Write `best_degree(x_tr, y_tr, x_va, y_va, max_degree)` that fits a polynomial of each degree from 0 to `max_degree` to the training data with `np.polyfit`, measures mean squared error on the validation data with `np.polyval`, and returns a tuple `(best_degree, val_errors)`, where `val_errors` is the list of validation MSEs by degree.
--- starter
import numpy as np

def best_degree(x_tr, y_tr, x_va, y_va, max_degree=10):
    return max_degree, [0.0] * (max_degree + 1)
--- solution
import numpy as np

def best_degree(x_tr, y_tr, x_va, y_va, max_degree=10):
    errs = []
    for d in range(max_degree + 1):
        coef = np.polyfit(x_tr, y_tr, d)
        errs.append(float(np.mean((np.polyval(coef, x_va) - y_va) ** 2)))
    return int(np.argmin(errs)), errs
--- tests
import numpy as np
import warnings
warnings.simplefilter("ignore")
rng = np.random.default_rng(4)
x_tr = rng.uniform(-1, 1, 25)
y_tr = 1 - 2 * x_tr + 3 * x_tr ** 3 + rng.normal(0, 0.15, 25)
x_va = rng.uniform(-1, 1, 400)
y_va = 1 - 2 * x_va + 3 * x_va ** 3 + rng.normal(0, 0.15, 400)
d, errs = best_degree(x_tr, y_tr, x_va, y_va, max_degree=12)
assert len(errs) == 13, "One validation error per degree, 0 through max_degree"
assert 3 <= d <= 5, f"The truth is a cubic, so the best degree should be about 3 (got {d})"
assert errs[1] > errs[3], "A straight line underfits the cubic"
assert errs[12] > errs[d], "A degree-12 fit on 25 points overfits"
assert abs(errs[0] - np.mean((y_va - y_tr.mean()) ** 2)) < 1e-9, "Degree 0 predicts the training mean, so its error is the mean squared distance from it"
--- hint
Loop over degrees, fit with `np.polyfit(x_tr, y_tr, d)`, evaluate with `np.polyval(coef, x_va)`, and keep the errors in a list.
:::

:::quiz
Q: Training error 2%, validation error 25%. What is the most likely problem?
+ High variance (overfitting)
- High bias (underfitting)
- Irreducible noise
E: A big gap between training and validation error is the signature of overfitting.

Q: Training and validation errors are both 30% and have stopped improving as you add data. What should you try?
- Collect much more data, until the two errors begin to drop
+ A more flexible model or better features
- Stronger regularisation
E: Both errors high and converged means bias: the model can't represent the pattern. More data won't fix that.

Q: Which part of the expected error can no model reduce?
- Bias, however flexible it is
- Variance, however much data it has
+ Noise in the labels
E: The noise term σ² is called irreducible error, because it's a property of the data, not the model.

Q: Why should the test set be used only once, at the end?
+ Choosing anything based on test results makes the test estimate optimistic
- Test data degrades when it is read repeatedly
- The test set is always smaller than the validation set
E: Every decision made using the test set leaks information from it, so it stops being an unbiased estimate.
:::
