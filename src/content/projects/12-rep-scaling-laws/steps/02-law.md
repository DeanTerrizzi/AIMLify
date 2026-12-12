---
id: law
title: Fit the law
file: scaling/law.py
kind: code
xp: 70
minutes: 40
---
--- prompt
Kaplan and others (2020) found that a language model's loss falls as a **power law** in its size, $L \propto N^{-\alpha}$, when data isn't the limit, and as a power law in data when size isn't. A power law is a straight line on log-log axes. Hoffmann and others (2022) fitted one formula to hundreds of runs at once:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

$E$ is the loss no model can beat, the second term is what a model of size $N$ can't represent, and the third is what $D$ examples can't pin down. A law like this tells you how to spend a budget. Training costs about $C \propto N \times D$, so for a fixed $C$, which $N$ gives the lowest loss?

Write, in `scaling/law.py`:

1. **`fit_power_law(x, y)`**: fit a straight line to $\log y$ against $\log x$ by least squares, and return `(exponent, coefficient, r2)`, so that $y \approx \text{coefficient} \times x^{\text{exponent}}$, with `r2` the $R^2$ of the line on the log scale.
2. **`fit_law(N, D, L, alphas=EXPONENTS, betas=EXPONENTS)`**. For fixed $\alpha$ and $\beta$ the law is **linear** in $E$, $A$ and $B$. So try every pair on the grids, and for each, solve for $(E, A, B)$ by least squares on the **relative** error: divide each row of the design matrix $[1, N^{-\alpha}, D^{-\beta}]$ by its $L$, and fit it to a column of ones. Skip any pair whose solution has a negative coefficient. Return the best pair as `{'E', 'A', 'B', 'alpha', 'beta', 'error'}`, where `error` is the root mean square relative error, or `None` if every pair needs a negative coefficient. Relative error treats a 10% miss on a small loss the same as on a large one.
3. **`predict(law, N, D)`**, for numbers or arrays.
4. **`optimal_size(law, C)`** returns `(N, D)` for the budget $C = N \times D$ with the lowest predicted loss. Substituting $D = C / N$ and setting the derivative to zero gives $N^* = \left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha+\beta)} C^{\beta/(\alpha+\beta)}$.
5. **`optimal_exponent(law)`**: $\beta / (\alpha + \beta)$, how fast the best model size grows with compute. Equal exponents mean you should grow the model and the data at the same rate.
--- starter
"""Fitting scaling laws, and using one to spend a compute budget."""
import numpy as np

EXPONENTS = np.round(np.arange(0.05, 1.5001, 0.01), 2)


def fit_power_law(x, y):
    """Fit y = coefficient * x ** exponent by least squares on log y against log x.
    Returns (exponent, coefficient, r2), where r2 is the R-squared of the straight line on the log-log scale."""
    # TODO
    raise NotImplementedError('fit_power_law')


def fit_law(N, D, L, alphas=EXPONENTS, betas=EXPONENTS):
    """Fit L = E + A / N ** alpha + B / D ** beta to every run.

    For each (alpha, beta) on the grids the law is linear in E, A and B: solve for them by least squares on the
    relative error, (prediction - L) / L, and skip any solution with a negative coefficient. Return the best as
    {'E', 'A', 'B', 'alpha', 'beta', 'error'}, where error is the root mean square relative error, or None if
    every pair needs a negative coefficient."""
    # TODO
    raise NotImplementedError('fit_law')


def predict(law, N, D):
    """The law's loss for a model of size N trained on D examples (numbers or arrays)."""
    # TODO
    raise NotImplementedError('predict')


def optimal_size(law, C):
    """The model size N and data size D = C / N with the lowest predicted loss for a compute budget C = N * D.

    Setting the derivative of A / N ** alpha + B * (N / C) ** beta to zero gives
    N = (alpha * A / (beta * B)) ** (1 / (alpha + beta)) * C ** (beta / (alpha + beta))."""
    # TODO
    raise NotImplementedError('optimal_size')


def optimal_exponent(law):
    """How fast the best model size grows with compute: N grows like C ** (beta / (alpha + beta))."""
    # TODO
    raise NotImplementedError('optimal_exponent')
--- hint
For `fit_power_law`: `slope, intercept = np.polyfit(np.log(x), np.log(y), 1)`, and the coefficient is `np.exp(intercept)`. $R^2$ is $1 - \sum \text{residual}^2 / \sum (\log y - \overline{\log y})^2$.
--- hint
In `fit_law`, inside the double loop: `Phi = np.stack([ones, N ** -a, D ** -b], axis=1) / L[:, None]`, then `coef = np.linalg.lstsq(Phi, ones, rcond=None)[0]`, and the error is `np.sqrt(np.mean((Phi @ coef - 1) ** 2))`.
--- tests
import numpy as np

from scaling.law import fit_law, fit_power_law, optimal_exponent, optimal_size, predict

N = np.repeat([8, 16, 32, 64, 128], 5).astype(float)
D = np.tile([100, 200, 400, 800, 1600], 5).astype(float)
TRUE = {'E': 0.05, 'A': 2.0, 'B': 5.0, 'alpha': 0.4, 'beta': 0.6}


def test_fit_power_law():
    x = np.array([1, 2, 4, 8, 16.0])
    exponent, coefficient, r2 = fit_power_law(x, 3 * x ** -0.5)
    assert abs(exponent + 0.5) < 1e-9 and abs(coefficient - 3) < 1e-9 and abs(r2 - 1) < 1e-9
    noisy = 3 * x ** -0.5 * np.array([1.1, 0.9, 1.05, 0.97, 1.0])
    assert 0.9 < fit_power_law(x, noisy)[2] < 1.0


def test_predict():
    assert abs(predict(TRUE, 16, 400) - (0.05 + 2 * 16 ** -0.4 + 5 * 400 ** -0.6)) < 1e-12
    assert predict(TRUE, N, D).shape == N.shape


def test_fit_law_recovers_a_known_law():
    law = fit_law(N, D, predict(TRUE, N, D), alphas=np.array([0.3, 0.4, 0.5]), betas=np.array([0.5, 0.6, 0.7]))
    assert law['alpha'] == 0.4 and law['beta'] == 0.6
    for k in ('E', 'A', 'B'):
        assert abs(law[k] - TRUE[k]) < 1e-6, k
    assert law['error'] < 1e-9


def test_fit_law_skips_negative_coefficients():
    L = 2.0 * N ** -0.4 + 5.0 * D ** -0.6 - 0.05
    assert fit_law(N, D, L, alphas=np.array([0.4]), betas=np.array([0.6])) is None, 'the only fit needs E = -0.05, which makes no sense: skip it'
    law = fit_law(N, D, L + 0.1, alphas=np.array([0.4]), betas=np.array([0.6]))
    assert abs(law['E'] - 0.05) < 1e-6


def test_optimal_size():
    law = dict(TRUE, error=0.0)
    C = 1e6
    n, d = optimal_size(law, C)
    assert abs(n * d - C) < 1e-6 * C
    grid = np.geomspace(1, C, 20001)
    assert abs(n / grid[np.argmin(predict(law, grid, C / grid))] - 1) < 0.01, 'the size with the lowest predicted loss for this budget'
    assert abs(optimal_exponent(law) - 0.6) < 1e-12
    n4, _ = optimal_size(law, 4 * C)
    assert abs(n4 / n - 4 ** 0.6) < 1e-9, 'four times the budget means 4 ** (beta / (alpha + beta)) times the size'
