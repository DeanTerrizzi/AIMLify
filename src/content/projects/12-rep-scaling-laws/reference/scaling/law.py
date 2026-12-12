"""Fitting scaling laws, and using one to spend a compute budget."""
import numpy as np

EXPONENTS = np.round(np.arange(0.05, 1.5001, 0.01), 2)


def fit_power_law(x, y):
    """Fit y = coefficient * x ** exponent by least squares on log y against log x.
    Returns (exponent, coefficient, r2), where r2 is the R-squared of the straight line on the log-log scale."""
    lx, ly = np.log(np.asarray(x, dtype=float)), np.log(np.asarray(y, dtype=float))
    slope, intercept = np.polyfit(lx, ly, 1)
    resid = ly - (slope * lx + intercept)
    r2 = 1.0 - np.sum(resid ** 2) / np.sum((ly - ly.mean()) ** 2)
    return float(slope), float(np.exp(intercept)), float(r2)


def fit_law(N, D, L, alphas=EXPONENTS, betas=EXPONENTS):
    """Fit L = E + A / N ** alpha + B / D ** beta to every run.

    For each (alpha, beta) on the grids the law is linear in E, A and B: solve for them by least squares on the
    relative error, (prediction - L) / L, and skip any solution with a negative coefficient. Return the best as
    {'E', 'A', 'B', 'alpha', 'beta', 'error'}, where error is the root mean square relative error, or None if
    every pair needs a negative coefficient."""
    N, D, L = (np.asarray(v, dtype=float) for v in (N, D, L))
    ones = np.ones(len(L))
    best = None
    for a in alphas:
        for b in betas:
            Phi = np.stack([ones, N ** -a, D ** -b], axis=1) / L[:, None]
            coef = np.linalg.lstsq(Phi, ones, rcond=None)[0]
            if np.any(coef < 0):
                continue
            err = float(np.sqrt(np.mean((Phi @ coef - 1.0) ** 2)))
            if best is None or err < best['error']:
                best = {'E': float(coef[0]), 'A': float(coef[1]), 'B': float(coef[2]), 'alpha': float(a), 'beta': float(b), 'error': err}
    return best


def predict(law, N, D):
    """The law's loss for a model of size N trained on D examples (numbers or arrays)."""
    N, D = np.asarray(N, dtype=float), np.asarray(D, dtype=float)
    return law['E'] + law['A'] * N ** -law['alpha'] + law['B'] * D ** -law['beta']


def optimal_size(law, C):
    """The model size N and data size D = C / N with the lowest predicted loss for a compute budget C = N * D.

    Setting the derivative of A / N ** alpha + B * (N / C) ** beta to zero gives
    N = (alpha * A / (beta * B)) ** (1 / (alpha + beta)) * C ** (beta / (alpha + beta))."""
    a, b = law['alpha'], law['beta']
    N = (a * law['A'] / (b * law['B'])) ** (1.0 / (a + b)) * C ** (b / (a + b))
    return float(N), float(C / N)


def optimal_exponent(law):
    """How fast the best model size grows with compute: N grows like C ** (beta / (alpha + beta))."""
    return law['beta'] / (law['alpha'] + law['beta'])
