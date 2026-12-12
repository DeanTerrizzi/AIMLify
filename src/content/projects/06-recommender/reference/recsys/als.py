"""Implicit-feedback matrix factorisation by alternating least squares (Hu, Koren and Volinsky, 2008)."""
import numpy as np


def ials(train, factors=32, reg=10.0, alpha=10.0, iterations=8, seed=0):
    """User and item factors (U, V) that minimise sum over all pairs of c_ui (p_ui - u_u . v_i)^2 plus
    reg (|U|^2 + |V|^2), where p_ui is 1 if the user viewed the item and 0 if not, and the confidence c_ui is
    1 + alpha p_ui. Starts from small random factors (scale 0.01, seeded), then alternates: solve every user with
    the items fixed, then every item with the users fixed. Scores are U @ V.T."""
    rng = np.random.default_rng(seed)
    U = rng.normal(scale=0.01, size=(train.shape[0], factors))
    V = rng.normal(scale=0.01, size=(train.shape[1], factors))
    by_user = [np.flatnonzero(row) for row in train]
    by_item = [np.flatnonzero(col) for col in train.T]
    for _ in range(iterations):
        U = half_step(V, by_user, reg, alpha)
        V = half_step(U, by_item, reg, alpha)
    return U, V


def half_step(fixed, lists, reg, alpha):
    """Each row's factors, given the other side's factors `fixed`. Row a interacted with the rows lists[a] of
    `fixed`, so its equation is (F^T F + alpha F_a^T F_a + reg I) x = (1 + alpha) F_a^T 1, where F_a holds the viewed rows of F.
    F^T F is the same for every row, so it is computed once."""
    gram = fixed.T @ fixed + reg * np.eye(fixed.shape[1])
    out = np.zeros((len(lists), fixed.shape[1]))
    for a, idx in enumerate(lists):
        F = fixed[idx]
        out[a] = np.linalg.solve(gram + alpha * F.T @ F, (1 + alpha) * F.sum(axis=0))
    return out
