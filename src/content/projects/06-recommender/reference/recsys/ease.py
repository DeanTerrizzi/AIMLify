"""EASE (Steck, 2019): a linear item-to-item model with a closed-form solution."""
import numpy as np


def ease(train, reg=200.0):
    """The item-to-item weights B that minimise |X - X B|^2 + reg |B|^2 with a zero diagonal, so that no item
    predicts itself. With P = (X^T X + reg I)^-1, the solution is B_ij = -P_ij / P_jj off the diagonal.
    Scores are train @ B."""
    P = np.linalg.inv(train.T @ train + reg * np.eye(train.shape[1]))
    B = -P / np.diag(P)
    np.fill_diagonal(B, 0.0)
    return B
