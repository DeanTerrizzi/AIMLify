"""DPO and IPO: training the policy on comparisons directly, with no reward model and no reinforcement learning."""
import numpy as np

from .preferences import preference_loss


def implied_reward(theta, ref, beta):
    """The reward a policy implies, beta * (theta - ref). It differs from beta * log(pi / pi_ref) only by a constant
    for each prompt, which cancels in every comparison."""
    return beta * (theta - ref)


def dpo_loss(theta, ref, counts, beta, weight_decay=0.0):
    """The DPO loss: the Bradley-Terry loss of the policy's implied reward. Returns (loss, gradient with respect
    to theta)."""
    loss, grad = preference_loss(implied_reward(theta, ref, beta), counts, weight_decay)
    return loss, beta * grad


def ipo_loss(theta, ref, counts, tau):
    """The IPO loss: (h - 1 / (2 tau)) ** 2 averaged over the comparisons, where h is the chosen response's
    theta - ref minus the rejected one's. Returns (loss, gradient with respect to theta)."""
    d = theta - ref
    gap = d[:, :, None] - d[:, None, :] - 1.0 / (2.0 * tau)
    n = counts.sum()
    push = 2.0 * counts * gap / n
    return float(np.sum(counts * gap ** 2) / n), push.sum(axis=2) - push.sum(axis=1)


def train_dpo(ref, counts, beta, weight_decay=0.0, steps=1000, lr=50.0):
    """Gradient descent on dpo_loss, starting from the reference, with step size lr / beta ** 2."""
    theta = np.array(ref, dtype=float)
    for _ in range(steps):
        _, grad = dpo_loss(theta, ref, counts, beta, weight_decay)
        theta = theta - lr / beta ** 2 * grad
    return theta


def train_ipo(ref, counts, tau, steps=1000, lr=4.0):
    """Gradient descent on ipo_loss, starting from the reference."""
    theta = np.array(ref, dtype=float)
    for _ in range(steps):
        _, grad = ipo_loss(theta, ref, counts, tau)
        theta = theta - lr * grad
    return theta
