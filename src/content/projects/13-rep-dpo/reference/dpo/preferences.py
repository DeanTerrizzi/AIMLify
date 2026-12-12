"""Comparisons, and the Bradley-Terry reward model that RLHF fits to them.

The rewards are a table, like the policy, so the comparisons can be added up first: counts[x, i, j] is how many
times response i beat response j on prompt x. Each loss then costs the same however many comparisons there are.
"""
import numpy as np

from .world import sigmoid


def tally(prompt, chosen, rejected, shape):
    """counts[x, i, j]: how many comparisons on prompt x preferred response i to response j. `shape` is
    (prompts, responses)."""
    counts = np.zeros((shape[0], shape[1], shape[1]))
    np.add.at(counts, (prompt, chosen, rejected), 1)
    return counts


def preference_loss(reward, counts, weight_decay=0.0):
    """The Bradley-Terry loss of a reward table: -log sigmoid(r_chosen - r_rejected), averaged over the
    comparisons, plus weight_decay / 2 times the sum of the squared rewards. Returns (loss, gradient)."""
    margin = reward[:, :, None] - reward[:, None, :]
    n = counts.sum()
    loss = np.sum(counts * np.logaddexp(0.0, -margin)) / n + 0.5 * weight_decay * np.sum(reward ** 2)
    pull = counts * sigmoid(-margin) / n
    grad = pull.sum(axis=1) - pull.sum(axis=2) + weight_decay * reward
    return float(loss), grad


def fit_reward_model(counts, weight_decay=1e-3, steps=1000, lr=50.0):
    """A reward table fitted to the comparisons by gradient descent on preference_loss, starting from zero."""
    reward = np.zeros(counts.shape[:2])
    for _ in range(steps):
        _, grad = preference_loss(reward, counts, weight_decay)
        reward = reward - lr * grad
    return reward


def agreement(a, b):
    """The share of pairs of responses, within each prompt, that reward tables a and b put in the same order. A
    tie in either table counts as half."""
    i, j = np.triu_indices(a.shape[1], k=1)
    same = np.sign(a[:, i] - a[:, j]) * np.sign(b[:, i] - b[:, j])
    return float(np.mean((same + 1) / 2))
