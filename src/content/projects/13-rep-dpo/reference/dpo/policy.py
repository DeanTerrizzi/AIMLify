"""Policies as tables, and the KL-regularised objective that the reinforcement learning stage of RLHF optimises.

Prompts are equally likely, so an average over prompts is a plain mean over the rows.
"""
import numpy as np

from .world import log_softmax


def kl(theta, ref):
    """KL(pi || pi_ref) for the policy with logits `theta` and the reference log-probabilities `ref`, averaged
    over prompts."""
    logp = log_softmax(theta)
    return float(np.mean(np.sum(np.exp(logp) * (logp - ref), axis=1)))


def expected_reward(theta, reward):
    """The average reward of the policy with logits `theta`: over its responses, then over prompts."""
    return float(np.mean(np.sum(np.exp(log_softmax(theta)) * reward, axis=1)))


def objective(theta, ref, reward, beta):
    """The KL-regularised objective: the expected reward minus beta times the KL from the reference."""
    return expected_reward(theta, reward) - beta * kl(theta, ref)


def optimal_policy(ref, reward, beta):
    """The log-probabilities of the policy that maximises the objective, pi_ref * exp(reward / beta) / Z."""
    return log_softmax(ref + reward / beta)


def policy_gradient(ref, reward, beta, steps=3000):
    """Maximise the objective by exact policy-gradient ascent on the logits, starting from the reference, with
    step size 1 / beta. Returns the logits."""
    theta = np.array(ref, dtype=float)
    for _ in range(steps):
        logp = log_softmax(theta)
        p = np.exp(logp)
        g = reward - beta * (logp - ref)
        theta = theta + p * (g - np.sum(p * g, axis=1, keepdims=True)) / beta
    return theta


def tv_distance(a, b):
    """How different two policies (tables of logits) are: the total-variation distance, half the summed absolute
    difference in probabilities, at the prompt where it is largest."""
    pa, pb = np.exp(log_softmax(a)), np.exp(log_softmax(b))
    return float(np.max(0.5 * np.abs(pa - pb).sum(axis=1)))
