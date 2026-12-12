"""A toy language model with a hidden reward, small enough that everything can be computed exactly.

It has 16 prompts, and each prompt has 8 possible responses. A policy is a table of logits with one row per prompt
and one column per response, and its probabilities are the softmax of each row. The reference policy is the model
before preference tuning. The true reward is a hidden table of the same shape: the labellers follow it, and the
analysis uses it to score policies, but the training methods never see it.
"""
import numpy as np


def log_softmax(z):
    """Log-probabilities from logits, row by row, safe for large values."""
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def sigmoid(z):
    """The logistic function 1 / (1 + exp(-z)), safe for large values."""
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=float)))


class World:
    def __init__(self, prompts=16, responses=8, seed=0):
        rng = np.random.default_rng(seed)
        self.reward = rng.normal(size=(prompts, responses))
        self.ref = log_softmax(rng.normal(size=(prompts, responses)))

    @property
    def shape(self):
        return self.ref.shape

    def sample_pairs(self, n, seed=0, certain=False):
        """n labelled comparisons, as three integer arrays: prompt, chosen and rejected.

        Each comparison picks a prompt at random, draws two different responses from the reference policy and asks
        a labeller which is better. Labellers follow the Bradley-Terry model: the first response wins with
        probability sigmoid(r_first - r_second). With certain=True they always pick the higher reward."""
        rng = np.random.default_rng(seed)
        prompts, responses = self.shape
        prompt = rng.integers(0, prompts, size=n)
        # Adding Gumbel noise to the log-probabilities and keeping the two largest values draws two different
        # responses, each in proportion to its probability.
        order = np.argsort(-(self.ref[prompt] + rng.gumbel(size=(n, responses))), axis=1)
        first, second = order[:, 0], order[:, 1]
        gap = self.reward[prompt, first] - self.reward[prompt, second]
        first_wins = gap > 0 if certain else rng.random(n) < sigmoid(gap)
        return prompt, np.where(first_wins, first, second), np.where(first_wins, second, first)
