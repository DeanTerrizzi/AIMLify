---
id: preferences
title: Learn a reward from comparisons
file: dpo/preferences.py
kind: code
xp: 60
minutes: 30
---
--- prompt
RLHF starts with people comparing responses. Here simulated labellers do it: `world.sample_pairs(n, seed)` returns three arrays, `prompt`, `chosen` and `rejected`, with one entry per comparison. The labellers follow the **Bradley–Terry model** (Bradley and Terry, 1952): they prefer response $i$ to response $j$ with probability $\sigma(r_i - r_j)$, where $\sigma$ is the logistic function. They usually pick the better response but not always, and close calls are nearly coin flips.

A reward model turns comparisons back into rewards. It chooses rewards $\hat r$ that make the observed choices likely, by minimising the average of $-\log \sigma(\hat r_{\text{chosen}} - \hat r_{\text{rejected}})$. Only differences matter, so the rewards are pinned down only up to a constant for each prompt.

The rewards here are a table, like the policy, so the comparisons can be counted first. Write, in `dpo/preferences.py`:

1. **`tally(prompt, chosen, rejected, shape)`**: an array `counts` of shape `(prompts, responses, responses)`, where `counts[x, i, j]` is how many comparisons on prompt `x` preferred response `i` to response `j`. A plain `counts[prompt, chosen, rejected] += 1` counts a repeated comparison only once, so use `np.add.at(counts, (prompt, chosen, rejected), 1)`.
2. **`preference_loss(reward, counts, weight_decay=0.0)`** returns `(loss, gradient)`. With margins $m_{xij} = \hat r_{xi} - \hat r_{xj}$, counts $c_{xij}$ and $n$ comparisons in all, the loss is
   $$\frac{1}{n} \sum_{x, i, j} c_{xij} \log\big(1 + e^{-m_{xij}}\big),$$
   plus `weight_decay / 2` times the sum of the squared rewards. Use `np.logaddexp(0, -m)` for $\log(1 + e^{-m})$, which is safe for large margins. Each comparison pulls the chosen reward up and the rejected one down, both by $\sigma(-m)/n$: the more surprising the choice, the harder the pull.
3. **`fit_reward_model(counts, weight_decay=1e-3, steps=1000, lr=50.0)`**: start from zeros and take `steps` steps of gradient descent. The step is large because each reward takes part in only a small share of the comparisons, so its gradient is small.

A real reward model is a neural network. Stopping training early, and having to share its parameters across many responses, keep it from overfitting. A table has neither defence, so it gets a little weight decay instead. `agreement`, which counts the pairs of responses that two reward tables put in the same order, is written for you.
--- starter
"""Comparisons, and the Bradley-Terry reward model that RLHF fits to them.

The rewards are a table, like the policy, so the comparisons can be added up first: counts[x, i, j] is how many
times response i beat response j on prompt x. Each loss then costs the same however many comparisons there are.
"""
import numpy as np

from .world import sigmoid


def tally(prompt, chosen, rejected, shape):
    """counts[x, i, j]: how many comparisons on prompt x preferred response i to response j. `shape` is
    (prompts, responses)."""
    # TODO
    raise NotImplementedError('tally')


def preference_loss(reward, counts, weight_decay=0.0):
    """The Bradley-Terry loss of a reward table: -log sigmoid(r_chosen - r_rejected), averaged over the
    comparisons, plus weight_decay / 2 times the sum of the squared rewards. Returns (loss, gradient)."""
    # TODO
    raise NotImplementedError('preference_loss')


def fit_reward_model(counts, weight_decay=1e-3, steps=1000, lr=50.0):
    """A reward table fitted to the comparisons by gradient descent on preference_loss, starting from zero."""
    # TODO
    raise NotImplementedError('fit_reward_model')


def agreement(a, b):
    """The share of pairs of responses, within each prompt, that reward tables a and b put in the same order. A
    tie in either table counts as half."""
    i, j = np.triu_indices(a.shape[1], k=1)
    same = np.sign(a[:, i] - a[:, j]) * np.sign(b[:, i] - b[:, j])
    return float(np.mean((same + 1) / 2))
--- hint
`margin = reward[:, :, None] - reward[:, None, :]` gives every margin at once: `margin[x, i, j]` is $\hat r_{xi} - \hat r_{xj}$. Multiply `np.logaddexp(0, -margin)` by `counts`, sum, and divide by `n = counts.sum()`.
--- hint
With `pull = counts * sigmoid(-margin) / n`, response `i`'s pulls as the chosen one are `pull.sum(axis=2)` and its pulls as the rejected one are `pull.sum(axis=1)`. The gradient is `pull.sum(axis=1) - pull.sum(axis=2) + weight_decay * reward`. Gradient descent subtracts it, so chosen responses go up and rejected ones go down.
--- tests
import numpy as np

from dpo import World
from dpo.preferences import agreement, fit_reward_model, preference_loss, tally

WORLD = World(seed=2)
COUNTS = tally(*WORLD.sample_pairs(300, seed=0), WORLD.shape)


def test_tally_counts_repeats():
    counts = tally(np.array([0, 0, 1, 0]), np.array([2, 2, 0, 1]), np.array([1, 1, 2, 2]), (2, 3))
    assert counts.shape == (2, 3, 3)
    assert counts[0, 2, 1] == 2, 'the same comparison twice counts twice'
    assert counts[1, 0, 2] == 1 and counts[0, 1, 2] == 1 and counts.sum() == 4


def test_the_loss_at_zero_is_log_two():
    loss, grad = preference_loss(np.zeros(WORLD.shape), COUNTS)
    assert abs(loss - np.log(2)) < 1e-12, 'with equal rewards every choice is a coin flip'
    assert grad.shape == WORLD.shape and abs(grad.sum()) < 1e-12, 'every pull up is matched by a pull down'


def test_the_gradient_matches_finite_differences():
    reward = np.random.default_rng(1).normal(size=WORLD.shape)
    _, grad = preference_loss(reward, COUNTS, weight_decay=0.1)
    for x, i in [(0, 0), (3, 5), (15, 7)]:
        step = np.zeros(WORLD.shape)
        step[x, i] = 1e-6
        numeric = (preference_loss(reward + step, COUNTS, 0.1)[0] - preference_loss(reward - step, COUNTS, 0.1)[0]) / 2e-6
        assert abs(numeric - grad[x, i]) < 1e-7, f'reward[{x}, {i}]'


def test_big_margins_are_safe():
    counts = tally(np.array([0]), np.array([0]), np.array([1]), (1, 2))
    loss, grad = preference_loss(np.array([[-500.0, 500.0]]), counts)
    assert np.isfinite(loss) and abs(loss - 1000) < 1e-9, 'use np.logaddexp(0, -margin)'
    assert np.allclose(grad, [[-1.0, 1.0]]), 'a hopelessly wrong reward gets the full pull'


def test_the_reward_model_learns_the_order():
    counts = tally(*WORLD.sample_pairs(20000, seed=3), WORLD.shape)
    reward = fit_reward_model(counts)
    _, grad = preference_loss(reward, counts, 1e-3)
    assert np.abs(grad).max() < 1e-8, 'after 1,000 steps the fit should have converged'
    assert agreement(reward, WORLD.reward) > 0.85
