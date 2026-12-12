---
id: policy
title: The best policy has a formula
file: dpo/policy.py
kind: code
xp: 60
minutes: 30
---
--- prompt
In this world a **policy** is a table of logits `theta`, with one row per prompt and one column per response. Its probabilities are the softmax of each row, and `log_softmax(theta)` from `dpo/world.py` gives their logarithms. The reference policy `ref` is stored as log-probabilities, which are logits too. Adding a constant to a row changes nothing.

The reinforcement learning stage of RLHF maximises

$$J(\pi) = \mathbb{E}_{y \sim \pi}\big[r(x, y)\big] - \beta\, \mathrm{KL}(\pi \,\|\, \pi_{\text{ref}}),$$

averaged over prompts, where the KL divergence for one prompt is

$$\mathrm{KL}(\pi \,\|\, \pi_{\text{ref}}) = \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}.$$

The reward pulls the policy toward good responses, and the KL term, weighted by β, pulls it back toward the reference. Write, in `dpo/policy.py`:

1. **`kl(theta, ref)`** and **`expected_reward(theta, reward)`**, each averaged over prompts and returned as a plain `float`. `objective` is written for you and uses them.
2. **`optimal_policy(ref, reward, beta)`**: the log-probabilities of the policy that maximises $J$. DPO rests on this formula: $\pi^*(y \mid x) = \pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta} / Z(x)$, where $Z(x)$ makes each row sum to 1.
3. **`policy_gradient(ref, reward, beta, steps=3000)`**: find the same policy the way RLHF does, by gradient ascent on $J$, without the formula. For one prompt, write $p$ for the policy's probabilities and $g = r - \beta(\log p - \log \pi_{\text{ref}})$. Then the gradient of $J$ with respect to the logits is $p \odot \big(g - \textstyle\sum_y p_y g_y\big)$, where $\odot$ multiplies entry by entry. Start from `theta = ref` and repeat `theta = theta + gradient / beta`, for every prompt at once.

The step size $1/\beta$ is the same as climbing $J/\beta = \mathbb{E}[r/\beta] - \mathrm{KL}$, which has the same KL term for every β. A fixed step would crawl at small β, where the best policy is nearly deterministic and far from the reference.

Real RLHF can't do this exactly. It estimates the gradient from sampled responses, with an algorithm such as PPO (Schulman and others, 2017). Here the average over 8 responses is exact, so policy gradient should land on the formula. Does it?
--- starter
"""Policies as tables, and the KL-regularised objective that the reinforcement learning stage of RLHF optimises.

Prompts are equally likely, so an average over prompts is a plain mean over the rows.
"""
import numpy as np

from .world import log_softmax


def kl(theta, ref):
    """KL(pi || pi_ref) for the policy with logits `theta` and the reference log-probabilities `ref`, averaged
    over prompts."""
    # TODO
    raise NotImplementedError('kl')


def expected_reward(theta, reward):
    """The average reward of the policy with logits `theta`: over its responses, then over prompts."""
    # TODO
    raise NotImplementedError('expected_reward')


def objective(theta, ref, reward, beta):
    """The KL-regularised objective: the expected reward minus beta times the KL from the reference."""
    return expected_reward(theta, reward) - beta * kl(theta, ref)


def optimal_policy(ref, reward, beta):
    """The log-probabilities of the policy that maximises the objective, pi_ref * exp(reward / beta) / Z."""
    # TODO
    raise NotImplementedError('optimal_policy')


def policy_gradient(ref, reward, beta, steps=3000):
    """Maximise the objective by exact policy-gradient ascent on the logits, starting from the reference, with
    step size 1 / beta. Returns the logits."""
    # TODO
    raise NotImplementedError('policy_gradient')


def tv_distance(a, b):
    """How different two policies (tables of logits) are: the total-variation distance, half the summed absolute
    difference in probabilities, at the prompt where it is largest."""
    pa, pb = np.exp(log_softmax(a)), np.exp(log_softmax(b))
    return float(np.max(0.5 * np.abs(pa - pb).sum(axis=1)))
--- hint
`logp = log_softmax(theta)` and `p = np.exp(logp)`. Then `kl` is `np.mean(np.sum(p * (logp - ref), axis=1))`: the sum over responses runs along `axis=1`, and the mean over rows averages over prompts. Wrap the result in `float(...)`.
--- hint
In `policy_gradient`, compute `g = reward - beta * (logp - ref)` for the whole table, then `p * (g - np.sum(p * g, axis=1, keepdims=True))`. `keepdims=True` keeps the row sums as a column, so each one is subtracted from every entry in its row.
--- tests
import numpy as np

from dpo import World
from dpo.policy import expected_reward, kl, objective, optimal_policy, policy_gradient, tv_distance

WORLD = World(prompts=4, responses=5, seed=1)
REF, REWARD = WORLD.ref, WORLD.reward


def test_kl_and_expected_reward_by_hand():
    theta = np.log([[0.25, 0.75], [0.5, 0.5]])
    ref = np.log([[0.5, 0.5], [0.5, 0.5]])
    reward = np.array([[1.0, 3.0], [0.0, 2.0]])
    assert abs(expected_reward(theta, reward) - (2.5 + 1.0) / 2) < 1e-12, 'average over responses, then over prompts'
    expected = (0.25 * np.log(0.5) + 0.75 * np.log(1.5)) / 2
    assert abs(kl(theta, ref) - expected) < 1e-12, 'the second prompt matches the reference, so its KL is 0'
    assert abs(kl(theta + 7.0, ref) - expected) < 1e-12, 'adding a constant to the logits changes nothing'
    assert isinstance(kl(theta, ref), float) and isinstance(expected_reward(theta, reward), float)


def test_the_formula_beats_every_nearby_policy():
    rng = np.random.default_rng(0)
    for beta in (0.1, 1.0):
        best = optimal_policy(REF, REWARD, beta)
        assert np.allclose(np.exp(best).sum(axis=1), 1), 'return log-probabilities: each row of exp(...) sums to 1'
        top = objective(best, REF, REWARD, beta)
        for _ in range(20):
            assert objective(best + 0.3 * rng.normal(size=best.shape), REF, REWARD, beta) < top, f'beta = {beta}'


def test_beta_sets_the_drift():
    drift = [kl(optimal_policy(REF, REWARD, b), REF) for b in (0.1, 1.0, 10.0)]
    assert drift[0] > drift[1] > drift[2] > 0, 'a bigger beta stays closer to the reference'
    assert tv_distance(optimal_policy(REF, REWARD, 1e4), REF) < 1e-3, 'a huge beta stays at the reference'
    greedy = np.argmax(optimal_policy(REF, REWARD, 1e-3), axis=1)
    assert (greedy == REWARD.argmax(axis=1)).all(), 'a tiny beta picks the best response'


def test_one_step_of_policy_gradient():
    beta = 0.5
    p = np.exp(REF)
    expected = REF + p * (REWARD - np.sum(p * REWARD, axis=1, keepdims=True)) / beta
    assert np.allclose(policy_gradient(REF, REWARD, beta, steps=1), expected), 'at the reference, g is just the reward'


def test_policy_gradient_finds_the_formula():
    for beta in (0.2, 1.0, 5.0):
        theta = policy_gradient(REF, REWARD, beta)
        assert tv_distance(theta, optimal_policy(REF, REWARD, beta)) < 0.01, f'beta = {beta}'
