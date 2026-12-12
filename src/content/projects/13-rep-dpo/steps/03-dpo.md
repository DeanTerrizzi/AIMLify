---
id: dpo
title: Skip the reward model
file: dpo/dpo.py
kind: code
xp: 70
minutes: 35
---
--- prompt
Now the trick. Take the formula from step 1, $\pi^*(y \mid x) = \pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta} / Z(x)$, and solve it for the reward:

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

Every policy is the best policy for some reward, and this is that reward. The $\beta \log Z(x)$ term is the same for every response to a prompt, so it cancels in every comparison. Rafailov and others put this **implied reward**,

$$\hat r_\pi(x, y) = \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)},$$

into the reward model's loss. With $y_w$ the chosen response and $y_l$ the rejected one, that gives

$$\mathcal{L}_{\text{DPO}} = -\mathbb{E}\Big[\log \sigma\big(\hat r_\pi(x, y_w) - \hat r_\pi(x, y_l)\big)\Big].$$

Minimising it trains the policy directly on the comparisons, and the reward model and the reinforcement learning disappear.

In this world $\log \pi$ is `theta` minus a constant for each prompt, so the implied reward can be taken as `beta * (theta - ref)`; `implied_reward` is written for you. Write, in `dpo/dpo.py`:

1. **`dpo_loss(theta, ref, counts, beta, weight_decay=0.0)`** returns `(loss, gradient with respect to theta)`. It's `preference_loss` applied to the implied reward. By the chain rule, the gradient with respect to `theta` is β times the gradient with respect to the implied reward.
2. **`ipo_loss(theta, ref, counts, tau)`** returns `(loss, gradient)`. Azar and others (2024) found a weakness in DPO, which you'll test in step 5, and proposed **IPO** to fix it. With $h$ the chosen response's `theta - ref` minus the rejected one's, IPO minimises the average over comparisons of $\left(h - \frac{1}{2\tau}\right)^2$. DPO's loss keeps falling as $h$ grows. IPO's has a target: it wants each winner ahead of its loser by $1/(2\tau)$, and no further.
3. **`train_dpo(ref, counts, beta, weight_decay=0.0, steps=1000, lr=50.0)`** and **`train_ipo(ref, counts, tau, steps=1000, lr=4.0)`**: gradient descent starting from `theta = ref`. DPO's step is `lr / beta ** 2`, which makes the implied reward move exactly as `fit_reward_model` moves its rewards, whatever β is.

The tests check the paper's central claim. DPO with weight decay should land exactly on `optimal_policy(ref, fit_reward_model(counts), beta)`: a reward model, followed by the best policy for it.
--- starter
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
    # TODO
    raise NotImplementedError('dpo_loss')


def ipo_loss(theta, ref, counts, tau):
    """The IPO loss: (h - 1 / (2 tau)) ** 2 averaged over the comparisons, where h is the chosen response's
    theta - ref minus the rejected one's. Returns (loss, gradient with respect to theta)."""
    # TODO
    raise NotImplementedError('ipo_loss')


def train_dpo(ref, counts, beta, weight_decay=0.0, steps=1000, lr=50.0):
    """Gradient descent on dpo_loss, starting from the reference, with step size lr / beta ** 2."""
    # TODO
    raise NotImplementedError('train_dpo')


def train_ipo(ref, counts, tau, steps=1000, lr=4.0):
    """Gradient descent on ipo_loss, starting from the reference."""
    # TODO
    raise NotImplementedError('train_ipo')
--- hint
`dpo_loss` takes two lines: `loss, grad = preference_loss(implied_reward(theta, ref, beta), counts, weight_decay)`, then `return loss, beta * grad`.
--- hint
For IPO, `d = theta - ref` and `gap = d[:, :, None] - d[:, None, :] - 1 / (2 * tau)`. The loss is `np.sum(counts * gap ** 2) / n`. With `push = 2 * counts * gap / n`, the gradient is `push.sum(axis=2) - push.sum(axis=1)`: each response's pushes as the chosen one, minus its pushes as the rejected one.
--- tests
import numpy as np

from dpo import World
from dpo.dpo import dpo_loss, implied_reward, ipo_loss, train_dpo, train_ipo
from dpo.policy import optimal_policy, tv_distance
from dpo.preferences import fit_reward_model, tally

WORLD = World(seed=4)
COUNTS = tally(*WORLD.sample_pairs(2000, seed=0), WORLD.shape)


def numeric_grad(f, theta, x, i, h=1e-6):
    step = np.zeros_like(theta)
    step[x, i] = h
    return (f(theta + step)[0] - f(theta - step)[0]) / (2 * h)


def test_dpo_starts_at_log_two_with_the_right_gradient():
    for beta in (0.1, 2.0):
        loss, _ = dpo_loss(WORLD.ref, WORLD.ref, COUNTS, beta)
        assert abs(loss - np.log(2)) < 1e-12, 'at the reference every implied reward is 0'
    theta = WORLD.ref + np.random.default_rng(0).normal(size=WORLD.shape)
    f = lambda t: dpo_loss(t, WORLD.ref, COUNTS, 0.5, 0.01)
    grad = f(theta)[1]
    for x, i in [(0, 0), (5, 3), (12, 6)]:
        assert abs(numeric_grad(f, theta, x, i) - grad[x, i]) < 1e-7, f'theta[{x}, {i}]'


def test_ipo_value_and_gradient():
    loss, _ = ipo_loss(WORLD.ref, WORLD.ref, COUNTS, 0.25)
    assert abs(loss - 4.0) < 1e-12, 'at the reference h = 0, so each comparison costs (1 / (2 tau)) ** 2 = 4'
    theta = WORLD.ref + np.random.default_rng(1).normal(size=WORLD.shape)
    f = lambda t: ipo_loss(t, WORLD.ref, COUNTS, 0.5)
    grad = f(theta)[1]
    for x, i in [(1, 1), (7, 2), (14, 5)]:
        assert abs(numeric_grad(f, theta, x, i) - grad[x, i]) < 1e-7, f'theta[{x}, {i}]'


def test_dpo_is_a_reward_model_in_disguise():
    reward = fit_reward_model(COUNTS, weight_decay=1e-3)
    for beta in (0.1, 1.0):
        theta = train_dpo(WORLD.ref, COUNTS, beta, weight_decay=1e-3)
        assert tv_distance(theta, optimal_policy(WORLD.ref, reward, beta)) < 1e-6, f'beta = {beta}'
        assert np.allclose(implied_reward(theta, WORLD.ref, beta), reward, atol=1e-6), 'the implied reward is the reward model'


def test_one_comparison_that_is_never_wrong():
    ref = np.log([[0.5, 0.5]])
    counts = tally(np.array([0]), np.array([0]), np.array([1]), (1, 2))
    lead = lambda theta: theta[0, 0] - theta[0, 1]
    ipo = train_ipo(ref, counts, tau=0.5, steps=2000, lr=0.2)
    assert abs(lead(ipo) - 1.0) < 1e-6, 'IPO puts the winner exactly 1 / (2 tau) ahead'
    short = train_dpo(ref, counts, beta=0.5, steps=500, lr=1.0)
    long = train_dpo(ref, counts, beta=0.5, steps=4000, lr=1.0)
    assert lead(short) > 3 and lead(long) > lead(short) + 1, 'DPO keeps pushing the winner further ahead'
