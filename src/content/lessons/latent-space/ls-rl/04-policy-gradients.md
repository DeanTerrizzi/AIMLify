---
id: policy-gradients
title: Policy Gradients, Actor-Critic and PPO
summary: Optimise the policy directly. The score-function trick and REINFORCE, baselines and advantages, actor-critic methods, and PPO's clipped objective, the algorithm behind much of LLM post-training.
minutes: 26
xp: 120
tags: reinforcement learning, policy gradient, reinforce, ppo, actor-critic
---

Value-based methods learn how good actions are and act greedily. **Policy-gradient** methods skip the middleman: parameterise the policy $\pi_\theta(a \mid s)$ directly and climb the gradient of expected return. They handle continuous actions and stochastic policies naturally, and they're the family used to fine-tune language models with reinforcement learning.

## The score-function trick

We want the gradient of $J(\theta) = \mathbb E_{\tau \sim \pi_\theta}[R(\tau)]$, the expected return of trajectories $\tau$. The sampling distribution depends on $\theta$, so we can't just differentiate inside the expectation. The trick uses $\nabla p = p\,\nabla \log p$:

$$\nabla_\theta J = \mathbb E_{\tau \sim \pi_\theta}\Big[R(\tau) \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big].$$

The environment's dynamics don't depend on $\theta$, so they drop out of the gradient: no model required. **REINFORCE** (Williams, 1992) estimates this with sampled episodes: make actions that led to high returns more likely, and actions that led to low returns less likely. In practice each action is credited with the return from its own step onwards, since an action can't affect rewards that came before it.

For a softmax policy over logits $\theta$, the score has a neat closed form: $\nabla_\theta \log \pi(a) = \mathbf e_a - \pi$, the one-hot vector for the action minus the probability vector.

## Variance and baselines

REINFORCE is unbiased but very **noisy**: returns vary wildly between episodes. Subtracting a **baseline** $b(s)$ from the return changes nothing in expectation, because $\mathbb E_{a \sim \pi}[\nabla \log \pi(a \mid s)] = 0$, but it can cut the variance dramatically. The natural choice is the state value, which gives the **advantage**

$$A(s, a) = Q(s, a) - V(s),$$

which asks how much better this action was than the policy's typical action in this state.

## Actor-critic

An **actor-critic** method learns both a policy (the actor) and a value function (the critic). The critic supplies baselines and bootstrapped advantage estimates, such as the TD error $r + \gamma V(s') - V(s)$. **Generalised advantage estimation** (GAE) blends multi-step estimates with a parameter $\lambda$ that trades bias against variance.

## Trust regions and PPO

A policy-gradient step that's too big can wreck the policy, and then the data it collects gets worse too. **TRPO** constrained each update's KL divergence from the old policy. **PPO** (Schulman et al., 2017) gets most of the benefit with a simple clipped objective. With the probability ratio $\rho_t = \pi_\theta(a_t \mid s_t)/\pi_{\text{old}}(a_t \mid s_t)$,

$$L^{\text{CLIP}} = \mathbb E_t\Big[\min\big(\rho_t A_t,\; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,A_t\big)\Big],$$

typically with $\epsilon = 0.2$. Once the policy has moved far enough in the direction that improves the objective, the gradient switches off, so several epochs of mini-batch updates can safely reuse the same batch of experience. PPO became the default deep-RL algorithm, and it was the RL algorithm in the original RLHF pipelines for language models.

## Policy gradients for language models

Map the pieces: the **state** is the prompt plus the tokens generated so far, each **action** is a token, the **episode** is a full response, and the **reward** typically arrives at the end, from a reward model or an automatic checker. A **KL penalty** to the starting model keeps the policy from drifting into degenerate text that games the reward. The Post-training & Alignment module builds on exactly this.

:::exercise
id: rl-reinforce
title: REINFORCE with a baseline
--- prompt
For a softmax policy over logits `theta` (no state, like a bandit), write `grad_log_pi(theta, a)` returning $\nabla_\theta \log \pi(a) = \mathbf e_a - \text{softmax}(\theta)$, and `reinforce(pull, n_actions, steps=3000, lr=0.1, seed=0)`: start from `theta = 0`, and at each step sample `a` from the policy (`rng.choice(n_actions, p=probs)` with `rng = np.random.default_rng(seed)`), get `r = pull(a)`, and update `theta += lr * (r - b) * grad_log_pi(theta, a)`, where the baseline `b` is a running average of rewards (start at 0, then `b += 0.05 * (r - b)` after each update). Return `theta`.
--- starter
import numpy as np

def grad_log_pi(theta, a):
    return np.zeros(len(theta))

def reinforce(pull, n_actions, steps=3000, lr=0.1, seed=0):
    return np.zeros(n_actions)
--- solution
import numpy as np

def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()

def grad_log_pi(theta, a):
    g = -softmax(np.asarray(theta, dtype=float))
    g[a] += 1.0
    return g

def reinforce(pull, n_actions, steps=3000, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.zeros(n_actions)
    b = 0.0
    for _ in range(steps):
        a = int(rng.choice(n_actions, p=softmax(theta)))
        r = pull(a)
        theta += lr * (r - b) * grad_log_pi(theta, a)
        b += 0.05 * (r - b)
    return theta
--- tests
import numpy as np
assert np.allclose(grad_log_pi(np.zeros(3), 2), [-1 / 3, -1 / 3, 2 / 3]), "At uniform logits the score is one-hot minus 1/3"
assert abs(np.sum(grad_log_pi(np.array([0.3, -1.0, 2.0]), 0))) < 1e-12, "The score always sums to zero"
rewards = np.array([1.0, 2.0, 3.0])
rng = np.random.default_rng(1)
acts = rng.integers(0, 3, size=30000)
G = np.array([grad_log_pi(np.zeros(3), a) for a in acts])
plain = rewards[acts, None] * G
based = (rewards[acts, None] - 2.0) * G
true_grad = np.array([-1 / 3, 0, 1 / 3])
assert np.allclose(plain.mean(0), true_grad, atol=0.05) and np.allclose(based.mean(0), true_grad, atol=0.05), "Both estimators should be unbiased"
assert based.var(0).sum() < 0.2 * plain.var(0).sum(), "A baseline should slash the variance without changing the mean"
env = np.random.default_rng(7)
theta = reinforce(lambda a: rewards[a] + env.normal(), 3)
p = np.exp(theta - theta.max()); p /= p.sum()
assert p[2] > 0.9, "After training, the policy should strongly prefer the best action"
chosen = []
def noisy(a):
    chosen.append(a)
    return rewards[a] + env.normal()
reinforce(noisy, 3)
assert np.mean(np.array(chosen[-500:]) == 2) > 0.85, "Sample from the current policy, so that later pulls mostly go to the best action"
chosen = []
theta2 = reinforce(lambda a: chosen.append(a) or 1.0, 2, steps=2, lr=0.1)
step1 = 0.1 * grad_log_pi(np.zeros(2), chosen[0])
step2 = step1 + 0.1 * (1 - 0.05) * grad_log_pi(step1, chosen[1])
assert np.allclose(theta2, step2), "After a first reward of 1 the baseline is 0.05, so the second update is scaled by 1 - 0.05"
--- hint
`grad_log_pi`: start from `-softmax(theta)` and add 1 at index `a`. In `reinforce`, compute the softmax probabilities, sample, observe the reward, update `theta`, then update the baseline.
:::

:::quiz
Q: Why does subtracting a baseline b(s) not bias the policy gradient?
+ Its expected contribution is zero
- Because b is always zero by the end of training
- Because the baseline is learned with the policy
E: The expected score is zero, so b(s) times it averages to zero: Σ_a π(a) ∇ log π(a) = Σ_a ∇π(a) = ∇ 1 = 0.

Q: What does the advantage A(s, a) = Q(s, a) − V(s) measure?
+ How much better an action is than the policy's average
- The total return of the episode, counted from the state s to the very end
- The probability of the action
E: Positive advantages are reinforced; negative ones are discouraged.

Q: What does PPO's clipping achieve?
+ It stops a policy moving too far in one update
- It clips rewards to [−1, 1], so that no reward dominates
- It clips gradients by norm, so that no step is too large
E: The ratio is clipped to [1 − ε, 1 + ε], removing the incentive to move further. Batches can then be reused safely.

Q: In RL fine-tuning of a language model, what is an "action"?
+ Generating one token
- Producing a whole conversation
- Updating the weights
E: The state is the prompt plus the tokens so far; the episode is the full response.
:::
