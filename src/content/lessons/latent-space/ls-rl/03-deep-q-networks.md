---
id: deep-q-networks
title: Deep Q-Networks and Beyond
summary: Value-based deep RL in depth. Why semi-gradient TD can diverge; fitted Q iteration; overestimation and Double DQN; prioritised replay, duelling heads, multi-step returns, distributional RL and the Rainbow agent; continuous actions with DDPG, TD3 and SAC; and how to report results honestly.
minutes: 28
xp: 130
tags: reinforcement learning, dqn, rainbow, distributional rl, sac, td3
added: 0.5.0
---

The Q-learning lesson introduced deep Q-networks (DQN) and their two stabilising tricks, experience replay and a target network. Mnih and others (2015) used them to learn 49 Atari games from pixels, reaching more than three-quarters of a professional tester's score on over half of them. This lesson looks at why value learning with neural networks is fragile, at the improvements that made it reliable, and at how the same ideas handle continuous actions such as robot joint torques.

## Semi-gradient TD, and why it can diverge

With a network $Q_\theta$, the Q-learning update becomes a gradient step towards the TD target:

$$\theta \leftarrow \theta + \alpha\,\delta\,\nabla_\theta Q_\theta(s, a)$$

Here $\delta = r + \gamma \max_{a'} Q_{\bar\theta}(s', a') - Q_\theta(s, a)$ is the TD error, and $\bar\theta$ is the target network's copy of the weights. The update treats the target as a constant, even though it depends on the same kind of estimate. It's a **semi-gradient**, not the gradient of any fixed loss, so the usual guarantees of gradient descent don't apply.

Sutton and Barto give a tiny example of what can go wrong. Two states have features 1 and 2, so with one weight $w$ their estimated values are $w$ and $2w$. Every reward is 0, so the true values are 0. The first state always leads to the second. Update only on that transition, and the TD error is $\gamma \cdot 2w - w = (2\gamma - 1)w$. When $\gamma > 0.5$ this has the same sign as $w$, so each update pushes $w$ further from 0 and the estimate grows without limit. Raising the value of the first state raises the second state's value too, because they share a weight, and that raises the target again.

Updating on the second state's transitions as well, as an agent following its own policy would, pulls $w$ back to 0. This is the **deadly triad** from the Q-learning lesson: function approximation, bootstrapping and off-policy data. With only two of them, divergence can be avoided: on-policy TD learning with linear features, for example, provably converges (Tsitsiklis and Van Roy, 1997). With all three together, the estimates can diverge. The exercise reproduces both cases.

**Fitted Q iteration** (Ernst and others, 2005) is the batch view of the same algorithm. Freeze the current network, compute targets for a whole dataset, fit a fresh regression to them, and repeat. DQN with a target network is an online version: the target network is the frozen copy, refreshed every few thousand steps.

## Overestimation and Double DQN

The max in the target is biased upwards. If the estimates are noisy, the largest one is likely to be an overestimate, even when every estimate is right on average. Ten actions with true value 0 and estimates with noise of standard deviation 1 give an expected maximum of about 1.54, not 0. Bootstrapping then copies the bias backwards through the states, and it compounds.

Van Hasselt (2010) fixed this with two independent estimates: choose the best action with one, and evaluate it with the other. The choice no longer correlates with the noise in the value. **Double DQN** (van Hasselt and others, 2016) uses the networks DQN already has, choosing with the online network and evaluating with the target network:

$$y = r + \gamma\, Q_{\bar\theta}\big(s', \arg\max_{a'} Q_\theta(s', a')\big)$$

It isn't free. When the actions' true values differ, the double estimator tends to *under*estimate, because noise sometimes makes it choose a worse action. In practice, a small pessimistic bias does far less harm than an optimistic one that compounds.

## Rainbow: six improvements together

Hessel and others (2018) combined six extensions of DQN into one agent called **Rainbow**. The first is Double DQN, above. The other five follow.

**Prioritised replay** (Schaul and others, 2016) replays surprising transitions more often. Each transition gets a priority $p_i = \lvert\delta_i\rvert + \epsilon$ from its last TD error, and is sampled with probability

$$P(i) = \frac{p_i^{\alpha}}{\sum_k p_k^{\alpha}}$$

where $\alpha \approx 0.6$ sets how strongly to prioritise. Sampling unevenly biases the updates, so each one is multiplied by an importance weight, divided by the largest weight to keep steps small:

$$w_i = \big(N\,P(i)\big)^{-\beta}$$

The exponent $\beta$ is annealed to 1 by the end of training, when an unbiased answer matters most.

**Duelling heads** (Wang and others, 2016) split the network into a state value $V(s)$ and per-action advantages $A(s, a)$. In many states the action barely matters, and $V$ can be learned from every transition. Subtracting the mean advantage makes the split unique:

$$Q(s,a) = V(s) + A(s,a) - \operatorname{mean}_{a'} A(s,a')$$

**Multi-step returns** use $n$ real rewards before bootstrapping, so information about rewards travels back $n$ steps per update instead of one. The cost is some bias when the data came from an older policy.

$$y = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n \max_{a} Q_{\bar\theta}(s_{t+n}, a)$$

**Distributional RL** (Bellemare and others, 2017) learns the whole distribution of returns, not just its mean. The C51 agent represents it with probabilities on 51 fixed values called *atoms*. A Bellman update scales and shifts the atoms to $r + \gamma z_j$, which no longer line up with the grid, so each atom's probability is shared between its two nearest neighbours on the grid. Learning distributions gives the network a richer training signal, even though actions are still chosen by the mean.

**Noisy networks** (Fortunato and others, 2018) explore by adding learned random noise to the weights instead of using ε-greedy.

Together these outperformed every component on its own. Removing each in turn showed that prioritised replay and multi-step returns mattered most, followed by the distributional update. Later agents went further. Agent57 (2020) was the first to beat the human baseline on all 57 Atari games, and BBF (2023) reached human-level scores on the "Atari 100k" benchmark, with about two hours of play per game.

## Continuous actions: DDPG, TD3 and SAC

The max over actions is easy for a few buttons and hard when the action is a vector of joint torques. Here, a separate **actor** network learns to output the action that the critic rates highest.

**DDPG** (Lillicrap and others, 2016) trains a deterministic actor $\mu_\phi(s)$ by gradient ascent on the critic's value, backpropagating through the critic into the actor: $\nabla_\phi\, Q_\theta(s, \mu_\phi(s))$. It is a DQN for continuous actions and is notoriously brittle.

**TD3** (Fujimoto and others, 2018) fixed DDPG's overestimation with three changes. It trains two critics and uses the *smaller* of their targets. It updates the actor less often than the critics. And it adds a little noise to the target action, so the critic can't exploit narrow peaks.

**SAC** (Haarnoja and others, 2018) maximises reward plus the policy's **entropy**, rewarding the agent for staying as random as it can while still doing well:

$$J(\pi) = \mathbb E\Big[\sum_t \gamma^t \big(r_t + \alpha\,\mathcal H(\pi(\cdot \mid s_t))\big)\Big]$$

Its targets include the entropy bonus. With $a'$ drawn from the current policy, and using TD3's smaller of two critics:

$$y = r + \gamma\big(\min_{j} Q_{\bar\theta_j}(s', a') - \alpha \log \pi(a' \mid s')\big)$$

The temperature $\alpha$ is usually tuned automatically to hold the entropy near a target. SAC is stable and sample-efficient, and a common default for robots learning in simulation.

## Reporting results honestly

Deep RL results vary enormously between random seeds. Agarwal and others (2021) showed that many published improvements disappear once that variation is accounted for. Three habits help, and the last two are that paper's recommendations:
- Run many seeds: 3 is not enough, and 10 is a common minimum.
- Report the **interquartile mean** across runs and tasks, which ignores the best and worst quarters and is far more stable than the median.
- Give confidence intervals from a stratified bootstrap, and show **performance profiles**: the fraction of runs scoring above each threshold.

:::exercise
id: dqn-tricks
title: The machinery of deep value-based RL
--- prompt
Implement the pieces that make DQN and its successors work, with NumPy.

- `td_targets(rewards, next_q_online, next_q_target, dones, gamma, double=False)` returns DQN targets for a batch. The `next_q` arguments have one row per transition and one column per action, and `dones` holds 0 or 1. Standard DQN bootstraps from the target network's maximum. With `double=True`, choose the action with the online network and evaluate it with the target network. Don't bootstrap where `done` is 1.
- `max_bias(true_values, noise_std, trials, rng)` measures the overestimation. In each trial, draw two independent noisy estimates of every action's value, `true_values + noise_std * rng.normal(...)`, for the first and then the second (shape `(trials, n_actions)` each). Return `(single, double)`: the average of the first estimate's maximum, and the average of the second estimate at the first estimate's best action, each minus the true maximum.
- `n_step_target(rewards, bootstrap, gamma, done=False)` returns the discounted sum of the rewards plus $\gamma^n$ times `bootstrap`, leaving out the bootstrap if the episode ended.
- `prioritized(td_errors, alpha, beta, eps=1e-6)` returns `(probs, weights)` for prioritised replay, with priorities $\lvert\delta\rvert + \epsilon$ and the importance weights divided by their maximum.
- `project_distribution(probs, reward, done, gamma, support)` performs C51's update for one transition. Move each atom $z_j$ of the evenly spaced `support` to $r + \gamma z_j$ (just $r$ if `done`), clip it to the support's range, and split its probability between the two nearest atoms in proportion to closeness.
- `soft_q_target(reward, q1, q2, log_pi, alpha, gamma, done)` returns SAC's target, using the smaller of the two critics' values.
- `w_to_2w(w, gamma, alpha, steps, on_policy)` reproduces the divergence example. Each step applies the semi-gradient TD update for the transition from the first state (feature 1) to the second (feature 2), with reward 0. If `on_policy`, it then also updates on the second state's transition, which ends the episode with reward 0. Return the final `w`.
--- starter
import numpy as np

def td_targets(rewards, next_q_online, next_q_target, dones, gamma, double=False):
    return np.asarray(rewards, dtype=float) + gamma * np.asarray(next_q_target, dtype=float).max(axis=1)

def max_bias(true_values, noise_std, trials, rng):
    return 0.0, 0.0

def n_step_target(rewards, bootstrap, gamma, done=False):
    return float(np.sum(rewards)) + bootstrap

def prioritized(td_errors, alpha, beta, eps=1e-6):
    n = len(td_errors)
    return np.full(n, 1 / n), np.ones(n)

def project_distribution(probs, reward, done, gamma, support):
    return np.asarray(probs, dtype=float)

def soft_q_target(reward, q1, q2, log_pi, alpha, gamma, done):
    return np.asarray(reward, dtype=float) + gamma * np.maximum(q1, q2)

def w_to_2w(w, gamma, alpha, steps, on_policy):
    return w
--- solution
import numpy as np

def td_targets(rewards, next_q_online, next_q_target, dones, gamma, double=False):
    rewards, dones = np.asarray(rewards, dtype=float), np.asarray(dones, dtype=float)
    next_q_online, next_q_target = np.asarray(next_q_online, dtype=float), np.asarray(next_q_target, dtype=float)
    if double:
        best = np.argmax(next_q_online, axis=1)
        bootstrap = next_q_target[np.arange(len(best)), best]
    else:
        bootstrap = next_q_target.max(axis=1)
    return rewards + gamma * (1 - dones) * bootstrap

def max_bias(true_values, noise_std, trials, rng):
    true_values = np.asarray(true_values, dtype=float)
    first = true_values + noise_std * rng.normal(size=(trials, len(true_values)))
    second = true_values + noise_std * rng.normal(size=(trials, len(true_values)))
    single = first.max(axis=1).mean() - true_values.max()
    double = second[np.arange(trials), first.argmax(axis=1)].mean() - true_values.max()
    return float(single), float(double)

def n_step_target(rewards, bootstrap, gamma, done=False):
    rewards = np.asarray(rewards, dtype=float)
    total = np.sum(gamma ** np.arange(len(rewards)) * rewards)
    if not done:
        total += gamma ** len(rewards) * bootstrap
    return float(total)

def prioritized(td_errors, alpha, beta, eps=1e-6):
    priorities = (np.abs(np.asarray(td_errors, dtype=float)) + eps) ** alpha
    probs = priorities / priorities.sum()
    weights = (len(probs) * probs) ** (-beta)
    return probs, weights / weights.max()

def project_distribution(probs, reward, done, gamma, support):
    probs, support = np.asarray(probs, dtype=float), np.asarray(support, dtype=float)
    vmin, vmax = support[0], support[-1]
    moved = np.clip(reward + (0.0 if done else gamma) * support, vmin, vmax)
    pos = (moved - vmin) / (support[1] - support[0])
    lo, hi = np.floor(pos).astype(int), np.ceil(pos).astype(int)
    out = np.zeros_like(probs)
    exact = lo == hi
    np.add.at(out, lo[exact], probs[exact])
    np.add.at(out, lo[~exact], probs[~exact] * (hi[~exact] - pos[~exact]))
    np.add.at(out, hi[~exact], probs[~exact] * (pos[~exact] - lo[~exact]))
    return out

def soft_q_target(reward, q1, q2, log_pi, alpha, gamma, done):
    reward, done = np.asarray(reward, dtype=float), np.asarray(done, dtype=float)
    return reward + gamma * (1 - done) * (np.minimum(q1, q2) - alpha * np.asarray(log_pi, dtype=float))

def w_to_2w(w, gamma, alpha, steps, on_policy):
    for _ in range(steps):
        w = w + alpha * (gamma * 2 * w - w) * 1.0
        if on_policy:
            w = w + alpha * (0.0 - 2 * w) * 2.0
    return w
--- tests
import numpy as np
r, d = np.array([1.0, 0.0, 2.0]), np.array([0, 0, 1])
online = np.array([[1.0, 5.0], [3.0, 2.0], [9.0, 9.0]])
target = np.array([[2.0, 1.0], [0.5, 4.0], [7.0, 7.0]])
assert np.allclose(td_targets(r, online, target, d, 0.9), [2.8, 3.6, 2.0]), "DQN bootstraps from the target network's maximum, and not at all when done"
assert np.allclose(td_targets(r, online, target, d, 0.9, double=True), [1.9, 0.45, 2.0]), "Double DQN chooses with the online network and evaluates with the target network"
rng = np.random.default_rng(0)
single, double = max_bias(np.zeros(10), 1.0, 20000, rng)
assert abs(single - 1.54) < 0.03, f"The max of 10 noisy zeros averages about 1.54, not {single:.2f}"
assert abs(double) < 0.03, "With all values equal, the double estimator is unbiased"
single, double = max_bias([0.0, 0.5, 1.0], 1.0, 20000, rng)
assert single > 0.3 and double < -0.2, "When true values differ, the double estimator underestimates instead"
assert abs(n_step_target([1, 1, 1], 10.0, 0.9) - 10.0) < 1e-12, "1 + 0.9 + 0.81 + 0.729 × 10 = 10"
assert abs(n_step_target([1, 1], 10.0, 0.9, done=True) - 1.9) < 1e-12, "No bootstrap after the episode ends"
probs, weights = prioritized([0.0, 1.0, 2.0, 4.0], 0.6, 0.4)
assert abs(probs.sum() - 1) < 1e-12 and np.all(np.diff(probs) > 0), "Bigger TD errors are replayed more often"
assert abs(probs[3] / probs[2] - 2 ** 0.6) < 1e-4, "Doubling the TD error multiplies the priority by 2^alpha"
assert abs(weights.max() - 1) < 1e-12 and np.all(np.diff(weights) < 0), "Rarely replayed transitions get the largest importance weights"
support = np.linspace(-10, 10, 51)
dist = np.exp(-0.5 * ((support - 2) / 1.5) ** 2)
dist /= dist.sum()
moved = project_distribution(dist, 1.0, False, 0.9, support)
assert abs(moved.sum() - 1) < 1e-9, "Projection keeps all the probability"
assert abs((moved * support).sum() - (1 + 0.9 * (dist * support).sum())) < 1e-9, "Without clipping, the projected mean is r + γ × the old mean"
ended = project_distribution(dist, 3.3, True, 0.9, support)
assert np.allclose(ended[[33, 34]], [0.75, 0.25]) and abs(ended.sum() - 1) < 1e-9, "At the end of an episode, everything moves to r = 3.3, split between the atoms 3.2 and 3.6"
clipped = project_distribution(dist, 9.0, False, 0.99, support)
assert abs(clipped.sum() - 1) < 1e-9 and clipped[-1] > 0.5, "Values beyond the support are clipped onto its last atom"
assert np.allclose(soft_q_target([1.0, 1.0], np.array([5.0, 2.0]), np.array([4.0, 3.0]), np.array([-1.0, -2.0]), 0.2, 0.99, [0, 1]), [5.158, 1.0]), "SAC uses the smaller critic plus the entropy bonus, -alpha log pi"
assert w_to_2w(1.0, 0.99, 0.1, 100, False) > 1000, "Off-policy updates on the first transition alone make w blow up"
assert abs(w_to_2w(1.0, 0.99, 0.1, 100, True)) < 1e-6, "Updating on both states, as on-policy data would, brings w back to the true value 0"
assert abs(w_to_2w(1.0, 0.4, 0.1, 100, False)) < 0.5, "With gamma below 0.5 the error shrinks even off-policy"
low, lower = max_bias([0.0, 0.5, 1.0], 1.0, 20000, rng)
assert abs(low - 0.449) < 0.04 and abs(lower + 0.301) < 0.05, "Subtract the true maximum of 1 from both averages: about 0.45 too high, and 0.30 too low"
assert abs(n_step_target([1, 0, 2], 0.0, 0.5) - 1.5) < 1e-12, "1 + 0.5 × 0 + 0.25 × 2 = 1.5"
assert np.allclose(prioritized([-2.0, 2.0], 0.6, 0.4)[0], 0.5), "The size of the error matters, not its sign"
assert np.allclose(project_distribution([0.0, 1.0, 0.0], 0.0, False, 1.0, [0.0, 1.0, 2.0]), [0, 1, 0]), "An atom that lands exactly on another keeps all of its probability"
assert np.allclose(soft_q_target([0.0], np.array([1.0]), np.array([2.0]), np.array([-2.0]), 0.5, 0.9, [0]), [1.8]), "0.9 × (1 + 0.5 × 2) = 1.8"
assert abs(w_to_2w(1.0, 0.9, 0.1, 1, False) - 1.08) < 1e-12 and abs(w_to_2w(1.0, 0.9, 0.1, 1, True) - 0.648) < 1e-12, "One step: w + 0.1 × (0.9 × 2w - w) = 1.08, and then 1.08 + 0.1 × (0 - 2.16) × 2 = 0.648"
--- hint
For Double DQN, `best = next_q_online.argmax(axis=1)` and then `next_q_target[np.arange(n), best]`. In the projection, an atom that lands at position `pos` on the grid gives `hi - pos` of its probability to the atom below and `pos - lo` to the one above, except when it lands exactly on an atom. `np.add.at` adds correctly when several atoms land in the same place.
:::

:::quiz
Q: Ten actions all have a true value of 0, and you estimate each with independent noise. What happens to the max over the estimates?
+ It's positive on average, so Q-learning's target overestimates
- It's zero on average, because each estimate is unbiased
- It's negative on average
E: The largest of several noisy estimates tends to be one whose noise happened to be high. With 10 actions and unit noise, it averages about 1.54.

Q: Which three ingredients make up the deadly triad?
+ Function approximation, bootstrapping and off-policy data
- Exploration, discounting and large networks
- Replay buffers, target networks and Adam
E: With only two of them, divergence can be avoided. With all three, value estimates can diverge, as in the w-to-2w example.

Q: In prioritised replay, why multiply each update by an importance weight?
+ To correct the bias of uneven sampling
- To make the replay buffer smaller over time
- To give recent transitions more influence
E: Surprising transitions are sampled more often. The weight (N·P(i))^(−β) undoes the uneven sampling, fully once β reaches 1.

Q: TD3 trains two critics and uses the smaller of their targets. What problem does that address?
+ The overestimation that maximising over a noisy critic produces
- Slow exploration
- The cost of computing gradients through the actor
E: It's the continuous-action version of Double DQN's fix, erring towards slight pessimism.

Q: What does SAC add to the reward?
+ An entropy bonus, which rewards randomness
- A penalty for large actions, which keeps the motors of a robot from wearing out
- A count-based novelty bonus
E: The temperature α trades reward against entropy and is usually tuned automatically.
:::
