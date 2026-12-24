---
id: q-learning
title: Temporal-Difference Learning and Q-Learning
summary: Learning values from experience without a model. TD updates and bootstrapping, Q-learning versus SARSA, exploration, deep Q-networks with replay buffers and target networks, and the deadly triad.
minutes: 24
xp: 100
tags: reinforcement learning, q-learning, td learning, dqn
---

Dynamic programming needs the environment's transition probabilities. Usually you don't have them: you can only act and observe what happens. **Temporal-difference** (TD) methods learn values directly from that stream of experience, one step at a time.

## Learning from one step

After a single transition $(s, a, r, s')$, TD learning nudges the current estimate towards a **one-step target**:

$$V(s) \leftarrow V(s) + \alpha\big[\underbrace{r + \gamma V(s')}_{\text{TD target}} - V(s)\big].$$

The bracketed quantity is the **TD error**. The target uses the current estimate $V(s')$ (**bootstrapping**), so the agent learns before the episode ends, unlike Monte Carlo methods, which wait for the full return. Bootstrapping lowers variance but adds bias while the estimates are still wrong.

## Q-learning

To choose actions without a model, learn action values. **Q-learning** (Watkins, 1989) updates towards the best next action:

$$Q(s, a) \leftarrow Q(s, a) + \alpha\big[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\big],$$

with the bootstrap term set to zero when $s'$ is terminal. It's **off-policy**: whatever exploratory actions the agent actually takes, it learns the values of the *greedy* policy. With enough exploration and suitably decaying step sizes, tabular Q-learning converges to $Q^*$.

**SARSA** is the **on-policy** sibling: its target uses the action the agent actually takes next, $r + \gamma Q(s', a')$. In the classic cliff-walking task, Q-learning learns the shortest path along the cliff edge (and keeps falling off while it explores), while SARSA learns a safer path that accounts for its own exploration.

:::widget gridworld
{"layout": "cliff walk"}
:::

## Exploration

An agent that always takes the action it currently believes is best can lock onto a mediocre habit and never discover something better. Common fixes:

- **ε-greedy**: take a random action with probability $\varepsilon$, often decayed over training.
- **Optimistic initialisation**: start all Q-values high, so untried actions look attractive until tested.
- **Exploration bonuses** for novel states, important in sparse-reward games where random actions rarely stumble on any reward.

## Deep Q-networks

Tables don't scale to images or continuous states. A **deep Q-network** (DQN) approximates $Q(s, \cdot)$ with a neural network. Mnih et al. (2015) used one to learn dozens of Atari games from raw pixels, matching or beating human testers on many of them. Two tricks made it stable:

- **Experience replay**: store transitions in a buffer and train on random mini-batches, breaking the correlation between consecutive steps and reusing data.
- **A target network**: compute TD targets with a slowly updated copy of the network, so the target doesn't shift with every gradient step.

The max in the target also **overestimates** values, because noise in the estimates gets maximised. **Double DQN** picks the best action with the online network and evaluates it with the target network to reduce the bias.

## The deadly triad

Combining **function approximation**, **bootstrapping** and **off-policy** learning can make value estimates diverge, even on simple problems (Sutton and Barto call it the deadly triad). DQN's tricks manage the risk rather than removing it, which is one reason RL is famously sensitive to hyperparameters and random seeds: report results over several seeds.

:::exercise
id: rl-q-learning
title: Tabular Q-learning
--- prompt
Write `q_update(Q, s, a, r, s_next, done, alpha, gamma)`, which applies one Q-learning update to the array `Q` in place (and returns it), using a bootstrap term of 0 when `done` is true. Then write `q_learning(step, n_states, n_actions, start, episodes=300, alpha=0.5, gamma=0.95, epsilon=0.1, seed=0)`: for each episode start at `start`, choose ε-greedy actions using `rng = np.random.default_rng(seed)`, call `step(s, a)` (which returns `(s_next, reward, done)`), update, and stop the episode when done or after 100 steps. Return the learned `Q` table.
--- starter
import numpy as np

def q_update(Q, s, a, r, s_next, done, alpha, gamma):
    return Q

def q_learning(step, n_states, n_actions, start, episodes=300, alpha=0.5, gamma=0.95, epsilon=0.1, seed=0):
    return np.zeros((n_states, n_actions))
--- solution
import numpy as np

def q_update(Q, s, a, r, s_next, done, alpha, gamma):
    target = r if done else r + gamma * np.max(Q[s_next])
    Q[s, a] += alpha * (target - Q[s, a])
    return Q

def q_learning(step, n_states, n_actions, start, episodes=300, alpha=0.5, gamma=0.95, epsilon=0.1, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((n_states, n_actions))
    for _ in range(episodes):
        s = start
        for _ in range(100):
            if rng.random() < epsilon:
                a = int(rng.integers(n_actions))
            else:
                a = int(np.argmax(Q[s]))
            s_next, r, done = step(s, a)
            q_update(Q, s, a, r, s_next, done, alpha, gamma)
            s = s_next
            if done:
                break
    return Q
--- tests
import numpy as np
Q = np.zeros((3, 2))
q_update(Q, 0, 1, 1.0, 1, False, 0.5, 0.9)
assert Q[0, 1] == 0.5, "With an all-zero table, the update moves Q(0, 1) halfway to the reward"
Q[1] = [2.0, 4.0]
q_update(Q, 0, 1, 0.0, 1, False, 0.5, 0.9)
assert abs(Q[0, 1] - 2.05) < 1e-12, "Target = 0 + 0.9 × max Q(1, ·) = 3.6, so Q(0, 1) moves from 0.5 to 2.05"
q_update(Q, 0, 0, 1.0, 1, True, 1.0, 0.9)
assert Q[0, 0] == 1.0, "At a terminal transition there is no bootstrap term"
def corridor(s, a):
    s2 = min(s + 1, 5) if a == 1 else max(s - 1, 0)
    return s2, (1.0 if s2 == 5 else -0.01), s2 == 5
Q = q_learning(corridor, 6, 2, start=0)
assert all(np.argmax(Q[s]) == 1 for s in range(5)), "After training, the greedy policy should head right towards the goal from every cell"
assert Q[4, 1] > Q[0, 1] > 0, "Values should be higher closer to the goal"
assert (Q[5] == 0).all(), "Nothing is ever learned in the goal state, so its values stay 0"
pulled = []
def one_shot(s, a):
    pulled.append(a)
    return 0, float(a == 0), True
q_learning(one_shot, 1, 4, start=0, episodes=4000, epsilon=0.4)
assert abs(pulled.count(0) / 4000 - 0.7) < 0.03, "With epsilon=0.4 and 4 actions, the best action is chosen 0.6 + 0.4/4 = 70% of the time"
visited = []
def endless(s, a):
    visited.append(s)
    return 1, 0.0, False
q_learning(endless, 2, 2, start=0, episodes=3)
assert len(visited) == 300 and visited.count(0) == 3, "An episode that never finishes stops after 100 steps, and each one begins at `start`"
--- hint
The target is `r` when `done`, otherwise `r + gamma * Q[s_next].max()`. In the training loop, explore with probability `epsilon` (`rng.random() < epsilon`), otherwise take `np.argmax(Q[s])`.
:::

:::quiz
Q: What makes Q-learning off-policy?
+ It learns the greedy policy's values while exploring
- It never explores, since it always takes the action with the highest value
- It doesn't use a policy at all during training
E: Its target uses the best next action, whichever action it goes on to take. SARSA, by contrast, uses the action actually taken next, so it learns the value of its own exploratory policy.

Q: What is bootstrapping in TD learning?
+ Updating an estimate towards a target that itself uses current estimates
- Resampling the training data with replacement
- Initialising Q-values to zero
E: The target r + γV(s') leans on the current V(s').

Q: Why does DQN use experience replay?
+ To break correlations between transitions
- To avoid needing rewards for every transition
- To make the policy deterministic after training
E: Random mini-batches look more like the independent samples SGD expects. Past data also gets reused.

Q: What does Double DQN fix?
+ The overestimation that comes from taking a max
- Slow exploration, because the agent has two networks to choose its actions
- The need for a discount factor
E: A max over noisy estimates tends to pick one that's too high. Selecting with one network and evaluating with another reduces the upward bias.
:::
