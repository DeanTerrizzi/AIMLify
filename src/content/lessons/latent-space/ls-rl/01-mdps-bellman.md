---
id: mdps-bellman
title: MDPs and the Bellman Equations
summary: The language of reinforcement learning. Agents, rewards and returns, Markov decision processes, value functions, the Bellman equations, and solving known MDPs with policy evaluation and value iteration.
minutes: 22
xp: 100
tags: reinforcement learning, mdp, bellman, dynamic programming
---

Supervised learning is told the right answer for every example. **Reinforcement learning** (RL) only gets a score, often delayed, and must work out which of its many actions earned it. That setting covers game-playing agents, robot control and, most visibly today, the post-training that turns a raw language model into a helpful assistant.

## The setup

At each step $t$, an **agent** observes a **state** $s_t$, takes an **action** $a_t$, and the **environment** returns a **reward** $r_{t+1}$ and a next state. The agent's goal is to maximise the expected **discounted return**

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k \ge 0} \gamma^k r_{t+k+1}.$$

The **discount** $\gamma \in [0, 1)$ makes the sum finite and sets an effective horizon of about $1/(1 - \gamma)$ steps: $\gamma = 0.99$ looks roughly 100 steps ahead, while $\gamma = 0.5$ cares about the next two.

## Markov decision processes

An MDP is a tuple $(\mathcal S, \mathcal A, P, R, \gamma)$: states, actions, transition probabilities $P(s' \mid s, a)$, rewards $R(s, a)$ and the discount. "Markov" means the next state depends only on the current state and action, not on the history. If the agent can't see the full state (a poker player can't see the opponent's cards), the problem is a partially observable MDP, and the agent needs memory.

A **policy** $\pi(a \mid s)$ chooses actions. Two value functions measure how good it is:

- $V^\pi(s)$: the expected return starting in $s$ and following $\pi$.
- $Q^\pi(s, a)$: the expected return after taking action $a$ in $s$, then following $\pi$.

## The Bellman equations

Values satisfy a recursive consistency condition: the value now equals the immediate reward plus the discounted value of where you land.

$$\begin{aligned} V^\pi(s) &= \sum_a \pi(a \mid s)\Big[R(s, a) \\ &\qquad + \gamma \sum_{s'} P(s' \mid s, a)\,V^\pi(s')\Big] \end{aligned}$$

The **optimal** value function replaces the average over the policy with the best action:

$$V^*(s) = \max_a \Big[R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\,V^*(s')\Big].$$

Once you know $V^*$ (or $Q^*$), acting optimally is easy: pick the action that achieves the maximum.

## Solving a known MDP

When $P$ and $R$ are known, **dynamic programming** solves the MDP exactly:

- **Policy evaluation**: for a fixed policy, the Bellman equation is linear, so $V^\pi = (I - \gamma P_\pi)^{-1} R_\pi$, or iterate the equation until it stops changing.
- **Policy iteration**: evaluate the policy, make it greedy with respect to its values, repeat. It converges in a small number of rounds.
- **Value iteration**: apply the optimality equation as an update, $V \leftarrow \max_a [R + \gamma P V]$, until convergence. The update is a **contraction** (it shrinks the distance between any two value functions by a factor of $\gamma$), so it always converges to $V^*$.

Real problems rarely hand you $P$, and their state spaces are far too big for tables. The rest of this module covers learning from experience instead (Q-learning, policy gradients), but these equations remain the foundation of all of it.

:::widget gridworld
{"layout": "maze"}
:::

:::exercise
id: rl-value-iteration
title: Value iteration and policy evaluation
--- prompt
An MDP is given as arrays `P` with shape `(A, S, S)` (`P[a, s, s2]` is the probability of moving from `s` to `s2` with action `a`) and `R` with shape `(S, A)`. Write `value_iteration(P, R, gamma, tol=1e-10)` returning `(V, policy)`: the optimal values and the greedy action in each state. Then write `evaluate_policy(P, R, gamma, policy)` that returns $V^\pi$ for a deterministic policy (one action per state) by solving the linear Bellman system.
--- starter
import numpy as np

def value_iteration(P, R, gamma, tol=1e-10):
    S = R.shape[0]
    return np.zeros(S), np.zeros(S, dtype=int)

def evaluate_policy(P, R, gamma, policy):
    return np.zeros(R.shape[0])
--- solution
import numpy as np

def value_iteration(P, R, gamma, tol=1e-10):
    P = np.asarray(P, dtype=float)
    R = np.asarray(R, dtype=float)
    V = np.zeros(R.shape[0])
    while True:
        Q = R + gamma * np.einsum('ast,t->sa', P, V)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            return V_new, Q.argmax(axis=1)
        V = V_new

def evaluate_policy(P, R, gamma, policy):
    P = np.asarray(P, dtype=float)
    R = np.asarray(R, dtype=float)
    S = R.shape[0]
    idx = np.arange(S)
    P_pi = P[policy, idx, :]
    R_pi = R[idx, policy]
    return np.linalg.solve(np.eye(S) - gamma * P_pi, R_pi)
--- tests
import numpy as np
S, A = 3, 2
P = np.zeros((A, S, S))
for s in range(S):
    P[0, s, max(s - 1, 0)] = 1.0
    P[1, s, min(s + 1, S - 1)] = 1.0
R = np.zeros((S, A))
R[2, 1] = 1.0
V, pi = value_iteration(P, R, 0.9)
assert np.allclose(V, [8.1, 9.0, 10.0], atol=1e-6), "Optimal values: 10 at the rewarding state, discounted by 0.9 per step away"
assert list(pi) == [1, 1, 1], "The optimal policy moves right everywhere"
assert np.allclose(evaluate_policy(P, R, 0.9, np.array([1, 1, 1])), V), "Evaluating the optimal policy should reproduce V*"
assert np.allclose(evaluate_policy(P, R, 0.9, np.array([1, 0, 1])), [0.0, 0.0, 10.0]), "A policy that bounces between states 0 and 1 never earns a reward there"
V5, _ = value_iteration(P, R, 0.5)
assert np.allclose(V5, [0.5, 1.0, 2.0], atol=1e-6), "With gamma = 0.5 the horizon is short: V(2) = 1/(1 − 0.5)"
V_cost, _ = value_iteration(P, R - 1.0, 0.9)
assert np.allclose(V_cost, V - 10, atol=1e-6), "Charging 1 per step lowers every value by 1/(1 - 0.9) = 10: keep going until the changes are small in either direction"
--- hint
One Bellman backup for all states and actions: `Q = R + gamma * np.einsum('ast,t->sa', P, V)`, then `V = Q.max(axis=1)`. For a fixed policy, pick out `P_pi = P[policy, np.arange(S), :]` and `R_pi = R[np.arange(S), policy]`, then solve `(I − gamma P_pi) V = R_pi`.
:::

:::quiz
Q: Roughly how many steps ahead does an agent with γ = 0.99 effectively plan?
= 100 ~ 1
E: The effective horizon is about 1/(1 − γ).

Q: What does the Markov property say?
+ The future depends only on the current state and action
- Rewards are always positive, so that a longer episode is always worth more
- The policy is deterministic
E: If the history matters, it must be folded into the state.

Q: Why is value iteration guaranteed to converge?
+ The Bellman optimality update is a contraction by a factor of γ
- It only runs for a fixed number of steps
- Rewards are bounded by 1
E: Each update shrinks the maximum error by at least a factor of γ.

Q: What does dynamic programming require that most real RL problems don't provide?
+ A known model of the environment
- A discount factor that's less than 1
- A policy to start from, however poor
E: The model gives the transition probabilities and rewards. Without it, the agent must learn from sampled experience.
:::
