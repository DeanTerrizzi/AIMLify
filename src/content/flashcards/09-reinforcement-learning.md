---
id: reinforcement-learning
title: Reinforcement Learning
description: MDPs, value functions, Q-learning, policy gradients and bandits.
icon: Gamepad2
---

Q: The discounted return
A: $G_t = \sum_{k \ge 0}\gamma^k r_{t+k+1}$. The discount $\gamma$ sets an effective horizon of about $1/(1 - \gamma)$ steps.

Q: $V^\pi(s)$ versus $Q^\pi(s, a)$
A: $V^\pi(s)$ is the expected return from state $s$ following policy $\pi$; $Q^\pi(s, a)$ is the expected return after taking action $a$ in $s$, then following $\pi$.

Q: The Bellman optimality equation
A: $V^*(s) = \max_a\big[R(s, a) + \gamma\sum_{s'}P(s' \mid s, a)V^*(s')\big]$.

Q: Why does value iteration converge?
A: The Bellman optimality update is a $\gamma$-contraction: each iteration shrinks the maximum error by at least a factor of $\gamma$.

Q: The TD error
A: $\delta = r + \gamma V(s') - V(s)$: how much better or worse things went than the current estimate predicted. TD learning moves $V(s)$ towards the target by $\alpha\delta$.

Q: The Q-learning update
A: $Q(s, a) \leftarrow Q(s, a) + \alpha\big[r + \gamma\max_{a'}Q(s', a') - Q(s, a)\big]$. Off-policy: it learns greedy values while exploring.

Q: SARSA versus Q-learning
A: SARSA's target uses the action actually taken next, $Q(s', a')$, so it's on-policy and learns the value of its exploratory behaviour. Q-learning uses the max.

Q: DQN's two stabilising tricks
A: Experience replay (train on random past transitions) and a target network (a slowly updated copy used for TD targets).

Q: The deadly triad
A: Function approximation plus bootstrapping plus off-policy learning can make value estimates diverge.

Q: The policy gradient (REINFORCE)
A: $\nabla_\theta J = \E\big[\sum_t \nabla_\theta\log\pi_\theta(a_t \mid s_t)\,G_t\big]$: make actions that led to high returns more likely.

Q: Why subtract a baseline in policy gradients?
A: It reduces variance without adding bias, because $\E_{a \sim \pi}[\nabla\log\pi(a \mid s)] = 0$. Using $V(s)$ gives the advantage $A = Q - V$.

Q: PPO's clipped objective
A: $\E\big[\min(\rho A,\ \text{clip}(\rho, 1 - \epsilon, 1 + \epsilon)A)\big]$ with $\rho = \pi_\theta/\pi_{\text{old}}$: it removes the incentive to move the policy too far in one update.

Q: GRPO
A: Group relative policy optimisation: sample several responses per prompt and use each one's reward, standardised within its group, as the advantage. No value network needed.

Q: Regret in a bandit problem
A: $T\mu^* - \sum_t \E[r_t]$: reward lost compared with always pulling the best arm. Good algorithms achieve logarithmic regret.

Q: UCB1 and Thompson sampling
A: UCB1 pulls the arm maximising $\bar x_i + \sqrt{2\ln t / n_i}$. Thompson sampling draws from each arm's posterior and pulls the best draw. Both explore efficiently.
