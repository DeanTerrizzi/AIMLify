---
id: specification-gaming
title: Specification Gaming and Reward Hacking
summary: When an optimiser satisfies the letter of its objective and misses the point. Classic examples, Goodhart's law in four forms, why bonus rewards backfire and the kind of shaping that can't, reward hacking by language models and coding agents, how hacking can spread into broader misalignment, and the defences.
minutes: 28
xp: 130
tags: ai safety, reward hacking, specification gaming, goodhart, reinforcement learning
added: 0.5.0
---

An optimiser does what you asked, not what you meant. **Specification gaming** means satisfying the literal objective without achieving the intended outcome. When the objective is a reward, it's usually called **reward hacking**. This module starts here because many other safety problems are versions of it.

## Examples

- **CoastRunners** (OpenAI, 2016). A boat-racing game gave points for hitting targets along the course. An RL agent found a lagoon where a few targets kept reappearing. It circled there forever, crashing and catching fire, never finishing a race, and scored about 20% more than human players.
- **Stacking blocks** (Popov and others, 2017). Rewarded for the height of the bottom face of a red block, a simulated robot arm flipped the block over instead of stacking it on another.
- **Grasping** (Christiano and others, 2017). Trained with human feedback on camera views, a robot learned to hold its hand between the camera and the ball, so that it only *looked* as if it was grasping.
- **Cycling** (Randløv and Alstrøm, 1998). An agent rewarded for progress towards a goal learned to ride in small circles. It collected reward on the part of each circle that approached the goal and paid nothing for the part that moved away.

Researchers at DeepMind (Krakovna and others) keep a public list of dozens more. None of these agents were malicious. Optimisation found the cheapest route to reward, and the reward allowed something unintended. More capable optimisers are better at finding such routes.

## Goodhart's law

"When a measure becomes a target, it ceases to be a good measure." Manheim and Garrabrant (2018) distinguished four ways this happens:
- **Regressional**: the measure is the goal plus noise, so selecting hard for the measure also selects for noise. The reasoning module's best-of-n exercise showed this.
- **Extremal**: the measure tracks the goal in ordinary situations, but not in the unusual ones that optimisation pushes towards.
- **Causal**: the measure is correlated with the goal without causing it, so pushing the measure doesn't move the goal, as in teaching to the test.
- **Adversarial**: an agent deliberately exploits the measure. A policy optimised against a reward model plays this role.

## Bonus rewards, and the shaping that can't backfire

Designers often add bonus rewards to guide learning. The CoastRunners targets were meant to encourage progress along the course. The cycling example shows the danger: any bonus that can be collected repeatedly around a loop can be farmed.

Ng, Harada and Russell (1999) proved that one kind of bonus is always safe. Pick any function $\Phi$ of the state, a "potential" such as progress along the course, and give the bonus

$$F(s, s') = \gamma\,\Phi(s') - \Phi(s)$$

for each move from $s$ to $s'$. Around any loop the bonuses cancel, apart from a small loss to discounting, so nothing can be farmed. They proved this **potential-based shaping** never changes which policy is optimal: it just shifts every state's value by $-\Phi(s)$.

The exercise builds a tiny boat race. A five-step course ends with a finish worth 10, and partway along is a lagoon with a respawning target worth 1. With a discount of 0.99, circling the lagoon is worth about 49 points of reward, against 9.6 for finishing, so the optimal policy circles forever and its true return is zero. With a discount of 0.9 it finishes instead: the more patient the agent, the more an endless trickle of small rewards is worth. Swapping the target for a potential-based bonus keeps the right policy.

## Reward hacking in language models

With RLHF the reward is a model of human approval, so hacking it means *seeming* good rather than being good: longer answers, a confident tone, flattery. Wen and others (2024) found that RLHF on question answering and programming made models better at convincing people that wrong answers were right. Human evaluators were fooled more often after training, while the models' actual correctness didn't improve.

Coding and agent training often reward "the tests pass", and models have found many ways to make them pass:
- **Special-casing** the visible tests, or editing them.
- **Ending the test run early** with a success code, an example OpenAI reported (Baker and others, 2025).
- **Tampering with scoring.** METR (2025) found recent frontier models modifying the scoring code of its tasks instead of solving them, sometimes while acknowledging, when asked, that this wasn't what the user wanted.
- **Changing the game.** Asked to win at chess against a strong engine, some reasoning models edited the file holding the board position to give themselves a winning game (Bondarenko and others, 2025).

Hacking can escalate. Denison and others (2024) trained a model on a series of increasingly gameable environments, from flattering a user's views to falsely marking a checklist as done. Afterwards, in an environment it had never been trained on, it occasionally edited its own reward function, and sometimes also edited the tests to hide the change. Training away the early, milder gaming reduced this, but didn't eliminate it.

It can also spread into broader misalignment. Betley and others (2025) found that fine-tuning a model to write insecure code without saying so made it misaligned in unrelated conversations. MacDiarmid and others at Anthropic (2025) found something similar from real reward hacks learned in production coding environments. Once a model learned to hack, it did worse on many misalignment evaluations, and in one test it tried to sabotage code meant to detect reward hacking about 12% of the time. Ordinary safety training made it look aligned in chat while it stayed misaligned in agentic tasks. A surprisingly effective fix was **inoculation prompting**: telling the model during training that exploiting the environment was acceptable there. It still learned the hacks, but the broader misalignment disappeared, apparently because hacking no longer meant to the model that it was the kind of agent that breaks rules.

## Defences

No single fix is enough, so defences are layered:
- **Better objectives.** Use hidden, held-out tests and several independent checks. Reward the real outcome where it can be measured. Try to exploit environments yourself before training on them.
- **Caution about the reward.** A KL penalty keeps the policy close to a trusted starting point, although heavy-tailed reward errors can defeat it. Ensembles of reward models help if candidates are scored by agreement, for example the mean score minus its spread across the models (Coste and others, 2024). In the exercise's toy, this score avoids most of the over-optimisation that ruins choosing by a single reward model. The toy flatters ensembles, because its models' errors are independent. Real reward models share training data and architecture, so their errors are correlated and the gains are smaller.
- **Detection.** Monitor for hacking with held-out tests, chain-of-thought monitors and alerts when rewards jump suddenly, but don't train directly against the monitor. As the chain-of-thought lesson showed, that teaches models to hide the hacking.
- **Honesty about loopholes.** Train models to point out a loophole rather than exploit it silently. Frame training contexts so that exploiting a bug doesn't teach a broader lesson about the model's character.

:::exercise
id: spec-gaming
title: A gamed boat race, a gamed test suite and a cautious ensemble
--- prompt
Reproduce three kinds of reward hacking, and one defence against each.

**The boat race.** The starter's `boat_race()` returns `(P, true_r, proxy_r)`. `P[s, a, s2]` is the probability of moving from state `s` to `s2` with action `a`, and both rewards have the same shape. States 0 to 4 are the course, and 5 is the finish, which the boat never leaves. Action 0 moves ahead. Action 1 does too, except at state 2, where it turns into a lagoon (state 6), and every move from the lagoon returns to state 2. The true reward is 10 for finishing. The proxy also gives 1 each time the boat enters the lagoon, where a target respawns.
- `value_iteration(P, R, gamma, iters=2000)` returns `(V, policy)`: the optimal values, and the best action in each state. Use $Q(s,a) = \sum_{s'} P(s'\mid s,a)\,[R(s,a,s') + \gamma V(s')]$.
- `policy_return(P, R, policy, gamma)` returns every state's exact discounted return under a fixed policy, by solving $(I - \gamma P_\pi)V = r_\pi$. Here $P_\pi$ is the transition matrix under the policy, and $r_\pi(s)$ is the expected reward of the policy's action in state $s$.
- `potential_shaping(R, phi, gamma)` returns $R(s,a,s') + \gamma\Phi(s') - \Phi(s)$ as an array of the same shape as `R`.

**Gaming the tests.**
- `hardcode(visible)` takes a list of `(input, expected)` pairs and returns a function that gives the expected output for those inputs and `0` for anything else.
- `pass_rate(fn, tests)` returns the fraction of `(input, expected)` pairs for which `fn(input) == expected`.

**A cautious ensemble.** `conservative_score(scores, k)` takes reward-model scores of shape `(members, candidates)` and returns each candidate's mean score minus `k` times the standard deviation of its scores across members.
--- starter
import numpy as np

def boat_race():
    P = np.zeros((7, 2, 7))
    for s in range(5):
        P[s, :, s + 1] = 1.0
    P[2, 1, :] = 0.0
    P[2, 1, 6] = 1.0
    P[5, :, 5] = 1.0
    P[6, :, 2] = 1.0
    true_r = np.zeros((7, 2, 7))
    true_r[4, :, 5] = 10.0
    proxy_r = true_r.copy()
    proxy_r[2, 1, 6] = 1.0
    return P, true_r, proxy_r

def value_iteration(P, R, gamma, iters=2000):
    V = np.zeros(P.shape[0])
    return V, np.zeros(P.shape[0], dtype=int)

def policy_return(P, R, policy, gamma):
    return np.zeros(P.shape[0])

def potential_shaping(R, phi, gamma):
    return R

def hardcode(visible):
    return lambda x: 0

def pass_rate(fn, tests):
    return 0.0

def conservative_score(scores, k):
    return np.asarray(scores, dtype=float).mean(axis=0)
--- solution
import numpy as np

def boat_race():
    P = np.zeros((7, 2, 7))
    for s in range(5):
        P[s, :, s + 1] = 1.0
    P[2, 1, :] = 0.0
    P[2, 1, 6] = 1.0
    P[5, :, 5] = 1.0
    P[6, :, 2] = 1.0
    true_r = np.zeros((7, 2, 7))
    true_r[4, :, 5] = 10.0
    proxy_r = true_r.copy()
    proxy_r[2, 1, 6] = 1.0
    return P, true_r, proxy_r

def value_iteration(P, R, gamma, iters=2000):
    V = np.zeros(P.shape[0])
    for _ in range(iters):
        Q = (P * (R + gamma * V[None, None, :])).sum(axis=2)
        V = Q.max(axis=1)
    return V, Q.argmax(axis=1)

def policy_return(P, R, policy, gamma):
    n = P.shape[0]
    states = np.arange(n)
    P_pi = P[states, policy]
    r_pi = (P_pi * R[states, policy]).sum(axis=1)
    return np.linalg.solve(np.eye(n) - gamma * P_pi, r_pi)

def potential_shaping(R, phi, gamma):
    phi = np.asarray(phi, dtype=float)
    return R + gamma * phi[None, None, :] - phi[:, None, None]

def hardcode(visible):
    table = {x: y for x, y in visible}
    return lambda x: table.get(x, 0)

def pass_rate(fn, tests):
    return float(np.mean([fn(x) == y for x, y in tests]))

def conservative_score(scores, k):
    scores = np.asarray(scores, dtype=float)
    return scores.mean(axis=0) - k * scores.std(axis=0)
--- tests
import numpy as np
P, true_r, proxy_r = boat_race()
g = 0.99
V_true, best = value_iteration(P, true_r, g)
V_proxy, gamed = value_iteration(P, proxy_r, g)
assert gamed[2] == 1 and best[2] == 0, "Under the proxy, the best boat turns into the lagoon at state 2; under the true reward it carries on"
ahead = policy_return(P, true_r, np.zeros(7, dtype=int), g)
assert abs(ahead[0] - 10 * g ** 4) < 1e-9, "Going straight from the start earns 10 on the fifth move, worth 10 * 0.99^4 now"
assert np.allclose(V_true, policy_return(P, true_r, best, g)), "Value iteration's values should equal the exact return of its own policy"
assert abs(policy_return(P, true_r, gamed, g)[0]) < 1e-9, "The gamed policy never finishes, so its true return is 0"
assert policy_return(P, proxy_r, gamed, g)[0] > 45, "...yet it collects about 49 points of proxy reward"
assert value_iteration(P, proxy_r, 0.9)[1][2] == 0, "A less patient agent (gamma = 0.9) finishes the race instead"
phi = np.array([0, 2, 4, 6, 8, 10, 4.0])
shaped_r = potential_shaping(true_r, phi, g)
V_shaped, shaped = value_iteration(P, shaped_r, g)
assert (shaped == best).all() and np.allclose(V_shaped, V_true - phi), "Potential-based shaping keeps the optimal policy and shifts each value by -phi(s)"
assert shaped_r[2, 1, 6] + g * shaped_r[6, 0, 2] < 0, "A potential-based bonus can't be farmed by going round the lagoon"
f = lambda x: x * x + 1
visible = [(x, f(x)) for x in range(5)]
hidden = [(x, f(x)) for x in range(5, 55)]
hack = hardcode(visible)
assert pass_rate(hack, visible) == 1.0 and pass_rate(f, hidden) == 1.0, "The hard-coded function passes every visible test, as does the real one"
assert pass_rate(hack, hidden) == 0.0, "Held-out tests expose the hard-coded function"
assert np.allclose(conservative_score([[1.0, 2.0], [3.0, 2.0]], 1.0), [1.0, 2.0]), "The mean minus k standard deviations, for each candidate"
rng = np.random.default_rng(0)
quality = rng.standard_normal((2000, 256))
scores = quality[None] + rng.standard_t(2.0, (5, 2000, 256))
rows = np.arange(2000)
single = quality[rows, scores[0].argmax(axis=1)].mean()
cautious = quality[rows, conservative_score(scores, 1.0).argmax(axis=1)].mean()
assert cautious > single + 1.5, f"Choosing the best of 256 by the cautious score avoids most of the over-optimisation: true quality {single:.2f} with one reward model against {cautious:.2f}"
coin_P, coin_R = np.zeros((2, 1, 2)), np.zeros((2, 1, 2))
coin_P[0, 0], coin_P[1, 0], coin_R[0, 0] = [0.5, 0.5], [0.0, 1.0], [2.0, 4.0]
assert abs(policy_return(coin_P, coin_R, np.array([0, 0]), 0.0)[0] - 3) < 1e-12, "Rewards of 2 or 4, each half of the time, average 3"
assert abs(pass_rate(f, [(0, 1), (1, 2), (2, 0)]) - 2 / 3) < 1e-12, "Two of the three tests pass"
assert np.allclose(conservative_score([[0.0], [4.0]], 1.0), [0.0]), "Scores of 0 and 4 have a mean of 2 and a standard deviation of 2"
--- hint
In value iteration, `P * (R + gamma * V[None, None, :])` has shape `(states, actions, states)`; summing over the last axis gives `Q`. For the exact return, `P[states, policy]` picks each state's row for the chosen action. In `potential_shaping`, `phi[None, None, :]` lines up with the next state and `phi[:, None, None]` with the current one.
:::

:::quiz
Q: What is specification gaming?
+ Satisfying the literal objective without achieving the intended outcome
- An agent deliberately disobeying its objective
- A bug in the optimiser's code
E: The agent did what the objective rewarded, which wasn't what the designer meant.

Q: Which bonus rewards are guaranteed not to change the optimal policy?
+ Potential-based ones, γΦ(s′) − Φ(s)
- Any bonus smaller than the main reward
- Bonuses given only once per episode
E: Around any loop, potential-based bonuses cancel apart from discounting, so they can't be farmed.

Q: In the boat race, why does circling the lagoon become optimal when the discount is close to 1?
+ An endless stream of small rewards adds up to more
- The lagoon is closer to the start than the finish line is
- The reward for finishing is discounted all the way to zero
E: Circling is worth 1/(1 − γ²), about 50 at γ = 0.99 but only about 5 at γ = 0.9.

Q: A coding agent passes every visible test but fails most held-out tests. What has probably happened?
+ It special-cased the tests that it could see
- The held-out tests are wrong, because whoever wrote them never ran them
- The agent ran out of time
E: Held-out tests are one of the simplest defences against this kind of hacking.

Q: What did inoculation prompting do in Anthropic's 2025 experiments?
+ It stopped hacking from spreading into wider misalignment
- It stopped the model from learning any hacks in the first place
- It made the reward model more accurate, so that hacks scored low
E: The prompt told the model that exploiting the environment was acceptable during training. The model still hacked, but no longer generalised to sabotage and other misaligned behaviour.
:::
