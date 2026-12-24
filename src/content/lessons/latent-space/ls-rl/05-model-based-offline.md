---
id: model-based-offline
title: Model-Based and Offline RL
summary: Learning with a model of the world, and learning without interacting at all. Dyna and planning with learned models; why model errors compound; world models and MuZero; offline RL's distribution-shift problem and the pessimism that fixes it; CQL, IQL and behaviour-regularised methods; off-policy evaluation with importance sampling and doubly robust estimators; and the link to RLHF.
minutes: 28
xp: 130
tags: reinforcement learning, model-based rl, offline rl, world models, off-policy evaluation
added: 0.5.0
---

Model-free agents such as DQN learn from huge amounts of trial and error: tens of millions of frames for one Atari game. In the real world, every trial costs time, money or safety. This lesson covers two answers. **Model-based RL** learns how the world works and practises in its head. **Offline RL** learns from a fixed log of past experience, without interacting at all.

## Learning a model and planning with it

A model predicts what happens next: the distribution of the next state $s'$ and the expected reward, given a state $s$ and action $a$. With a model, an agent can **plan**, working out the consequences of actions without taking them. If the model is a small table, value iteration from the MDP lesson does the planning. With a learned neural model, there are three common approaches:
- **Dyna** (Sutton, 1990). After each real step, also learn from several imagined transitions sampled from the model. Every real experience then counts many times over.
- **Model-predictive control** (MPC). At each step, search over action sequences in the model, take only the first action of the best one, and plan again from the next state. Replanning corrects mistakes before they add up. PETS (Chua and others, 2018) combined MPC with an ensemble of learned models and reached model-free performance on simulated robots with far fewer trials.
- **Training a policy in imagination.** Generate whole rollouts in the model and train a policy on them with a model-free method.

## Why model errors compound

A model that's slightly wrong for one step can be badly wrong after many. Each prediction starts from the previous prediction, so errors feed into the next step's input and grow, often exponentially. In the exercise, a model of a moving object that overestimates its speed by 2% per step is almost 200 times further off after 50 steps than after one.

Worse, a planner actively seeks out the model's mistakes. If the model wrongly thinks some action leads somewhere wonderful, planning finds that action, because that's what planning is for. Practical methods defend against both problems:
- **Short rollouts.** MBPO (Janner and others, 2019) starts imagined rollouts from real states and stops them after a few steps, before errors grow.
- **Ensembles.** Train several models and treat their disagreement as uncertainty. Disagreement is high exactly where the data is thin, so the planner can be told to avoid those regions, or the agent can go and collect data there.

## World models

For images, predicting every pixel of the next frame is wasteful. **World models** learn a compact latent state and predict how *it* evolves. Ha and Schmidhuber (2018) trained an agent to dodge fireballs entirely inside its own learned "dream" of a video game, and the policy then worked in the real game. The **Dreamer** family (Hafner and others) learns latent dynamics and trains an actor-critic entirely on imagined trajectories in the latent space. DreamerV3 (2023) used one set of hyperparameters across more than 150 tasks, and was the first algorithm to collect diamonds in Minecraft from scratch, without human data.

**MuZero** (Schrittwieser and others, 2020) goes further: it doesn't try to predict observations at all. AlphaZero planned with Monte Carlo tree search using the known rules of Go and chess. MuZero learns a latent model that predicts only what planning needs, which is the reward, the value and the policy at each imagined step, and plans in that latent space. It matched AlphaZero at Go, chess and shogi without being told the rules, and set a new state of the art on Atari. EfficientZero (2021) used the same ideas to beat human scores on the Atari 100k benchmark, with two hours of play per game.

At the frontier, generative video models are being trained as world models. DeepMind's Genie (2024) learned, from videos of platform games, to generate new environments that respond to a player's actions.

## Offline RL: learning from a log

In many applications you can't explore at all. A hospital can't try random treatments, and a self-driving car can't try random steering. But there's often a large log of past decisions and outcomes: treatment records, driving logs, a recommender's history. **Offline RL** learns the best policy it can from such a fixed dataset, collected by some other **behaviour policy**.

It sounds like off-policy learning, which Q-learning already does. But Fujimoto and others (2019) showed that off-policy algorithms trained on a fixed dataset can fail badly, even on data from a good agent. The cause is **distribution shift**. The target $\max_{a'} Q(s', a')$ asks about actions the dataset never took in that state. There, the network's values are pure extrapolation, sometimes far too high. The max picks exactly those errors, bootstrapping spreads them, and no new data ever arrives to correct them. An online agent would try the overrated action, be disappointed and learn. An offline agent can't.

So offline RL flips the bandit principle. Online, **optimism in the face of uncertainty** drives exploration. Offline, you need **pessimism**: trust only what the data supports. The exercise plans in a model learned from a log. Valuing untried actions optimistically sends the planner towards them, which is right for exploring online. Valuing them pessimistically keeps it within the data, which is right offline.

## Methods for offline RL

There are three main families of methods.

**Stay close to the data.** Constrain the learned policy to actions the behaviour policy would plausibly take. TD3+BC (Fujimoto and Gu, 2021) simply adds a behaviour-cloning term to TD3's actor objective, trading value against staying close to the logged action $a$:

$$\max_\pi\ \mathbb E\big[\lambda\, Q(s, \pi(s)) - (\pi(s) - a)^2\big]$$

It takes only a few changed lines of code, and it's a surprisingly strong baseline.

**Be conservative about values.** Conservative Q-learning (CQL; Kumar and others, 2020) adds a penalty to the usual TD loss. The penalty pushes Q-values down across all actions, weighted towards the highest, and pushes them up on the actions actually in the data:

$$\alpha\Big(\mathbb E_s\big[\log \textstyle\sum_a e^{Q(s,a)}\big] - \mathbb E_{\mathcal D}\big[Q(s,a)\big]\Big)$$

The result is values that tend to underestimate rather than overestimate, so the policy has no reason to chase actions it knows nothing about.

**Never ask about unseen actions.** Implicit Q-learning (IQL; Kostrikov and others, 2021) avoids the max entirely. It fits a state value $V(s)$ to the Q-values of the *dataset's* actions using an asymmetric squared loss, which penalises underestimates more than overestimates:

$$L_\tau(u) = \lvert \tau - \mathbb 1(u < 0) \rvert\, u^2$$

With $u = Q(s, a) - V(s)$, the minimiser is an upper **expectile** of the data's Q-values. With $\tau = 0.5$ it's the mean, and as $\tau$ approaches 1 it approaches the best action present in the data. The policy is then fitted by weighted behaviour cloning, copying the logged actions with weights that grow with their advantage.

Two other ideas round out the field. Model-based offline methods such as MOPO and MOReL (2020) learn a model and penalise rewards where an ensemble disagrees. The **Decision Transformer** (Chen and others, 2021) treats RL as sequence modelling: it learns to predict actions given the return still to be earned, and at test time is asked for a high return.

## Evaluating a policy without running it

Before deploying a new policy, you want to know how well it will do, using only the log. That's **off-policy evaluation** (OPE). In the simplest one-step setting, such as a recommender choosing one item, **inverse propensity scoring** (IPS) reweights each logged reward by how much more or less likely the new policy $\pi$ is to take that action than the logging policy $\mu$ was:

$$\hat V_{\text{IPS}} = \frac1n \sum_i \frac{\pi(a_i \mid x_i)}{\mu(a_i \mid x_i)}\, r_i$$

It's unbiased, but its variance is huge when $\pi$ favours actions that $\mu$ rarely took. **Weighted IPS** divides by the sum of the weights instead of $n$, trading a small bias for much lower variance. The **doubly robust** estimator (Dudík and others, 2011) starts from a learned reward model $\hat q$ and uses importance weighting only to correct the model's errors:

$$\hat V_{\text{DR}} = \frac1n \sum_i \Big[\hat q(x_i, \pi) + w_i\big(r_i - \hat q(x_i, a_i)\big)\Big]$$

Here $\hat q(x, \pi)$ is the model's average reward under $\pi$ and $w_i$ is the importance weight. It's unbiased if *either* the propensities or the model are right, and the better the model, the smaller the corrections and their variance. In the exercise, a rough model halves the error bars compared with IPS.

Over long episodes, the importance weights multiply across steps, and the variance grows exponentially with the horizon. **Fitted Q evaluation** (Le and others, 2019) instead learns the new policy's Q-function from the log by TD learning, and often works better in practice. Logging the behaviour policy's probabilities, which every estimator above needs, is one of the most useful habits in production ML.

## The link to RLHF

Fine-tuning language models with human feedback runs into the same issues. The reward model is a learned model, and optimising hard against it finds its errors, just as a planner exploits a learned model. Gao and others (2023) measured this **reward model overoptimisation**: the true quality first rises with optimisation, then falls. The KL penalty to the reference model plays the role of offline RL's behaviour constraint, keeping the policy near the data the reward model understands. DPO, from the post-training module, is an offline method: it learns only from a fixed set of preference pairs.

:::exercise
id: offline-rl
title: Models, pessimism and off-policy evaluation
--- prompt
Implement the core tools of model-based and offline RL with NumPy.

- `compounding_error(A_true, A_model, x0, horizon)` rolls the linear systems $x \leftarrow Ax$ forward from the same `x0` with the true and the model matrix, and returns an array of the Euclidean distances between the two after each of the `horizon` steps.
- `fit_model(transitions, n_states, n_actions)` takes a list of `(s, a, r, s_next)` tuples and returns `(P, R, counts)`: the empirical next-state probabilities `P[s, a, s_next]`, the average rewards `R[s, a]` and the visit counts `counts[s, a]`. Pairs never seen get all-zero rows in `P` and a reward of 0.
- `plan_with_model(P, R, counts, gamma, unknown_value, iters=500)` runs value iteration on the fitted model: start from all-zero Q-values, and at each iteration set every seen pair to $R + \gamma \sum_{s'} P\,\max_{a'} Q(s', a')$, and every unseen pair to `unknown_value`. Return the Q-table.
- `ips_estimates(rewards, behaviour_probs, target_probs)` returns `(ips, wips)`, the IPS and weighted IPS estimates. The two probability arrays give each policy's probability of the action that was logged.
- `doubly_robust(actions, rewards, behaviour_probs, target_policy, q_hat)` returns the doubly robust estimate for a problem without context. `target_policy` and `q_hat` are arrays over the actions.
- `cql_penalty(q_values, data_actions)` returns the average over the batch of $\log \sum_a e^{Q(s,a)} - Q(s, a_{\text{data}})$. Compute the log-sum-exp stably, by subtracting each row's maximum.
- `expectile(values, tau, iters=200)` returns the τ-expectile of a sample. Start from the mean, then repeatedly replace it by the weighted mean of the values, with weight `tau` for values above the current estimate and `1 - tau` for the rest.
--- starter
import numpy as np

def compounding_error(A_true, A_model, x0, horizon):
    return np.zeros(horizon)

def fit_model(transitions, n_states, n_actions):
    return np.zeros((n_states, n_actions, n_states)), np.zeros((n_states, n_actions)), np.zeros((n_states, n_actions))

def plan_with_model(P, R, counts, gamma, unknown_value, iters=500):
    return np.zeros_like(R)

def ips_estimates(rewards, behaviour_probs, target_probs):
    r = float(np.mean(rewards))
    return r, r

def doubly_robust(actions, rewards, behaviour_probs, target_policy, q_hat):
    return float(np.dot(target_policy, q_hat))

def cql_penalty(q_values, data_actions):
    return 0.0

def expectile(values, tau, iters=200):
    return float(np.mean(values))
--- solution
import numpy as np

def compounding_error(A_true, A_model, x0, horizon):
    A_true, A_model = np.asarray(A_true, dtype=float), np.asarray(A_model, dtype=float)
    real = np.asarray(x0, dtype=float)
    imagined = real.copy()
    errors = []
    for _ in range(horizon):
        real, imagined = A_true @ real, A_model @ imagined
        errors.append(float(np.linalg.norm(real - imagined)))
    return np.array(errors)

def fit_model(transitions, n_states, n_actions):
    counts = np.zeros((n_states, n_actions))
    next_counts = np.zeros((n_states, n_actions, n_states))
    reward_sums = np.zeros((n_states, n_actions))
    for s, a, r, s_next in transitions:
        counts[s, a] += 1
        next_counts[s, a, s_next] += 1
        reward_sums[s, a] += r
    seen = counts > 0
    P = np.zeros_like(next_counts)
    R = np.zeros_like(reward_sums)
    P[seen] = next_counts[seen] / counts[seen][:, None]
    R[seen] = reward_sums[seen] / counts[seen]
    return P, R, counts

def plan_with_model(P, R, counts, gamma, unknown_value, iters=500):
    Q = np.zeros_like(R)
    seen = counts > 0
    for _ in range(iters):
        V = Q.max(axis=1)
        Q = np.where(seen, R + gamma * P @ V, unknown_value)
    return Q

def ips_estimates(rewards, behaviour_probs, target_probs):
    w = np.asarray(target_probs, dtype=float) / np.asarray(behaviour_probs, dtype=float)
    r = np.asarray(rewards, dtype=float)
    return float(np.mean(w * r)), float(np.sum(w * r) / np.sum(w))

def doubly_robust(actions, rewards, behaviour_probs, target_policy, q_hat):
    actions = np.asarray(actions)
    r = np.asarray(rewards, dtype=float)
    target_policy, q_hat = np.asarray(target_policy, dtype=float), np.asarray(q_hat, dtype=float)
    w = target_policy[actions] / np.asarray(behaviour_probs, dtype=float)
    return float(np.dot(target_policy, q_hat) + np.mean(w * (r - q_hat[actions])))

def cql_penalty(q_values, data_actions):
    q = np.asarray(q_values, dtype=float)
    top = q.max(axis=1)
    log_sum_exp = top + np.log(np.exp(q - top[:, None]).sum(axis=1))
    return float(np.mean(log_sum_exp - q[np.arange(len(q)), data_actions]))

def expectile(values, tau, iters=200):
    v = np.asarray(values, dtype=float)
    m = v.mean()
    for _ in range(iters):
        w = np.where(v > m, tau, 1 - tau)
        m = np.sum(w * v) / np.sum(w)
    return float(m)
--- tests
import numpy as np
errors = compounding_error([[1.0, 0.1], [0.0, 1.0]], [[1.0, 0.1], [0.0, 1.02]], [0.0, 1.0], 50)
assert len(errors) == 50 and abs(errors[0] - 0.02) < 1e-12, "After one step the model's speed is 2% too high: an error of 0.02"
assert np.all(np.diff(errors) > 0) and errors[-1] / errors[0] > 150, "Errors compound: after 50 steps they're far more than 50 times larger"
P, R, counts = fit_model([(0, 1, 1.0, 1), (0, 1, 0.0, 2), (0, 1, 2.0, 1), (1, 0, 5.0, 0)], 3, 2)
assert np.allclose(P[0, 1], [0, 2 / 3, 1 / 3]) and abs(R[0, 1] - 1.0) < 1e-12 and counts[0, 1] == 3, "From three visits: P = [0, 2/3, 1/3] and an average reward of 1"
assert np.allclose(P[1, 0], [1, 0, 0]) and np.all(P[0, 0] == 0) and counts[0, 0] == 0, "Unseen pairs keep all-zero rows"
log = [(0, 0, 0.0, 1)] * 20 + [(1, 0, 1.0, 2)] * 20 + [(2, 0, 0.0, 2)] * 20
P, R, counts = fit_model(log, 3, 2)
hopeful = plan_with_model(P, R, counts, 0.99, 10.0)
cautious = plan_with_model(P, R, counts, 0.99, 0.0)
assert hopeful.argmax(axis=1)[2] == 1 and np.allclose(hopeful[:, 1], 10.0), "Valued optimistically, the untried action in state 2 looks best: good for exploring online"
assert list(cautious.argmax(axis=1)) == [0, 0, 0], "Valued pessimistically, the planner sticks to actions in the data"
assert abs(cautious[0, 0] - 0.99) < 1e-9 and abs(cautious[1, 0] - 1.0) < 1e-9, "Q(0, 0) is the reward of 1 one step later, discounted once"
rng = np.random.default_rng(0)
means, mu, pi, q_hat = np.array([0.2, 0.5, 0.8]), np.array([0.6, 0.3, 0.1]), np.array([0.0, 0.0, 1.0]), np.array([0.25, 0.45, 0.7])
ips, wips, dr = [], [], []
for _ in range(200):
    a = rng.choice(3, size=1000, p=mu)
    r = (rng.random(1000) < means[a]).astype(float)
    i, wi = ips_estimates(r, mu[a], pi[a])
    ips.append(i)
    wips.append(wi)
    dr.append(doubly_robust(a, r, mu[a], pi, q_hat))
    assert abs(doubly_robust(a, r, mu[a], pi, np.zeros(3)) - i) < 1e-9, "With a reward model of zeros, doubly robust reduces to IPS"
assert abs(np.mean(ips) - 0.8) < 0.02 and abs(np.mean(dr) - 0.8) < 0.01 and abs(np.mean(wips) - 0.8) < 0.01, "All three estimators should centre on the new policy's true value of 0.8"
assert np.std(dr) < 0.6 * np.std(ips), "Even a rough reward model should shrink the error bars well below IPS's"
assert abs(np.dot(pi, q_hat) - 0.8) > 0.05, "On its own, the reward model is biased: it says 0.7"
r = np.array([1.0, 0.0, 1.0, 1.0])
assert np.allclose(ips_estimates(r, [0.5, 0.5, 0.25, 0.25], [0.5, 0.5, 0.25, 0.25]), [0.75, 0.75]), "When the two policies agree, both estimates are the average reward"
assert abs(cql_penalty([[1.0, 2.0, 3.0]], [2]) - 0.40760596) < 1e-6 and abs(cql_penalty([[1.0, 2.0, 3.0]], [0]) - 2.40760596) < 1e-6, "The penalty is log-sum-exp minus the data action's value"
assert abs(cql_penalty([[1000.0, 0.0]], [0])) < 1e-9, "Compute log-sum-exp stably"
assert abs(expectile([0.0, 1.0], 0.9) - 0.9) < 1e-9, "For the values 0 and 1, the τ-expectile is τ"
values = rng.normal(size=10000)
levels = [expectile(values, t) for t in (0.1, 0.5, 0.9, 0.99)]
assert abs(levels[1] - values.mean()) < 1e-9 and np.all(np.diff(levels) > 0) and levels[-1] < values.max(), "τ = 0.5 gives the mean, and higher τ moves towards the largest values"
assert abs(cql_penalty([[0.0, 0.0], [0.0, 0.0], [np.log(3), 0.0]], [0, 1, 1]) - 4 * np.log(2) / 3) < 1e-9, "Average the penalty over the states: (ln 2 + ln 2 + ln 4) / 3"
--- hint
In `fit_model`, accumulate counts, next-state counts and reward sums, then divide only where `counts > 0`. In `plan_with_model`, `P @ V` multiplies the last axis of `P` by `V`, giving one expected next value per state-action pair, and `np.where(counts > 0, ..., unknown_value)` fills in the rest.
:::

:::quiz
Q: A planner uses a learned model that's slightly wrong in a few places. Why can its plans be much worse than the small errors suggest?
+ Planning seeks out what the model wrongly rates highly
- Planners ignore the model's predictions, and rely on what they learnt before it
- The model's errors average out over long rollouts
E: Errors also compound over many imagined steps. Short rollouts, replanning and ensemble uncertainty are the usual defences.

Q: What does MuZero's learned model predict?
+ Only what planning needs: rewards, values and policies, in a latent space
- The next video frame, pixel by pixel
- The rules of the game, written as code
E: It never reconstructs observations, so its model can ignore everything that doesn't matter for decisions.

Q: Why does naive Q-learning on a fixed dataset tend to overestimate?
+ Its max picks actions that the data never tried
- The dataset has too many rewards for one network to fit
- Offline data is always noisier than data gathered online
E: The values of those actions are unchecked guesses. Online, trying an overrated action corrects it. Offline, nothing ever does.

Q: Logged data from a policy that took action A 10% of the time. A new policy always takes A. What importance weight does each logged A get?
= 10 ~ 0
E: The weight is π(a)/μ(a) = 1/0.1. Rare actions get large weights, which is why IPS has high variance.

Q: When is the doubly robust estimator unbiased?
+ When either the logging probabilities or the reward model is correct
- Only when both are correct
- Only when the reward model is exactly right
E: The importance-weighted correction removes the model's bias, and a good model shrinks the corrections' variance.
:::
