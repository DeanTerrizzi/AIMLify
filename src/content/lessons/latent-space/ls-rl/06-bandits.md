---
id: bandits
title: Multi-Armed and Contextual Bandits
summary: Exploration versus exploitation in its purest form. Regret, ε-greedy, UCB and Thompson sampling, the logarithmic lower bound, contextual bandits for recommendations, and when to use a bandit instead of an A/B test.
minutes: 20
xp: 100
tags: bandits, exploration, thompson sampling, ucb, recommendations
---

A **multi-armed bandit** is reinforcement learning with the state stripped away: repeatedly choose one of $K$ options (arms), receive a random reward, and try to earn as much as possible. With no states to plan over, what remains is the core dilemma of all RL, **exploration versus exploitation**: keep pulling the arm that looks best, or try others that might be better?

Bandits are also directly useful. They choose headlines and thumbnails, allocate traffic between variants, tune ads and recommendations, and pick prompts or models in LLM products.

## Regret

Performance is measured by **regret**: how much reward you lost compared with always pulling the best arm, whose mean is $\mu^*$:

$$\text{Regret}(T) = T\mu^* - \sum_{t=1}^{T} \mathbb E[r_t].$$

A good strategy's regret grows **sublinearly**: eventually it almost always pulls the best arm. Lai and Robbins (1985) proved that no strategy can do better than regret growing logarithmically in $T$, so logarithmic regret is optimal.

## Strategies

- **Greedy**: always pull the arm with the best average so far. An unlucky early sample can make it abandon the best arm forever: **linear** regret.
- **ε-greedy**: explore at random with probability $\varepsilon$. Simple, but with a constant $\varepsilon$ it keeps wasting pulls on arms it already knows are bad: still linear regret, just smaller. Decaying $\varepsilon$ helps.
- **UCB1**: be optimistic in the face of uncertainty. Pull the arm with the highest **upper confidence bound**:

$$\bar x_i + \sqrt{\frac{2\ln t}{n_i}},$$

where $n_i$ counts the pulls of arm $i$. Rarely tried arms get a large bonus; well-measured bad arms are tried less and less often. Logarithmic regret.

- **Thompson sampling**: keep a posterior over each arm's mean (for 0/1 rewards, $\text{Beta}(1 + \text{successes}, 1 + \text{failures})$), draw one sample from each posterior, and pull the arm with the highest draw. Each arm is played with exactly the probability that it's the best one, given the evidence so far. It's simple, achieves logarithmic regret, and usually performs best in practice.

:::widget bandits
{"arms": 5}
:::

## Contextual bandits

Often the best arm depends on who's asking: the best article for a sports fan isn't the best for a cook. A **contextual bandit** observes features $x_t$ (user, time, device) before choosing, and learns a model of reward given context and arm. **LinUCB** uses a linear reward model with confidence bounds; Thompson sampling works with Bayesian models. Li et al. (2010) used a contextual bandit to personalise Yahoo!'s front-page news and reported clear click-through gains over context-free bandits. Contextual bandits sit between supervised learning and full RL: actions affect what feedback you see, but not future states.

## Bandit or A/B test?

| | A/B test | Bandit |
|---|---|---|
| Goal | Learn the true effect with statistical confidence | Earn the most reward while learning |
| Traffic split | Fixed | Shifts towards winners |
| Cost of exploring | Higher, since half the traffic may get the worse variant | Lower |
| Clean inference afterwards | Easy | Harder, since adaptive allocation biases naive estimates |

Use an A/B test when you need a trustworthy effect size for a big decision; use a bandit when there are many variants, short-lived content (headlines, promotions) or high costs to showing losers. Real-world complications include delayed rewards (a purchase days after a click), non-stationarity (tastes drift, so old evidence should fade) and the feedback loops of recommendation systems.

:::exercise
id: bandit-ucb-thompson
title: UCB1 and Thompson sampling
--- prompt
Write two arm-choosing functions for Bernoulli (0/1 reward) bandits. `ucb1_choose(counts, sums, t)`: if any arm has never been pulled, return the first such arm; otherwise return the arm maximising `sums/counts + sqrt(2 ln t / counts)`. `thompson_choose(successes, failures, rng)`: draw one sample per arm from `Beta(1 + successes, 1 + failures)` using `rng.beta` and return the arm with the largest draw. The tests run both on a three-armed bandit and compare their regret with random play.
--- starter
import numpy as np

def ucb1_choose(counts, sums, t):
    return 0

def thompson_choose(successes, failures, rng):
    return 0
--- solution
import numpy as np

def ucb1_choose(counts, sums, t):
    counts = np.asarray(counts, dtype=float)
    sums = np.asarray(sums, dtype=float)
    untried = np.where(counts == 0)[0]
    if len(untried):
        return int(untried[0])
    return int(np.argmax(sums / counts + np.sqrt(2 * np.log(t) / counts)))

def thompson_choose(successes, failures, rng):
    draws = rng.beta(1 + np.asarray(successes, dtype=float), 1 + np.asarray(failures, dtype=float))
    return int(np.argmax(draws))
--- tests
import numpy as np
assert ucb1_choose([3, 0, 2], [1, 0, 2], 5) == 1, "Pull every arm once before using the bound"
assert ucb1_choose([10, 10], [5, 6], 20) == 1, "With equal counts, the better average wins"
assert ucb1_choose([100, 2], [60, 1], 102) == 1, "A rarely pulled arm gets a large exploration bonus"
probs = np.array([0.3, 0.5, 0.7])
def run(policy, T=3000, seed=0):
    rng = np.random.default_rng(seed)
    n, s = np.zeros(3), np.zeros(3)
    regret = 0.0
    for t in range(1, T + 1):
        a = policy(n, s, t, rng)
        r = float(rng.random() < probs[a])
        n[a] += 1
        s[a] += r
        regret += probs.max() - probs[a]
    return regret, n[2] / T
random_regret, _ = run(lambda n, s, t, rng: int(rng.integers(3)))
ucb_regret, ucb_best = run(lambda n, s, t, rng: ucb1_choose(n, s, t))
ts_regret, ts_best = run(lambda n, s, t, rng: thompson_choose(s, n - s, rng))
assert ucb_regret < 0.4 * random_regret and ucb_best > 0.7, "UCB1 should concentrate on the best arm, with far less regret than random play"
assert ts_regret < 0.4 * random_regret and ts_best > 0.7, "Thompson sampling should too"
assert ucb1_choose([50, 20], [35, 10], 70) == 1 and ucb1_choose([50, 20], [35, 9], 70) == 0, "The bonuses are 0.41 and 0.65, so the second arm is chosen while its average trails by less than 0.24"
rng = np.random.default_rng(1)
wins = np.mean([thompson_choose([1, 0], [0, 0], rng) == 0 for _ in range(20000)])
losses = np.mean([thompson_choose([0, 0], [1, 0], rng) == 0 for _ in range(20000)])
assert abs(wins - 2 / 3) < 0.015 and abs(losses - 1 / 3) < 0.015, "After one success, Beta(2, 1) beats an untried arm's Beta(1, 1) two times in three; after one failure, one time in three"
--- hint
For UCB1, check `np.where(counts == 0)` first. For Thompson sampling, `rng.beta(1 + successes, 1 + failures)` draws one value per arm when given arrays.
:::

:::quiz
Q: Why does a purely greedy bandit strategy suffer linear regret?
+ An unlucky start can make it drop the best arm forever
- It explores too much, so that it keeps returning to arms that it knows are bad
- It can't compute averages
E: Without exploration, wrong beliefs are never corrected.

Q: Under UCB1, what happens to an arm's exploration bonus as it gets pulled more?
+ It shrinks
- It grows, as the arm has earned it
- It stays fixed
E: The bonus is proportional to √(ln(t) / n) after n pulls: more data means a tighter confidence bound.

Q: In Thompson sampling with Bernoulli rewards, what is the posterior for an arm with 7 successes and 3 failures, starting from a uniform prior?
+ Beta(8, 4)
- Beta(7, 3)
- Normal(0.7, 0.1)
E: Beta(1 + successes, 1 + failures).

Q: When is a classic A/B test usually the better choice than a bandit?
+ When you need an unbiased estimate for a major decision
- When there are dozens of short-lived variants, such as headlines, to choose between
- When showing a bad variant is very costly
E: Bandits optimise reward during the experiment; A/B tests optimise what you learn.
:::
