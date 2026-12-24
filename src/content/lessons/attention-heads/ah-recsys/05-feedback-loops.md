---
id: feedback-loops
title: Feedback Loops, Bias and Exploration
summary: Recommenders shape the data they learn from. Exposure, position, popularity and selection bias, degenerate feedback loops and filter bubbles, exploration with bandits, correcting logged data with propensity weights, and choosing objectives beyond clicks.
minutes: 24
xp: 90
tags: recommender-systems, feedback-loops, bias, exploration, bandits, objectives
added: 0.5.0
---

Most machine learning learns from a fixed sample of the world. A recommender learns from a world it **creates**. It decides what people see, people respond only to what they saw, those responses become the next training set, and the next model decides again. This loop is the source of the most stubborn problems in recommendation, and of some of its biggest effects on society.

## The biases in logged data

- **Exposure bias.** An item nobody clicked might be unappealing, or might never have been shown. Logged data can't tell these apart.
- **Popularity bias.** Popular items collect the most interactions, so models learn to recommend them more, so they collect even more: the rich get richer, and the long tail of the catalogue starves.
- **Selection bias in ratings.** People rate what they chose to watch, and mostly when they loved or hated it. Ratings are therefore *missing not at random*. Datasets where users rated randomly chosen items show far more low ratings than ordinary logs.
- **Conformity.** Seeing an item's average rating, or that it is "trending", changes how people rate and choose it.

**Position bias** needs a closer look. Items at the top of a list get more clicks partly *because* they are at the top. In a simple *position-based model*, a click needs two things: the user must examine the slot, and must find the item relevant.

$$P(\text{click}) = P(\text{examine} \mid \text{pos}) \times P(\text{relevant} \mid \text{item})$$

If examination falls sharply down the page, a model trained on raw clicks confuses "shown high" with "good".

## Degenerate feedback loops

Combine these biases with retraining and the system can lock itself in:

1. The model is slightly more confident about some items.
2. It shows them more, and shows everything else less.
3. Users can only interact with what they are shown, so the logged interest narrows.
4. The next model, trained on those logs, becomes even more confident.

Simulations show how such loops can shrink the range of content a user sees, even when their underlying interests are broad. This is the mechanism behind concerns about **filter bubbles**. How strong the effect is on real platforms is still debated, but the mechanism is easy to reproduce.

Feedback also shapes which items succeed. In a well-known experiment with an artificial music market, showing people how often each song had been downloaded made success both more unequal and less predictable. The same songs became hits or flops depending on early luck.

## Exploration

The cure for "we only learn about what we show" is to sometimes show things the model is unsure about. This is the explore–exploit trade-off from the bandits lesson:

- **ε-greedy:** with a small probability ε, show a random candidate instead of the top one.
- **Upper confidence bounds:** rank by an optimistic estimate, the score plus a bonus that is larger for items with little data.
- **Thompson sampling:** rank by a random draw from each item's posterior, so uncertain items sometimes come out on top.
- **Contextual bandits** do all this using features of the user and the item. A 2010 study at Yahoo! used one to personalise news headlines, with clear gains in clicks.

Exploration costs some short-term engagement. Teams usually reserve a small exploration budget, for example a few per cent of traffic or a few slots per page, and target it where learning is most valuable, such as new items.

## Learning from biased logs

- **Log propensities.** Record the probability with which each item was shown. That makes the data correctable.
- **Propensity-weighted training.** Weight each logged example by the inverse of its probability of being shown, as in IPS evaluation, so rarely shown items count for more. Clip the weights to control variance.
- **Position debiasing.** Estimate the examination probability of each slot, for example from small randomised swaps of results, and divide it out, or give the model the position as a feature during training and fix it to a constant when serving.
- **Off-policy reinforcement learning.** YouTube trained a recommender with a policy-gradient method plus an off-policy correction for the fact that its logs came from earlier systems. Treating recommendation as a sequence of decisions improved long-term metrics.

## What to optimise

The choice of objective shapes the product and its effect on people:

- **Clicks** reward clickbait: sensational thumbnails and misleading headlines.
- **Watch time** rewards long, compulsive content and autoplay, not necessarily satisfaction.
- **Explicit satisfaction signals**, such as surveys ("Was this worth your time?"), likes, and "not interested" clicks, are sparse but closer to what users value. Platforms train models to predict them and add them to the ranking objective.
- **Long-term outcomes**, such as whether people come back and are happy weeks later, are what matter most, but they are hard to attribute to individual recommendations.
- **Several stakeholders.** Users, creators, advertisers and the platform all have interests. Creator-side fairness, such as giving new creators a chance to be seen, keeps a marketplace healthy.

Regulators have started to weigh in. The EU's Digital Services Act, for example, requires very large platforms to explain the main parameters of their recommender systems and to offer at least one option that is not based on profiling.

:::exercise
id: rec-exploration
title: Why recommenders need exploration
--- prompt
Simulate a recommender that shows one of several items per round and learns from clicks.

`simulate(true_ctr, rounds, epsilon, rng)`:

- Keep, for each item, how many times it was shown and how many clicks it got. An item's estimated click rate is clicks / shows, or 0 if it has never been shown.
- Each round: with probability `epsilon`, choose an item uniformly at random; otherwise choose the item with the highest estimated click rate, breaking ties by the lowest index (as `np.argmax` does).
- The user clicks with probability `true_ctr[item]`. Update the counts.
- Return `(shows, clicks)` as NumPy integer arrays.

Use `rng.random()` and `rng.integers(...)` from the NumPy `Generator` you are given.

Then write `regret(true_ctr, shows)`: the expected number of clicks lost compared with always showing the best item, which is the total number of rounds times the best click rate, minus the sum over items of shows × click rate.
--- starter
import numpy as np


def simulate(true_ctr, rounds, epsilon, rng):
    n = len(true_ctr)
    shows = np.zeros(n, dtype=int)
    clicks = np.zeros(n, dtype=int)
    for _ in range(rounds):
        estimates = np.where(shows > 0, clicks / np.maximum(shows, 1), 0.0)
        item = int(np.argmax(estimates))
        shows[item] += 1
        clicks[item] += int(rng.random() < true_ctr[item])
    return shows, clicks


def regret(true_ctr, shows):
    return 0.0
--- solution
import numpy as np


def simulate(true_ctr, rounds, epsilon, rng):
    n = len(true_ctr)
    shows = np.zeros(n, dtype=int)
    clicks = np.zeros(n, dtype=int)
    for _ in range(rounds):
        if rng.random() < epsilon:
            item = int(rng.integers(n))
        else:
            estimates = np.where(shows > 0, clicks / np.maximum(shows, 1), 0.0)
            item = int(np.argmax(estimates))
        shows[item] += 1
        clicks[item] += int(rng.random() < true_ctr[item])
    return shows, clicks


def regret(true_ctr, shows):
    ctr = np.asarray(true_ctr, dtype=float)
    shows = np.asarray(shows, dtype=float)
    return float(shows.sum() * ctr.max() - np.sum(shows * ctr))
--- tests
import numpy as np

ctr = [0.05, 0.10, 0.30]
shows, clicks = simulate(ctr, 3000, 0.0, np.random.default_rng(0))
shows, clicks = np.asarray(shows), np.asarray(clicks)
assert shows.sum() == 3000 and clicks.sum() <= 3000
assert shows[1] == 0 and shows[2] == 0, "Without exploration, the greedy recommender never tries the better items: the loop locks in"
assert abs(regret(ctr, shows) - 3000 * 0.25) < 1e-9, "Every round showed an item 0.25 worse than the best"

shows, clicks = simulate(ctr, 20000, 0.1, np.random.default_rng(1))
shows, clicks = np.asarray(shows), np.asarray(clicks)
assert shows.min() > 400, "With epsilon = 0.1, every item gets shown"
assert shows[2] > 0.8 * 20000, "Exploration lets the recommender discover and then favour the best item"
estimate = clicks[2] / shows[2]
assert abs(estimate - 0.30) < 0.03, f"The best item's click rate should be estimated well; got {estimate:.3f}"
assert regret(ctr, shows) < 1000, "Exploring costs far less than getting stuck, which would lose 5,000 expected clicks here"
assert abs(regret([0.1, 0.2], [10, 30]) - (40 * 0.2 - (1 + 6))) < 1e-12
--- hint
Inside the loop, draw `rng.random()` once to decide whether to explore; if so pick `rng.integers(n)`, otherwise take `np.argmax` of the current estimates. Draw `rng.random()` again for the click.
:::

:::quiz
Q: Slot 1 is examined by every user and slot 4 by a quarter of them. An item in slot 4 got 5 clicks from 1,000 impressions. Under the position-based model, what is its click rate when examined?
= 0.02
E: Only about 250 of the impressions were examined, so 5 / 250 = 0.02.

Q: Why are explicit ratings "missing not at random"?
+ People choose what to consume and what to rate
- Ratings are deleted at random by the platform to save space
- Every user rates the same number of items, whatever their taste
- Missing ratings are always low ratings
E: So the unrated items differ systematically from the rated ones. Treating the observed ratings as a random sample overestimates how much people like things in general.

Q: What is a degenerate feedback loop in a recommender?
+ A system that learns only from what it chose to show
- A bug that makes the model retrain in an infinite loop
- Users clicking the same item repeatedly, until it tops every list
- A recommender that runs out of items that a user hasn't seen yet
E: Users can only respond to the narrow set it shows, so retraining makes it ever more confident in that set. Exploration and propensity weighting are the standard countermeasures.

Q: Why should a recommender log the probability with which each item was shown?
+ So that later training can correct for what was shown
- To make the logs smaller, because a probability takes less space than a list of items
- Because users can see the probabilities
- To speed up nearest-neighbour search
E: Without propensities, inverse propensity weighting is impossible.

Q: A greedy recommender with no exploration estimates click rates from its own logs. What can go wrong?
+ It may never find out that other items are better
- It always ends up showing random items to every one of its users
- It overestimates every item's click rate by the same amount
- It can't compute click rates at all
E: You only learn about what you show; the simulation exercise shows the lock-in directly.

Q: A platform ranks videos purely by predicted click probability. Which problem is most likely to appear?
+ Clickbait that attracts clicks but disappoints
- Videos that are too short to hold people's attention
- Fewer clicks overall, as people get tired of choosing
- Recommendations that are too diverse for most viewers
E: That's why rankers add satisfaction signals, surveys and negative feedback to the objective.
:::
