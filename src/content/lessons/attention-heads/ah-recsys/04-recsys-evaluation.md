---
id: recsys-evaluation
title: Evaluating Recommender Systems
summary: Measuring whether recommendations actually help. Offline ranking metrics and how to compute them honestly, splitting by time, the trap of sampled metrics, beyond-accuracy measures such as coverage and novelty, off-policy evaluation with inverse propensity scoring, and online A/B tests and interleaving.
minutes: 26
xp: 95
tags: recommender-systems, evaluation, ranking-metrics, off-policy-evaluation, ips, interleaving
added: 0.5.0
---

Recommenders are notoriously hard to evaluate. Offline metrics often disagree with online results, published improvements regularly fail to beat well-tuned baselines, and the data you evaluate on was shaped by the system you are trying to replace. This lesson covers the measures and methods that hold up, and the traps that catch even experienced teams.

## Offline evaluation

The standard offline setup:

1. **Split by time.** Train on interactions before a cut-off date, and test on interactions after it. A common variant holds out each user's *last* interaction or last few.
2. **For each test user, rank the whole catalogue**, excluding items they already interacted with during training.
3. **Compare the top K** with the items the user actually engaged with in the test period.

Random splits are tempting but leak the future: the model learns from interactions that happened *after* the ones it is tested on, such as a series a user only discovered later. Time-based splits also expose the model to new items and to shifting tastes, as production does.

### Ranking metrics

For one user, let $R$ be the set of relevant (held-out) items and $\text{rel}_k$ be 1 if the item at rank $k$ is relevant:

- **Precision@K**: the fraction of the top K that is relevant.
- **Recall@K**: the fraction of $R$ found in the top K.
- **Hit rate@K**: 1 if at least one relevant item is in the top K.
- **MRR**: one over the rank of the first relevant item.
- **NDCG@K**: rewards relevant items more the higher they appear, using a logarithmic discount (see the search ranking lesson).
- **Average precision@K**: the precision at each rank where a relevant item appears, averaged:

$$\text{AP@}K = \frac{1}{\min(|R|, K)} \sum_{k=1}^{K} \text{Precision@}k \cdot \text{rel}_k$$

Each metric is averaged over users. Averaging AP gives **MAP@K**.

### Traps

- **No baselines.** Always report the **most-popular** baseline and a well-tuned simple model such as item-to-item similarity or matrix factorisation. Careful replication studies found that many published neural recommenders lost to simple, properly tuned baselines.
- **Sampled metrics.** Ranking all items is expensive, so many papers rank each held-out item against only 100 randomly sampled others. This can **change which model looks best**, because a sample of 100 makes the top of a ranking look much easier than it is among millions. Rank the full catalogue, or apply a statistical correction.
- **Leakage through features**, such as item popularity computed over the whole dataset, including the test period.
- **Repeat consumption.** In music or groceries, people come back to the same items. Decide whether recommending known favourites counts, and measure both cases.

## Beyond accuracy

A system that recommends the same hundred blockbusters to everyone can score well on accuracy and still be bad for users and the catalogue. Common complementary measures:

- **Catalogue coverage**: the fraction of items that appear in anyone's recommendations.
- **Diversity**: how different the items within one list are from each other.
- **Novelty**: how unfamiliar the recommended items are, often measured as the average of $-\log(\text{popularity})$.
- **Serendipity**: relevant items the user wouldn't have found alone.
- **Exposure concentration**: how evenly attention is spread across items or creators, for example a Gini coefficient of impressions.

## The offline–online gap and off-policy evaluation

Logged data only records how users responded to what the **old** system chose to show. If a new model recommends items the old one never showed, the logs say nothing about them, and offline metrics will undervalue that model. Offline improvements therefore often fail to transfer online.

**Off-policy evaluation** estimates how a *new* policy would have performed, using logs from the *old* one. If the old (logging) policy $\mu$ showed action $a_i$ in context $x_i$ and received reward $r_i$, the **inverse propensity scoring (IPS)** estimate of the new policy $\pi$'s average reward is

$$\hat{V}_{\text{IPS}}(\pi) = \frac{1}{n} \sum_{i=1}^{n} r_i\, \frac{\pi(a_i \mid x_i)}{\mu(a_i \mid x_i)}$$

Each logged outcome is reweighted by how much more (or less) often the new policy would have taken the same action. The estimate is unbiased if the logging probabilities are known and every action the new policy might take had some chance of being logged.

In practice:

- **Log the propensities.** Record the probability with which each item was shown. Without them, IPS is impossible. This is one reason to keep a little randomness in production.
- **Variance is the enemy.** Large weights from rare actions make IPS noisy. *Clipping* the weights trades a little bias for much less variance. The **self-normalised** estimator (SNIPS) divides by the sum of the weights instead of $n$. **Doubly robust** estimators combine IPS with a model of the reward.
- **Support.** No reweighting can evaluate actions the logging policy never took.

## Online evaluation

The final judge is an online experiment.

- **A/B tests** split users between the old and new systems. Choose metrics carefully: short-term clicks are easy to move, while long-term retention and satisfaction are what matter but take weeks to read. Add guardrails such as diversity, complaints and creator health. Watch for **novelty effects**: users click on anything new for a while.
- **Interleaving** mixes the results of two rankers into a single list for each user, for example by alternately "drafting" items from each, and credits each click to the ranker that contributed the item. Every user compares both systems directly, so interleaving can detect a difference with ten to a hundred times fewer users than an A/B test. It is widely used to screen ranking changes before a full A/B test.

:::exercise
id: recsys-metrics
title: Ranking metrics, coverage and IPS
--- prompt
Write five functions. `ranked` is a list of item ids in rank order, and `relevant` is a set of item ids.

- `precision_recall_at_k(ranked, relevant, k)`: return `(precision, recall)` for the top `k`.
- `average_precision_at_k(ranked, relevant, k)`: AP@K as defined in the lesson.
- `catalogue_coverage(rec_lists, n_items)`: the fraction of the `n_items` items that appear in at least one of the recommendation lists.
- `ips(rewards, logged_probs, target_probs)`: the IPS estimate of the target policy's average reward, where each array holds, for every logged event, its reward, the probability the logging policy gave the action it took, and the probability the target policy would give that same action.
- `snips(rewards, logged_probs, target_probs)`: the self-normalised version: the weighted sum of rewards divided by the sum of the weights.
--- starter
import numpy as np


def precision_recall_at_k(ranked, relevant, k):
    hits = len(set(ranked[:k]) & set(relevant))
    return hits / k, hits / k


def average_precision_at_k(ranked, relevant, k):
    return 0.0


def catalogue_coverage(rec_lists, n_items):
    return 0.0


def ips(rewards, logged_probs, target_probs):
    return float(np.mean(rewards))


def snips(rewards, logged_probs, target_probs):
    return float(np.mean(rewards))
--- solution
import numpy as np


def precision_recall_at_k(ranked, relevant, k):
    hits = len(set(ranked[:k]) & set(relevant))
    return hits / k, hits / len(relevant)


def average_precision_at_k(ranked, relevant, k):
    relevant = set(relevant)
    hits, total = 0, 0.0
    for i, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def catalogue_coverage(rec_lists, n_items):
    return len({item for rec in rec_lists for item in rec}) / n_items


def ips(rewards, logged_probs, target_probs):
    w = np.asarray(target_probs, dtype=float) / np.asarray(logged_probs, dtype=float)
    return float(np.mean(w * np.asarray(rewards, dtype=float)))


def snips(rewards, logged_probs, target_probs):
    w = np.asarray(target_probs, dtype=float) / np.asarray(logged_probs, dtype=float)
    return float(np.sum(w * np.asarray(rewards, dtype=float)) / np.sum(w))
--- tests
import numpy as np

ranked = [7, 3, 9, 1, 4, 8]
relevant = {3, 4, 5}
p, r = precision_recall_at_k(ranked, relevant, 5)
assert abs(p - 2 / 5) < 1e-12 and abs(r - 2 / 3) < 1e-12, f"Two of the top 5 are relevant, out of 3 relevant items; got {(p, r)}"
assert abs(average_precision_at_k(ranked, relevant, 5) - (1 / 2 + 2 / 5) / 3) < 1e-12, "Precision at ranks 2 and 5, divided by min(|R|, K) = 3"
assert abs(average_precision_at_k([1, 2, 3], {1, 3}, 3) - (1 + 2 / 3) / 2) < 1e-12
assert average_precision_at_k([9, 8], {1}, 2) == 0

assert abs(catalogue_coverage([[1, 2, 3], [2, 3, 4], [1, 4]], 10) - 0.4) < 1e-12

rewards = np.array([1.0, 0.0, 1.0, 1.0])
logged = np.array([0.5, 0.25, 0.2, 0.5])
target = np.array([0.5, 0.5, 0.6, 0.1])
assert abs(ips(rewards, logged, target) - (1 + 0 + 3 + 0.2) / 4) < 1e-12, "Weight each reward by target / logged probability"
weights = target / logged
assert abs(snips(rewards, logged, target) - (1 + 3 + 0.2) / weights.sum()) < 1e-12, "Divide the weighted rewards by the sum of the weights"
assert abs(ips(rewards, logged, logged) - rewards.mean()) < 1e-12, "Evaluating the logging policy itself gives the plain average"
assert abs(average_precision_at_k(ranked, relevant, 2) - (1 / 2) / 2) < 1e-12, "At K = 2 only the first two items count, and min(|R|, K) is 2"
--- hint
For AP@K, walk through the top `k` keeping a count of hits so far; at each relevant item add `hits / rank`. The IPS weight for each event is `target_probs / logged_probs`.
:::

:::quiz
Q: A user has 2 relevant items, which appear at ranks 1 and 3 of a top-5 list. What is AP@5?
= 0.833 ~ 1%
E: Precision is 1/1 at rank 1 and 2/3 at rank 3; (1 + 0.667) / 2 ≈ 0.833.

Q: Why is a random train/test split misleading for recommenders?
+ The model learns from interactions that happened after the ones it's tested on, so it sees the future
- Random splits leave too few test users
- It makes precision impossible to compute
- Recommenders can't be trained on shuffled data
E: Split by time to mimic how the system will be used.

Q: What's wrong with ranking each held-out item against only 100 random items?
+ It can change which model looks best compared with ranking the full catalogue
- It makes the metric take longer to compute
- It always favours the most-popular baseline
- Nothing: it gives the same ranking of models as full evaluation
E: Sampled metrics can be inconsistent with the full-ranking metrics they approximate.

Q: The logging policy showed an item with probability 0.2, the new policy would show it with probability 0.6, and the user clicked. What weight does IPS give this click?
= 3
E: 0.6 / 0.2 = 3: the new policy would have shown this item three times as often.

Q: Why can interleaving detect differences with far fewer users than an A/B test?
+ Each user sees a mix of both rankers' results, so every user compares the two systems directly
- It only counts the most active users
- It ignores clicks on the top result
- It runs both systems on the same server
E: Within-user comparisons remove much of the variation between users.

Q: A recommender's lists cover only 2% of the catalogue, though its recall@10 is high. What is the likely problem?
+ Popularity bias: it keeps recommending the same popular items, starving the long tail
- Its recall is being computed incorrectly
- It recommends too many niche items
- It needs a larger K
E: Accuracy metrics alone reward safe, popular recommendations; track coverage and novelty as well.
:::
