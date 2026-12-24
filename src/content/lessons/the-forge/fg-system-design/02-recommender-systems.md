---
id: recommender-systems
title: Designing a Recommender
summary: Collaborative filtering, two-tower retrieval, ranking models and multi-task objectives, cold start, diversity, exploration and how to evaluate recommendations.
minutes: 24
xp: 100
tags: recommender systems, system design, ranking, retrieval
---

Recommenders decide much of what people see online: feeds, videos, products, music, ads. They're the most common ML system design interview question, and they show the full funnel architecture of large-scale ML.

## Requirements first

Take "recommend videos on the home page". Clarify: is the goal watch time, satisfaction, or retention? How many users and videos? How fresh must recommendations be (new uploads within minutes)? A latency budget of perhaps 100–200 ms for the whole page.

## Candidate generation: millions → hundreds

Several cheap sources, merged:

- **Collaborative filtering**: users who liked what you liked also liked… Item-to-item similarity from co-interactions is simple and strong.
- **Two-tower models**: one network embeds the user (history, context), another embeds the item (content, metadata); the score is the dot product. Item embeddings are precomputed and searched with **approximate nearest neighbours**, so retrieval stays fast over millions of items.
- **Content-based**: similar items by text, image or audio embeddings, which handles new items with no interactions yet.
- **Heuristics**: trending, followed creators, recently watched series.

## Ranking: hundreds → tens

A richer model scores each candidate with features that are too expensive for retrieval: user–item cross features, recent behaviour, the item's freshness and quality signals, context (time, device). Typically gradient-boosted trees or a deep network, often **multi-task**: predict click, watch time, like and "not interested" at once, then combine them into a final score with weights that reflect the business goal. Optimising clicks alone rewards clickbait.

## Re-ranking: the final list

Apply business logic and list-level goals: **diversity** (not ten videos from one creator), **freshness**, de-duplication, policy filters, and sometimes fairness constraints for creators.

## Hard problems

- **Cold start**: new users (use context, popularity, onboarding choices) and new items (content embeddings, exploration traffic).
- **Feedback loops**: the system only learns about what it shows. Reserve some traffic for **exploration** (bandits), and log the probability that each item was shown so training can correct for it.
- **Position bias**: items at the top get clicked more because they're at the top. Model the position during training, or randomise slightly.
- **Delayed and implicit labels**: clicks are cheap but noisy; satisfaction is valuable but sparse. Survey sampling helps.

## Evaluation

- **Offline**: recall@k for retrieval, NDCG and AUC for ranking, on time-based splits. Offline gains often fail to transfer, because the logged data only covers items the old system showed.
- **Online**: A/B tests on long-term metrics (retention, satisfaction) with guardrails (diversity, creator health, complaints).

:::widget bandits
:::

:::exercise
id: rec-item-cf
title: Item-to-item collaborative filtering
--- prompt
Write `recommend(R, user, k)`: `R` is a 0/1 user × item interaction matrix (NumPy array). Compute the item–item **cosine similarity** matrix from the columns of `R` (guard against items with no interactions, and set each item's similarity to itself to 0). Score every item for the user as the sum of its similarities to the items the user has interacted with, exclude items the user already has, and return the indices of the top `k` items, highest score first (break ties by lower index, which a stable sort on the negated scores gives).
--- starter
import numpy as np

def recommend(R, user, k=3):
    return list(range(k))
--- solution
import numpy as np

def recommend(R, user, k=3):
    R = np.asarray(R, dtype=float)
    norms = np.linalg.norm(R, axis=0)
    norms[norms == 0] = 1.0
    S = (R.T @ R) / np.outer(norms, norms)
    np.fill_diagonal(S, 0.0)
    seen = R[user] > 0
    scores = S[:, seen].sum(axis=1)
    scores[seen] = -np.inf
    order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order[:k]]
--- tests
import numpy as np
R = np.array([
    [1, 1, 0, 0, 0],
    [1, 1, 1, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 1, 1],
    [1, 0, 0, 0, 0],
])
recs = recommend(R, 5, k=2)
assert 0 not in recs, "Never recommend items the user already has"
assert recs == [1, 2], "For a user with only item 0: item 1 (cosine 0.67) then item 2 (cosine 0.41)"
assert recommend(R, 0, k=1) == [2], "For a user with items 0 and 1, item 2 (co-consumed with item 1) is the best new item"
assert recommend(R, 3, k=1) == [0], "User 3's items share no users with items 0–2, so all scores tie at 0 and the lowest index wins"
popular = [[1, 1, 0], [1, 1, 0], [1, 0, 1], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0]]
assert recommend(popular, 7, k=2) == [2, 1], "Item 1 shares more users with item 0, but it's popular with everyone: its cosine is 0.41, against 0.5 for item 2"
several = [[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]]
assert recommend(several, 0, k=1) == [2], "Add up the similarities to everything the user has: 0.95 for item 2, against 0.71 for item 3"
assert recommend([[1, 0], [1, 0]], 0, k=1) == [1], "An item nobody has chosen gets a similarity of 0, not an error"
--- hint
Cosine similarity between columns: `R.T @ R` divided by the outer product of the column norms. Zero the diagonal, sum the columns of S for the user's items, mask the seen items with `-inf`, then sort.
:::

:::quiz
Q: Why are two-tower models popular for candidate generation?
+ Item embeddings can be precomputed and searched with approximate nearest neighbours, making retrieval fast at huge scale
- They are the most accurate possible model
- They need no training data
E: Separating the user and item towers turns retrieval into a dot-product search.

Q: A ranking model optimised purely for clicks starts promoting misleading thumbnails. What is a better objective?
+ A multi-task score combining click, watch time, likes and negative feedback, weighted to reflect real satisfaction
- Optimise clicks harder
- Remove the ranking stage
E: The objective decides what the system rewards; clicks alone reward clickbait.

Q: How can a recommender handle a brand-new item with no interactions?
+ Use content embeddings and give it some exploration traffic
- Wait until it has 1,000 clicks before it can be shown
- Recommend it to everyone
E: Content features and controlled exploration break the cold-start cycle.

Q: Why does reserving some traffic for exploration help?
+ The system only learns about items it shows, so exploration counters the feedback loop
- It reduces server cost
- It speeds up training
E: Without exploration, unshown items never get a chance to prove their value.
:::
