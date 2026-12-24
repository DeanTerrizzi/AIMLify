---
topic: recsys
---

:::problem
id: rec-ndcg-by-hand
title: nDCG by Hand
difficulty: 3
tags: ranking metrics, ndcg
answer: (1/log2(3) + 1/2)/(1 + 1/log2(3))
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A user has exactly 2 relevant items. Your top 3 recommendations are: not relevant, relevant, relevant. With binary relevance, $\text{DCG@3} = \sum_{i=1}^{3} \text{rel}_i / \log_2(i + 1)$. What is nDCG@3, the DCG divided by the best possible DCG?
--- hint
The ideal ranking puts both relevant items first.
--- solution
DCG $= 0 + 1/\log_2 3 + 1/\log_2 4 \approx 0.631 + 0.5 = 1.131$. The ideal DCG is $1 + 0.631 = 1.631$. nDCG $\approx 0.69$. Both relevant items were found, but finding them lower down costs about 30%, because nDCG discounts by position.
:::

:::problem
id: rec-mrr
title: Mean Reciprocal Rank
difficulty: 2
tags: ranking metrics, mrr
answer: (1 + 1/3 + 0 + 1/2)/4
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
For four users, the first relevant item appears at rank 1, rank 3, not at all in the list, and rank 2. What is the mean reciprocal rank?
--- hint
A user with no relevant item in the list scores 0.
--- solution
$(1 + 1/3 + 0 + 1/2)/4 \approx 0.458$. MRR only looks at the first relevant item, so it suits tasks where one good result is enough, such as search with a single right answer. For feeds where users browse many items, recall@k or nDCG@k say more.
:::

:::problem
id: rec-mf-parameters
title: Parameters in Matrix Factorisation
difficulty: 1
tags: matrix factorisation, embeddings
answer: (1e6 + 1e5)*64
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
A matrix factorisation model has 1 million users and 100,000 items, each with a 64-dimensional vector. How many parameters does it have, ignoring biases?
--- hint
One vector per user and one per item.
--- solution
$(1{,}000{,}000 + 100{,}000) \times 64 = 70.4$ million. Nearly all the parameters are user vectors, which see few interactions each, so regularisation matters most there. Many systems replace per-user vectors with a function of the user's history, which also handles new users.
:::

:::problem
id: rec-popularity-baseline
title: The Baseline to Beat
difficulty: 1
tags: baselines, evaluation, popularity
source: AIMLify
added: 0.5.0
--- prompt
A new recommendation model improves recall@20 by 15% over the previous model. What comparison should you add before celebrating?
--- choices
+ A popularity baseline that recommends the most popular items each user hasn't seen, which is often surprisingly hard to beat
- A random baseline
- A larger version of the new model
- The same model trained for longer
--- hint
On many datasets, most interactions involve a small set of popular items.
--- solution
Popularity captures a large share of interactions, especially with offline metrics, which reward recommending what people already interact with. If the new model barely beats it, the gain may not justify the complexity. Reporting popularity alongside, plus metrics for less popular items, puts the improvement in context.
:::

:::problem
id: rec-negative-sampling
title: Sampling Negatives for Implicit Feedback
difficulty: 3
tags: implicit feedback, negative sampling, training
source: AIMLify
added: 0.5.0
--- prompt
A retrieval model is trained on clicks, with negatives sampled uniformly from the catalogue. It learns mainly to separate relevant items from obviously irrelevant ones and ranks poorly among plausible candidates. What helps?
--- choices
+ Harder negatives: items sampled in proportion to popularity, in-batch negatives, or items the user was shown but skipped, with a correction for the sampling bias
- Fewer negatives per positive
- Removing popular items from the training data
- Training on explicit ratings only
--- hint
Uniform negatives from a huge catalogue are almost always trivially easy.
--- solution
Most uniformly sampled items are irrelevant in obvious ways (wrong language, wrong category), so the model learns little from them. Harder negatives teach the distinctions that matter at the top of the ranking. Popularity-based and in-batch sampling bias the model against popular items unless corrected, and "shown but not clicked" can include items the user simply didn't notice.
:::

:::problem
id: rec-two-tower-tradeoff
title: What Two Towers Give Up
difficulty: 3
tags: two-tower models, retrieval, ranking
source: AIMLify
added: 0.5.0
--- prompt
A two-tower model embeds users and items separately and scores them by dot product. Why is it used for retrieval but usually followed by a different model for final ranking?
--- choices
+ Separate towers let item embeddings be precomputed and searched with nearest-neighbour indexes, but they can't use features of the user–item pair, such as how often this user bought from this seller; a ranker can
- Two-tower models are too slow for ranking
- Dot products can't be learned
- Rankers can't use item features
--- hint
What information is the item tower missing when it computes an embedding?
--- solution
Because the item embedding doesn't depend on the user, millions of items can be scored in milliseconds with approximate nearest-neighbour search. The price is that interactions between user and item features are limited to one dot product. The ranking stage scores only a few hundred candidates, so it can afford a richer model with cross features and more context.
:::

:::problem
id: rec-ann-recall
title: Measuring an Approximate Index
difficulty: 2
tags: nearest neighbour search, ann, evaluation
source: AIMLify
added: 0.5.0
--- prompt
You replace exact nearest-neighbour search over item embeddings with an approximate index that's 50 times faster. How should you check what you lost?
--- choices
+ Measure the index's recall@k against exact search on real queries, and check the end-to-end recommendation metrics, while tuning the index's speed–recall settings
- Check that the index returns k results
- Compare the index's memory use only
- Approximate indexes are exact for embeddings, so nothing is lost
--- hint
The approximate index may miss some of the true nearest neighbours.
--- solution
Approximate indexes (graph-based or clustered) trade recall for speed through settings like the number of clusters probed or the search breadth. Recall of the true top-k neighbours is the direct measure; downstream metrics show whether the misses matter. Typical production settings keep recall around 95% or higher.
:::

:::problem
id: rec-multistage
title: Why Recommenders Have Stages
difficulty: 2
tags: system design, retrieval, ranking
source: AIMLify
added: 0.5.0
--- prompt
Why do large recommenders use a pipeline of candidate generation, ranking and re-ranking rather than one model that scores every item?
--- choices
+ Scoring millions of items with a rich model is too slow, so cheap models narrow the catalogue to hundreds of candidates, a rich model ranks them, and a final step applies diversity and business rules
- One model can't be trained on so many items
- Each stage is owned by a different team
- Re-ranking makes the model more accurate on its own
--- hint
Think about how much compute each request can afford.
--- solution
Each stage spends more compute per item on fewer items. Retrieval often combines several sources (two-tower, co-occurrence, recent popularity), the ranker optimises the main objective, and re-ranking handles what the ranker doesn't model: diversity, freshness, removing duplicates and policy rules.
:::

:::problem
id: rec-estimate-position-bias
title: Estimating Position Bias
difficulty: 3
tags: position bias, propensities, experiments
source: AIMLify
added: 0.5.0
--- prompt
To correct clicks for position bias, you need the probability that a user examines each position. How can you estimate it?
--- choices
+ For a small share of traffic, randomly swap or shuffle the top results, so differences in click rates between positions reflect position rather than relevance
- Assume the probability halves at each position
- Use the click-through rate at each position in normal traffic
- Ask users which positions they looked at
--- hint
In normal traffic, better items are shown higher, so position and relevance are mixed up.
--- solution
Normal click rates by position mix the effect of position with the ranker's choices. Randomising positions for a small slice breaks that link, so the click rate of the same items at different positions reveals the examination probability. Methods that use natural variation between rankers can reduce how much randomisation is needed.
:::

:::problem
id: rec-feedback-loop
title: The Rich Get Richer
difficulty: 2
tags: feedback loops, exploration, popularity bias
source: AIMLify
added: 0.5.0
--- prompt
A recommender is retrained every day on clicks from its own recommendations. Over months, a smaller and smaller set of items gets most of the clicks. Why, and what helps?
--- choices
+ Items it shows get clicks and so look better in the next training set, while items it never shows can't prove themselves; reserve some traffic for exploration and correct for exposure when training
- Users' tastes are converging
- The model is underfitting
- Daily retraining is too frequent
--- hint
What data does the model collect about items it doesn't recommend?
--- solution
The system only learns about what it shows, so early winners are reinforced and new or niche items starve. Exploration (bandit-style traffic for less-shown items), inverse-propensity weighting of logged data, and monitoring how concentrated exposure is all counter the loop.
:::

:::problem
id: rec-diversity-mmr
title: Ten Nearly Identical Results
difficulty: 2
tags: diversity, re-ranking, mmr
source: AIMLify
added: 0.5.0
--- prompt
A user who bought a tent sees ten nearly identical tents as recommendations. Which re-ranking approach addresses this?
--- choices
+ Maximal marginal relevance: pick items one at a time, scoring each by its relevance minus a penalty for similarity to the items already picked
- Sort the items by price
- Remove the top-scoring item
- Show items in random order
--- hint
The value of an item depends on what's already in the list.
--- solution
A ranker scores each item independently, so similar items get similar scores and cluster together. MMR and related greedy methods trade a little relevance for coverage of the user's possible interests, and a weight controls the balance. It's also worth asking whether the user still wants tents at all, now that they've bought one.
:::

:::problem
id: rec-calibrated-ctr
title: Why Ad Click Models Must Be Calibrated
difficulty: 3
tags: calibration, ads, click-through rate
source: AIMLify
added: 0.5.0
--- prompt
In an ad auction, each ad's rank is its bid multiplied by its predicted click-through rate. Why does this system need calibrated probabilities, not just a good ranking of clicks?
--- choices
+ The predicted rate is multiplied by money, so if it's too high for some ads, they win auctions they shouldn't and advertisers are charged wrongly; a good AUC alone doesn't ensure that
- Calibration makes the model train faster
- Auctions use only the ranking of ads
- Calibration is required for AUC to be computed
--- hint
Ranking quality is about order; the auction uses the values.
--- solution
AUC is unchanged by any monotone transformation of the scores, but the auction isn't. Ad models are trained with log loss, monitored for calibration (predicted versus actual click rates, by segment), and recalibrated after changes such as negative downsampling.
:::

:::problem
id: rec-clicks-vs-satisfaction
title: Optimising Clicks
difficulty: 2
tags: objectives, proxies, engagement
source: AIMLify
added: 0.5.0
--- prompt
A video recommender optimised for clicks starts favouring misleading thumbnails, and watch time per session falls. What should the objective look like?
--- choices
+ Combine signals of value after the click, such as watch time, completion and explicit feedback, with clicks, and track satisfaction and long-term return visits as guardrails
- Optimise clicks harder
- Remove thumbnails
- Recommend only the most popular videos
--- hint
A click is a prediction of value, not value itself.
--- solution
Clicks are cheap to collect and easy to game. Multi-task rankers predict several outcomes (click, watch time, likes, "not interested") and combine them with weights chosen from experiments that track long-term metrics. Surveys asking users whether they were satisfied provide labels that clicks can't.
:::

:::problem
id: rec-off-policy
title: Evaluating a New Policy on Old Logs
difficulty: 3
tags: off-policy evaluation, inverse propensity scoring
source: AIMLify
added: 0.5.0
--- prompt
You want to estimate how a new recommendation policy would perform using logs collected under the old policy, which recorded the probability with which it showed each item. What does inverse propensity scoring do, and what's its weakness?
--- choices
+ It reweights each logged outcome by how much more (or less) likely the new policy is to show that item than the old one; it's unbiased, but very noisy when the policies differ a lot
- It replays the logs and ignores items the new policy wouldn't show; it's always accurate
- It trains the new policy on the logs; it can't be biased
- It compares the two policies' predicted scores; it needs no logs
--- hint
The weight is $\pi_{\text{new}}(a \mid x) / \pi_{\text{old}}(a \mid x)$.
--- solution
Logged outcomes are evidence about the actions the old policy took. Reweighting makes them represent the new policy's choices in expectation. When the new policy favours actions the old one rarely took, a few events get enormous weights, so estimates swing wildly. Clipping weights, self-normalisation and doubly robust estimators reduce the variance at some cost in bias. It only works if the old policy logged its probabilities and gave every action some chance.
:::

:::problem
id: rec-design-grocery-cold-start
title: Recommendations for a New Grocery App
difficulty: 4
tags: system design, cold start, recommendations
source: Design case
added: 0.5.0
--- prompt
A grocery delivery app has just launched in one city, with 20,000 products and a few thousand customers, most with fewer than three orders. Design its first recommendation system for the home page and the basket page, and say how it should evolve as data grows.
--- hint
With so little history, what information do you have about products and customers?
--- hint
Groceries are bought repeatedly; that's unusual among recommendation problems.
--- solution
**Start simple.** Home page: the customer's own previously bought items ("buy again") first, because grocery orders repeat heavily, then popular items by category, time of day and season. Basket page: items frequently bought together, from co-occurrence counts in orders (with smoothing towards popularity for rare items).

**Use content.** Product attributes (category, brand, dietary labels, price) give a content-based similarity for new items and sparse customers; text and image embeddings from pretrained models make this easy.

**Business rules.** Stock and delivery-area availability, no out-of-stock items, dietary preferences the user set.

**Measure.** Basket size, add-to-cart rate from recommendations, repeat orders; A/B test each change against the popularity baseline.

**Evolve.** As orders accumulate, add matrix factorisation or a two-tower model for retrieval, then a ranker combining personal history, item features and context, then sequence models of the basket being built. Keep the "buy again" module: it's often the strongest single feature in grocery.
:::

:::problem
id: rec-code-ndcg
title: nDCG@k from Scratch
difficulty: 2
tags: ranking metrics, ndcg, python
source: AIMLify
added: 0.5.0
--- prompt
Write `ndcg_at_k(ranked, relevant, k)`. `ranked` is a list of item IDs in the order recommended, and `relevant` a set of relevant item IDs (binary relevance). Compute $\text{DCG@}k = \sum_{i=1}^{k} \text{rel}_i / \log_2(i + 1)$, divide it by the DCG of the best possible ranking (all relevant items first, at most $k$ of them), and return 0.0 if there are no relevant items.
--- starter
import math

def ndcg_at_k(ranked, relevant, k):
    # TODO: this is precision@k, not nDCG
    if not relevant:
        return 0.0
    return sum(1 for item in ranked[:k] if item in relevant) / k
--- reference
import math

def ndcg_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    dcg = sum(1 / math.log2(i + 2) for i, item in enumerate(ranked[:k]) if item in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal
--- tests
import math
assert ndcg_at_k(["a", "b", "c"], {"a", "b"}, 3) == 1.0, "A perfect ranking scores 1"
expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
assert abs(ndcg_at_k(["x", "a", "b"], {"a", "b"}, 3) - expected) < 1e-12
assert abs(ndcg_at_k(["a", "x"], {"a", "b", "c"}, 2) - 1 / (1 + 1 / math.log2(3))) < 1e-12, "The ideal ranking has at most k relevant items"
assert ndcg_at_k(["x", "y"], set(), 2) == 0.0
assert ndcg_at_k(["x", "a"], {"a"}, 1) == 0.0, "Only the top k count"
--- hint
Position $i$ (counting from 0) is discounted by $\log_2(i + 2)$.
--- hint
The ideal DCG puts $\min(k, |\text{relevant}|)$ relevant items at the top.
--- solution
DCG rewards relevant items more the higher they appear, and dividing by the ideal DCG puts every user on a scale from 0 to 1, so users with many or few relevant items can be averaged. A common bug is to compute the ideal over all relevant items rather than the best $k$, which makes perfect top-$k$ lists score below 1 for users with many relevant items.
:::

:::problem
id: rec-code-als-user
title: One ALS User Update
difficulty: 3
tags: matrix factorisation, als, ridge regression
source: AIMLify
added: 0.5.0
--- prompt
In alternating least squares, with item vectors fixed, each user's vector solves a ridge regression. Write `als_user(V, items, ratings, lam)`: `V` is the $(n_\text{items}, d)$ matrix of item vectors, `items` a list of the item indices the user rated, `ratings` their ratings, and `lam` the regularisation strength. Return
$$u = (V_S^\top V_S + \lambda I)^{-1} V_S^\top r_S,$$
where $V_S$ holds the rows of the rated items. A user with no ratings gets the zero vector.
--- starter
import numpy as np

def als_user(V, items, ratings, lam):
    # TODO: uses every item, as if unrated items had rating 0
    r = np.zeros(len(V))
    r[items] = ratings
    return np.linalg.solve(V.T @ V + lam * np.eye(V.shape[1]), V.T @ r)
--- reference
import numpy as np

def als_user(V, items, ratings, lam):
    d = V.shape[1]
    if len(items) == 0:
        return np.zeros(d)
    VS = V[items]
    r = np.asarray(ratings, dtype=float)
    return np.linalg.solve(VS.T @ VS + lam * np.eye(d), VS.T @ r)
--- tests
import numpy as np
rng = np.random.default_rng(0)
V = rng.normal(size=(50, 4))
items = [3, 7, 11, 20, 42, 5]
true_u = np.array([1.0, -0.5, 2.0, 0.0])
ratings = V[items] @ true_u
u = als_user(V, items, ratings, 1e-9)
assert np.allclose(u, true_u, atol=1e-6), "With almost no regularisation, exact ratings recover the user vector"
u2 = als_user(V, items, ratings, 10.0)
assert np.linalg.norm(u2) < np.linalg.norm(u), "Regularisation shrinks the vector"
assert np.allclose(als_user(V, [], [], 1.0), 0), "No ratings, zero vector"
assert np.allclose(als_user(V, [9], [4.0], 0.5), 4 * V[9] / (V[9] @ V[9] + 0.5)), "With one rating, the solution is r · v / (‖v‖² + λ)"
--- hint
Select the rated rows with `V[items]`; only those enter the regression.
--- solution
With item vectors fixed, each user's problem is a small ridge regression on the items they rated, and every user can be solved independently, which makes ALS easy to parallelise. Treating unrated items as zeros is a different model: for explicit ratings it's wrong, since most items are unrated rather than disliked. (Implicit-feedback ALS does use all items, but with low confidence weights for the unobserved ones.)
:::

:::problem
id: rec-assist-time-split
title: The Assistant's Train/Test Split by Time
difficulty: 2
tags: evaluation, time split, leakage, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for `time_split(events, cutoff)`. `events` is a list of `(user, item, ts)` tuples. Training data is every event with `ts < cutoff`. Test data is every event with `ts >= cutoff` whose user **and** item both appear in the training data (so the model has vectors for them). Return `(train, test)`.

The draft has two bugs. Find and fix them.
--- assistant
def time_split(events, cutoff):
    train = [e for e in events if e[2] <= cutoff]
    users = {u for u, _, _ in train}
    test = [e for e in events if e[2] >= cutoff and e[0] in users]
    return train, test
--- reference
def time_split(events, cutoff):
    train = [e for e in events if e[2] < cutoff]
    users = {u for u, _, _ in train}
    items = {i for _, i, _ in train}
    test = [e for e in events if e[2] >= cutoff and e[0] in users and e[1] in items]
    return train, test
--- tests
events = [("u1", "a", 1), ("u1", "b", 2), ("u2", "a", 3), ("u1", "c", 5), ("u2", "b", 5), ("u3", "a", 6), ("u2", "z", 7)]
train, test = time_split(events, 5)
assert train == [("u1", "a", 1), ("u1", "b", 2), ("u2", "a", 3)]
assert not set(train) & set(test), "An event must not be in both sets"
assert ("u2", "b", 5) in test, "Events exactly at the cutoff belong to the test set"
assert ("u1", "c", 5) not in test, "Item c never appears in training"
assert ("u2", "z", 7) not in test and ("u3", "a", 6) not in test
--- hint
Where does an event with `ts == cutoff` end up in the draft?
--- hint
The model has no vector for an item it never saw in training.
--- solution
Two bugs:

1. **Events at the cutoff land in both sets.** With `<=` for training and `>=` for test, those events leak into training, and the model is scored partly on data it was trained on. Use `<` for training.
2. **Unseen items aren't filtered.** The spec says to keep only test events whose item appears in training; without that, the model is asked to score items it has no vector for (and the code that does so often silently uses a default). Cold-start items deserve their own evaluation.

Splitting by time is what makes recommender evaluation honest: a random split lets the model learn from interactions that happened after the ones it's asked to predict.
:::
