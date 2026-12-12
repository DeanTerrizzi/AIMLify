---
id: recommender-systems
title: Recommender Systems
description: Collaborative filtering, implicit feedback, multi-stage pipelines and honest evaluation.
icon: ThumbsUp
---

Q: Collaborative versus content-based filtering
A: Collaborative filtering uses patterns in user–item interactions ("people who liked this also liked that"); content-based filtering uses item features. Hybrids cope better with cold start.

Q: Matrix factorisation for recommendations
A: Approximate the user–item matrix as $UV^\top$ with $k$-dimensional user and item vectors, and score a pair by their dot product. Parameters scale as (users + items) × $k$.

Q: Implicit feedback
A: Clicks, views and purchases instead of ratings. There are no explicit negatives: an unseen item may be unknown rather than disliked, so models weight observed interactions and sample negatives.

Q: Alternating least squares (ALS)
A: Fix the item vectors and solve each user's vector exactly (a small ridge regression), then swap roles. Each half-step is exact and parallel, which suits large, sparse implicit data.

Q: Item-to-item similarity (item kNN)
A: Score an item by its similarity, such as cosine over co-interaction vectors, to the items a user engaged with. Simple, explainable ("because you watched…") and a tough baseline.

Q: Why always compare against popularity?
A: Recommending the most popular items is a strong baseline on many metrics. A model that barely beats it adds little, and may just be rediscovering popularity.

Q: Recall@k for candidate generation
A: The share of a user's held-out relevant items that appear in the top $k$. Retrieval stages are judged on recall, since later stages can only re-rank what was retrieved.

Q: Temporal splits for evaluation
A: Train on interactions before a cut-off date and test on those after it. Random splits leak future behaviour and trends into training and flatter every model.

Q: Negative sampling bias
A: Uniform negatives are too easy, and popular items rarely appear as negatives. In-batch negatives are sampled in proportion to popularity, so they need a log-frequency correction to their scores.

Q: The cold-start problem
A: New users and items have no interactions. Fall back on content features, popularity in context, onboarding questions and exploration until data arrives.

Q: Multi-stage recommendation pipeline
A: Candidate generation (cheap, high recall over millions of items), then ranking (a rich model over hundreds), then re-ranking for business rules, diversity and freshness.

Q: Feedback loops
A: The system only learns about items it shows, so early winners get more exposure and more data. Exploration and off-policy evaluation counter the rich-get-richer effect.

Q: Maximal marginal relevance (MMR)
A: Build the list greedily, scoring each candidate by its relevance minus a penalty for similarity to items already picked. A weight $\lambda$ sets the relevance–diversity trade-off.

Q: Why calibrate click-through predictions?
A: Ranking needs only the order, but auctions, bids and blends of several objectives need real probabilities. Negative sampling and reweighting distort them, so recalibrate afterwards.

Q: Inverse propensity scoring for off-policy evaluation
A: Estimate a new policy's reward from an old policy's logs by weighting each logged outcome by $\pi_{\text{new}}(a \mid x) / \pi_{\text{old}}(a \mid x)$. Unbiased if the old policy explored, but high-variance; clipping the weights trades bias for variance.

Q: Engagement versus satisfaction
A: Clicks and watch time are easy to measure and easy to game (clickbait, outrage). Combine them with longer-term signals: return visits, surveys, completed purchases and negative feedback.

Q: Sequential recommendation
A: Model the order of a user's recent actions (with RNNs or transformers) to predict the next item. It captures short-term intent that a static user vector misses.

Q: Catalogue coverage
A: The share of the catalogue that ever gets recommended. Low coverage hides the long tail, which hurts niche users and smaller suppliers.

Q: Approximate nearest-neighbour recall
A: ANN indexes trade exactness for speed, so some true top-$k$ items are missed. Measure recall against exact search, and tune it with index settings such as the number of probes.
