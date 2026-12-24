---
id: ranking
title: "Ranking Models: Feature Crosses to Deep CTR Models"
summary: Scoring a few hundred candidates with every signal available. Click-through prediction, why feature crosses matter, factorisation machines and their linear-time trick, Wide & Deep, DeepFM and cross networks, giant embedding tables, multi-task ranking and sample selection bias, calibration after negative sampling, and re-ranking for diversity.
minutes: 26
xp: 95
tags: recommender-systems, ranking, ctr-prediction, factorization-machines, multi-task, calibration
added: 0.5.0
---

Retrieval hands over a few hundred candidates. The **ranking** stage now has the time budget to look at each one closely, with hundreds of features: who the user is, what they did in the last minute, what the item is, how fresh it is, how similar users responded, and the context of the request. Ranking models decide the final order of feeds, search results and ads, and in advertising they directly set prices. This lesson follows how they evolved.

## The core task: predicting engagement

Most ranking models predict the probability of an action, such as a click, given a user, an item and a context. This is **click-through rate (CTR) prediction**, the most studied problem in industrial machine learning. Features are mostly categorical and extremely high-dimensional: user ID, item ID, advertiser, category, device, city, hour of day. One-hot encoded, they produce sparse vectors with millions or billions of dimensions, of which only a few dozen are non-zero for any one example.

The first large systems used **logistic regression** on these sparse features, trained online on billions of examples, often with the hashing trick to bound the feature space. Facebook's 2014 ads system added a twist that became widely copied: the leaves of gradient-boosted trees, used as extra input features for the logistic regression.

## Feature crosses

A linear model adds up the effects of its features independently. Many effects are interactions:

- a user in Paris and a restaurant in Paris;
- a teenager and a video game;
- a rainy day and an umbrella ad.

The classic fix is a **feature cross**, a new feature that is 1 when both conditions hold. Crosses work, but with millions of features there are trillions of possible pairs, most never seen in training. Choosing crosses by hand became a large part of the job.

## Factorisation machines

**Factorisation machines** (FMs, 2010) learn all pairwise interactions without listing them. Each feature $i$ gets a weight $w_i$ and a $k$-dimensional embedding $\mathbf{v}_i$, and the strength of the interaction between two features is the dot product of their embeddings:

$$\hat{y}(\mathbf{x}) = w_0 + \sum_i w_i x_i + \sum_{i<j} \langle \mathbf{v}_i, \mathbf{v}_j \rangle\, x_i x_j$$

Two properties make FMs powerful.

**They generalise to pairs never seen together.** Each embedding is learned from all of its feature's interactions, so the model can score the pair (new user's city, restaurant) sensibly even if that pair never occurred.

**They are fast.** The pairwise sum looks quadratic in the number of features, but it can be rewritten as

$$\sum_{i<j} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2} \sum_{f=1}^{k} \Big[\Big(\sum_i v_{i,f}\, x_i\Big)^2 - \sum_i v_{i,f}^2\, x_i^2\Big]$$

which costs $O(kn)$, and only the non-zero features need to be visited.

Matrix factorisation is the special case of an FM whose only features are a one-hot user ID and a one-hot item ID. Variants such as field-aware FMs won several advertising competitions.

## Deep ranking models

From 2016, neural networks took over, mostly by combining embeddings of sparse features with explicit ways to model interactions:

- **Wide & Deep** (Google Play, 2016) trains two parts jointly. A *wide* linear model with hand-picked crosses **memorises** specific combinations, and a *deep* network over feature embeddings **generalises** to unseen ones.
- **DeepFM** (2017) replaces the wide part with an FM, sharing embeddings with the deep part, so no manual crosses are needed.
- **Deep & Cross Network** (2017, with an improved version in 2020) adds *cross layers* that explicitly multiply the input with each layer's output, building interactions of increasing degree cheaply.
- **DLRM** (Meta, 2019) takes pairwise dot products between all feature embeddings, then feeds them to an MLP. It became a standard benchmark for recommendation hardware.
- **Attention over behaviour** (Alibaba's DIN, 2018, and many successors) weights the user's past actions by their relevance *to the candidate being scored*: when ranking a pair of running shoes, past sports purchases matter more than past book purchases. Today transformers over long behaviour sequences are common.

These models are dominated by their **embedding tables**: one row per user, item, advertiser and so on, totalling billions of parameters and terabytes of memory. They are sharded across many machines or GPUs. The dense part of the network is comparatively tiny, an unusual profile that shapes the hardware and training systems (see the Compute Graph track).

## Multi-task ranking

Clicks alone are a poor objective, because clickbait gets clicks. Production rankers predict several outcomes at once: click, like, share, comment, watch time, purchase, and negative signals such as "not interested" or hiding the item. The final score combines them with weights that reflect their value to the business and to users, for example

$$\text{score} = \mathbb{E}[\text{watch time}] + w_1 P(\text{like}) - w_2 P(\text{dismiss})$$

The tasks share most of the network. To stop tasks from interfering, architectures such as **multi-gate mixture-of-experts** (MMoE, 2018) give each task its own learned mixture of shared expert subnetworks.

### Sample selection bias

Some outcomes are only observed after others. A purchase can only follow a click. A conversion model trained only on clicked impressions learns from a skewed sample, yet it is applied to every candidate. Alibaba's **ESMM** (2018) fixed this by training over all impressions, predicting $P(\text{click})$ and $P(\text{click and buy}) = P(\text{click}) \times P(\text{buy} \mid \text{click})$, so the conversion part is learned implicitly over the whole space.

## Calibration

For ranking a feed, only the *order* of the scores matters. In advertising, the probabilities themselves matter. An auction typically ranks ads by bid × predicted CTR, so an ad whose CTR is overestimated wins slots it shouldn't. And when advertisers bid per click but pay per impression, a model that is 20% overconfident overcharges them by about 20%. Ads models are therefore tracked with log loss and calibration checks, not just ranking metrics.

A common source of miscalibration is **negative downsampling**. Clicks are rare (often well under 1% of impressions), so training sets keep all positives but only a fraction $w$ of the negatives. A model trained on that data predicts too high. If it outputs $q$, the calibrated probability is

$$p = \frac{q}{q + (1 - q)/w}$$

## Re-ranking the final list

Scoring items one at a time ignores how they look together. Ten near-identical videos in a row is a poor list, even if each is individually relevant. A final **re-ranking** pass applies list-level goals:

- **Diversity.** Methods such as maximal marginal relevance pick items one by one, trading off each item's score against its similarity to items already chosen.
- **Business and policy rules:** de-duplication, freshness quotas, limits per creator, removing items that violate policies.
- **Fairness to providers**, such as giving new creators some exposure.

:::exercise
id: fm-predict
title: Factorisation machines in linear time
--- prompt
The starter includes `fm_naive(X, w0, w, V)`, which computes factorisation machine predictions with an explicit double loop over feature pairs. `X` has shape `(n_samples, n_features)`, `w` shape `(n_features,)` and `V` shape `(n_features, k)`.

1. Write `fm_fast(X, w0, w, V)` that returns the same predictions using the $O(kn)$ identity from the lesson, vectorised with NumPy and with no loops over features.
2. Write `recalibrate(q, rate)`: a model trained with only a fraction `rate` of the negatives kept predicts `q`. Return the calibrated probability.
--- starter
import numpy as np


def fm_naive(X, w0, w, V):
    X = np.asarray(X, dtype=float)
    out = w0 + X @ w
    n = X.shape[1]
    for i in range(n):
        for j in range(i + 1, n):
            out = out + (V[i] @ V[j]) * X[:, i] * X[:, j]
    return out


def fm_fast(X, w0, w, V):
    X = np.asarray(X, dtype=float)
    return w0 + X @ w


def recalibrate(q, rate):
    return q
--- solution
import numpy as np


def fm_naive(X, w0, w, V):
    X = np.asarray(X, dtype=float)
    out = w0 + X @ w
    n = X.shape[1]
    for i in range(n):
        for j in range(i + 1, n):
            out = out + (V[i] @ V[j]) * X[:, i] * X[:, j]
    return out


def fm_fast(X, w0, w, V):
    X = np.asarray(X, dtype=float)
    V = np.asarray(V, dtype=float)
    linear = w0 + X @ w
    pairwise = 0.5 * np.sum((X @ V) ** 2 - (X ** 2) @ (V ** 2), axis=1)
    return linear + pairwise


def recalibrate(q, rate):
    q = np.asarray(q, dtype=float)
    return q / (q + (1 - q) / rate)
--- tests
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(6, 9))
w0, w, V = 0.3, rng.normal(size=9), rng.normal(size=(9, 4))
fast = np.asarray(fm_fast(X, w0, w, V))
assert fast.shape == (6,), f"Return one prediction per row; got shape {fast.shape}"
assert np.allclose(fast, fm_naive(X, w0, w, V)), "fm_fast must match the pairwise sum exactly"

sparse = np.zeros((3, 9))
sparse[0, [1, 4]] = 1
sparse[1, [0, 2, 8]] = 1
sparse[2, 5] = 1
assert np.allclose(fm_fast(sparse, w0, w, V), fm_naive(sparse, w0, w, V))
assert abs(fm_fast(sparse, w0, w, V)[0] - (w0 + w[1] + w[4] + V[1] @ V[4])) < 1e-9, "Two active features: their weights plus one interaction"

big_X = rng.normal(size=(50, 3000))
big = np.asarray(fm_fast(big_X, 0.0, np.zeros(3000), rng.normal(size=(3000, 8)) * 0.01))
assert big.shape == (50,)

assert abs(recalibrate(0.5, 0.1) - 0.5 / 5.5) < 1e-12, "q / (q + (1 - q) / rate)"
assert abs(recalibrate(0.2, 1.0) - 0.2) < 1e-12, "Keeping every negative needs no correction"
assert np.allclose(recalibrate(np.array([0.1, 0.9]), 0.25), [0.1 / (0.1 + 3.6), 0.9 / (0.9 + 0.4)])
--- hint
`X @ V` gives, for each sample, the sums Σ v_{i,f} x_i for every factor f. Square them, subtract `(X ** 2) @ (V ** 2)`, sum over factors and halve.
:::

:::quiz
Q: Why can't a plain logistic regression capture "users in Paris like restaurants in Paris" without extra help?
+ It adds feature effects, so it needs an explicit cross feature
- Logistic regression can't use categorical features, so neither of the cities can be an input
- Cities are too rare to learn from
- It only works for numeric targets
E: Feature crosses, factorisation machines and deep models are all ways to model interactions.

Q: An FM has 1 million features and embeddings of size 16. How many embedding parameters model all its pairwise interactions?
= 16000000
E: One 16-dimensional vector per feature. Explicit weights for every pair would need about 5 × 10¹¹.

Q: How can a factorisation machine score a pair of features that never appeared together in training?
+ Each feature's embedding is learned from its other pairs
- It assigns every unseen pair a weight of zero until it's been seen
- It looks up the most similar seen pair
- It retrains on the new pair for a few steps before predicting
E: The dot product of the two embeddings gives the new pair its weight. Sharing embeddings across interactions is what lets FMs generalise.

Q: A CTR model was trained with only 10% of negatives kept and predicts 0.2 for an ad. What is the calibrated probability?
= 0.0244 ~ 1%
E: 0.2 / (0.2 + 0.8 / 0.1) = 0.2 / 8.2 ≈ 0.024.

Q: What problem does ESMM address?
+ Purchases are only observed after clicks
- Position bias in the search results it learns from
- Slow inference on GPUs when there are many items
- Missing item IDs in the model's embedding table
E: That's sample selection bias: a conversion model trained on clicks alone doesn't match the impressions it scores. It models P(click and buy) over all impressions as P(click) × P(buy | click).

Q: Why must ad CTR predictions be well calibrated, not just correctly ordered?
+ The probabilities themselves set the ranking and the prices
- Calibration makes training faster, because the loss starts much closer to its minimum
- Users see the predicted probabilities
- Calibrated models need smaller embedding tables
E: Auctions multiply the predicted rate by the bid. For a feed only the order matters; for ads the numbers are used directly.
:::
