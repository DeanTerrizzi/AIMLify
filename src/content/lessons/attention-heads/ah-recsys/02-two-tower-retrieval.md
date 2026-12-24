---
id: two-tower-retrieval
title: Two-Tower Retrieval
summary: Finding a few hundred good candidates among millions of items in milliseconds. User and item towers, training as extreme classification with in-batch negatives, the popularity bias that sampling creates and the logQ correction, hard negatives, features and freshness, serving with nearest-neighbour search, sequential recommenders and generative retrieval.
minutes: 26
xp: 95
tags: recommender-systems, retrieval, two-tower, negative-sampling, embeddings, sequential-recommendation
added: 0.5.0
---

A large recommender works like a funnel. **Retrieval** (or candidate generation) cuts millions of items down to a few hundred, a **ranking** model scores those carefully, and a final pass arranges the list. Retrieval must be fast, about 10 milliseconds over the whole catalogue, and it is judged mainly on *recall*: an item it misses can never be recommended, however good the ranking model is. The workhorse for this stage is the **two-tower model**.

## Two towers, one dot product

A two-tower model has two neural networks:

- The **user tower** turns everything known about the user and the moment into a vector $\mathbf{u}$: their ID, their recent history, and context such as time of day, device and location.
- The **item tower** turns an item's ID and content (title, category, image or text embeddings, price) into a vector $\mathbf{v}$ of the same size.

The score is the dot product, $s(u, i) = \mathbf{u}^\top \mathbf{v}_i$, often of normalised vectors divided by a temperature. Matrix factorisation is the special case where each tower is nothing but an ID lookup.

The dot product is a deliberate restriction. The towers never see each other's inputs, so the model can't learn fine interactions such as "this user likes this brand only when it is on sale". In exchange, **item vectors can be computed ahead of time** and stored in an approximate nearest-neighbour index (see the vector search lesson). At request time, the system runs the user tower once and looks up the closest items: millisecond retrieval over millions of items. Richer interactions are left to the ranking model.

## Training: extreme classification

Training treats each logged interaction as a classification problem: given this user, which of the millions of items did they pick? The softmax over the whole catalogue would be

$$P(i \mid u) = \frac{e^{s(u, i)}}{\sum_{j} e^{s(u, j)}}$$

Summing over millions of items for every example is far too expensive, so the denominator is approximated with a sample of **negatives**.

### In-batch negatives and the logQ correction

The cheapest negatives are already at hand. In a batch of $B$ (user, item) pairs, each user's positive item serves as a negative for the other $B - 1$ users. This is the same trick used for sentence embeddings and CLIP, and it costs only one $B \times B$ matrix of dot products.

But in-batch negatives are not a uniform sample of the catalogue. An item appears in batches in proportion to its **popularity**, so popular items are used as negatives far more often than rare ones. The model learns to push popular items down, and its scores no longer estimate the full softmax.

The **logQ correction** (from a 2019 YouTube paper) fixes this. If $Q_j$ is the probability that item $j$ appears in a batch, subtract its log from that item's logit before the softmax:

$$s^{c}(u, j) = s(u, j) - \log Q_j$$

Since $\log Q_j$ is negative, this raises every logit, but rare items' far more than popular ones'. A rare item therefore gets a bigger push down on the few occasions it appears as a negative, and a popular item a smaller push on each of its many appearances. Over many batches, every item is pushed down in proportion to its score alone, as in the full softmax. $Q_j$ is estimated by counting how often each item appears in the training stream. In practice, the correction measurably improves recall.

### Hard negatives

Random and in-batch negatives are mostly easy: a horror film is obviously wrong for a toddler's account. To learn finer distinctions, add **hard negatives**:

- items that were shown to the user but not clicked;
- items the current model ranks highly but the user didn't choose.

Hard negatives carry a risk of **false negatives**: an item shown but not clicked might simply have been missed. Many systems mix negative types, for example in-batch negatives plus a set of uniformly sampled items that gives rare items a voice.

## Features, scale and freshness

- **IDs memorise, content generalises.** ID embeddings capture idiosyncratic patterns for popular items. Content features let the item tower embed a **new item** before anyone has interacted with it, which is essential for fresh content such as news or new uploads.
- **Embedding tables dominate.** With hundreds of millions of users and items, ID embedding tables hold billions of parameters. Hashing many IDs into a fixed number of rows bounds the size, at the cost of collisions.
- **Users change by the minute.** Computing the user vector at request time from recent actions makes recommendations respond immediately to what someone just did.
- **Indexes must be refreshed** as items arrive, change and disappear, and the item tower must be rerun when it is retrained.
- **Several sources.** Production systems merge candidates from several retrievers (two-tower, item-to-item, followed creators, trending) before ranking.

## Sequential recommenders

A user's history is a *sequence*, and its order matters: what someone watched five minutes ago says more about what they want now than what they watched last year. **Sequential recommenders** predict the next item from the sequence of recent ones:

- GRU4Rec (2016) used a recurrent network over a session.
- SASRec (2018) applied causal self-attention, exactly like a small language model over item IDs.
- BERT4Rec (2019) used bidirectional masked-item training.

In large systems, transformer user towers that read long behaviour sequences have become standard.

### Generative retrieval

A newer idea treats retrieval as generation. Each item gets a **semantic ID**: a short tuple of codes, made by quantising its content embedding in stages, so that similar items share prefixes. A sequence model then *generates* the semantic ID of the next item token by token, as a language model generates words, instead of searching an index. Early results are promising, especially for new items, and it connects recommenders to the LLM toolkit.

## Evaluating retrieval

Evaluate retrieval with **recall@K**: hold out each user's later interactions (split by time), retrieve the top K candidates, and count how many of the held-out items were found. K should match the number of candidates passed to ranking, typically a few hundred. Ranking quality at the very top is a job for later stages and is measured differently (see the evaluation lesson).

:::exercise
id: two-tower-logq
title: In-batch softmax with the logQ correction
--- prompt
Write `in_batch_loss(U, V, log_q=None, temperature=1.0)`.

- `U` and `V` have shape `(B, d)`: row `i` holds the user vector and the positive item vector of the `i`-th pair.
- The logits are `U @ V.T / temperature`: row `i` scores user `i` against every item in the batch, and the correct answer for row `i` is column `i`.
- If `log_q` is given (shape `(B,)`, the log sampling probability of each item in the batch), subtract `log_q[j]` from every logit in column `j`.
- Return the mean cross-entropy over the rows. It must stay finite for very small temperatures.
--- starter
import numpy as np


def in_batch_loss(U, V, log_q=None, temperature=1.0):
    logits = np.asarray(U) @ np.asarray(V).T / temperature
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(np.diag(probs))))
--- solution
import numpy as np


def in_batch_loss(U, V, log_q=None, temperature=1.0):
    logits = np.asarray(U, dtype=float) @ np.asarray(V, dtype=float).T / temperature
    if log_q is not None:
        logits = logits - np.asarray(log_q, dtype=float)[None, :]
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-np.mean(np.diag(log_probs)))
--- tests
import numpy as np
from scipy.special import log_softmax

rng = np.random.default_rng(0)
U, V = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
expected = -np.mean(np.diag(log_softmax(U @ V.T, axis=1)))
assert abs(in_batch_loss(U, V) - expected) < 1e-9, "Without a correction this is the mean cross-entropy of the diagonal"

log_q = np.log(np.array([0.5, 0.2, 0.1, 0.1, 0.1]))
expected_c = -np.mean(np.diag(log_softmax(U @ V.T - log_q[None, :], axis=1)))
assert abs(in_batch_loss(U, V, log_q) - expected_c) < 1e-9, "Subtract log_q[j] from every logit in column j"

same = np.full(5, np.log(0.2))
assert abs(in_batch_loss(U, V, same) - in_batch_loss(U, V)) < 1e-9, "A correction that is equal for every item changes nothing"

tiny = in_batch_loss(U, V, log_q, temperature=1e-4)
assert np.isfinite(tiny), "Subtract each row's maximum before exponentiating so tiny temperatures don't overflow"
ref = -np.mean(np.diag(log_softmax(U @ V.T / 1e-4 - log_q[None, :], axis=1)))
assert abs(tiny - ref) < 1e-6 * max(1.0, abs(ref))
--- hint
Build the logits, subtract `log_q` as a row vector so it applies to columns, then compute a stable log-softmax per row: subtract the row maximum, then subtract the log of the summed exponentials. The loss is minus the mean of the diagonal.
:::

:::quiz
Q: Why does a two-tower model score with a dot product rather than a deep network over both inputs together?
+ So that item vectors can be computed ahead and searched fast
- Dot products are more accurate than deep networks, because there's nothing in them to overfit
- Deep networks can't take user features as input
- It avoids the need for any training
E: Fine-grained user–item interactions are left to the ranking stage, which scores only a few hundred candidates.

Q: In a batch of 4,096 user–item pairs with in-batch negatives, how many negatives does each user get?
= 4095
E: Every other positive item in the batch serves as a negative.

Q: What bias do in-batch negatives introduce?
+ Popular items appear as negatives more often, so the model learns to push them down too hard
- Rare items are recommended too often because they are never negatives
- Users with long histories are ignored
- The model can only learn from the first item in each batch
E: The logQ correction compensates by adjusting each item's logit by its log sampling probability.

Q: An item makes up 2% of all training interactions. By how much does the logQ correction raise its logit when it appears in a batch? Use the natural log.
= 3.91 ~ 1%
E: Subtracting log(0.02) ≈ −3.91 adds 3.91. Rarer items get larger additions, which balances how much more often popular items turn up as negatives.

Q: How can a two-tower model recommend a video uploaded a minute ago?
+ Its item tower only needs the video's content
- It waits until the video has a thousand views to learn from
- It assigns the video the average embedding of all videos
- It can't: such models need old items
E: The title, thumbnail and category are enough to embed it. Content features are what let the item tower handle cold-start items.

Q: What does SASRec do?
+ It predicts the next item from a user's past ones
- It clusters users with k-means, then recommends by group
- It factorises the rating matrix with alternating least squares
- It ranks items by their popularity within each session
E: It applies causal self-attention over the sequence. It is essentially a small language model whose tokens are item IDs.
:::
