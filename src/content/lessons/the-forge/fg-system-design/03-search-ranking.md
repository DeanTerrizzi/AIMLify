---
id: search-ranking
title: Designing Search and Ranking
summary: Query understanding, retrieval, learning to rank (pointwise, pairwise, listwise), click data and position bias, and the NDCG metric.
minutes: 22
xp: 100
tags: search, ranking, learning to rank, ndcg, system design
---

Search looks like recommendation with a query attached, but the query changes everything: relevance to what the user typed comes first, and mistakes are obvious. Search ranking powers web search, e-commerce, app stores, internal document search and the retrieval step of RAG systems.

## The pipeline

1. **Query understanding**: spelling correction, tokenisation, synonyms and query expansion, intent classification ("buy" versus "learn"), entity recognition.
2. **Retrieval**: fetch thousands of candidates fast with an inverted index (BM25), dense embeddings, or both.
3. **Ranking**: score candidates with a learned model using rich features.
4. **Re-ranking and presentation**: diversity, de-duplication, freshness, business rules, snippets.

## Learning to rank

The ranking model learns from (query, document, relevance) examples. Three families of loss:

| Approach | Learns from | Example |
|---|---|---|
| **Pointwise** | Each document's relevance on its own (regression or classification) | Predict a relevance grade |
| **Pairwise** | Which of two documents should rank higher | RankNet; gradient-boosted trees with pairwise losses |
| **Listwise** | The quality of the whole ranked list | LambdaMART, ListNet |

LambdaMART (gradient-boosted trees with list-aware gradients) was the industry workhorse for years. Neural rankers, including **cross-encoders** that read the query and document together, are now common for re-ranking the top results.

**Features**: query–document match (BM25 score, embedding similarity, term overlap in the title), document quality (popularity, freshness, authority), personalisation (history, location) and context (device, time).

## Labels: judgements and clicks

- **Human relevance judgements** (graded 0–3, say) are clean but expensive.
- **Clicks** are plentiful but biased: users click top results because they're on top (**position bias**), and they can't click what they never saw. Corrections include randomising the top results slightly, click models that estimate how likely each position is to be examined, and inverse-propensity weighting.

## NDCG: the standard ranking metric

Discounted cumulative gain rewards relevant results more when they appear higher:

$$\text{DCG@}k = \sum_{i=1}^{k} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}.$$

Divide by the DCG of the ideal ordering to get **NDCG@k** between 0 and 1, so queries with different numbers of relevant documents can be averaged fairly. MRR (the reciprocal rank of the first relevant result) suits navigational queries with one right answer.

:::exercise
id: rank-ndcg
title: NDCG@k
--- prompt
Write `dcg_at_k(rels, k)` for a list of relevance grades in ranked order, using gains $2^{rel} - 1$ and discounts $\log_2(i + 1)$ for positions $i = 1, 2, \dots$; and `ndcg_at_k(rels, k)` dividing by the DCG of the same grades sorted from best to worst. Return 0.0 when the ideal DCG is 0.
--- starter
import numpy as np

def dcg_at_k(rels, k):
    return 0.0

def ndcg_at_k(rels, k):
    return 0.0
--- solution
import numpy as np

def dcg_at_k(rels, k):
    r = np.asarray(rels, dtype=float)[:k]
    if r.size == 0:
        return 0.0
    return float(np.sum((2 ** r - 1) / np.log2(np.arange(2, r.size + 2))))

def ndcg_at_k(rels, k):
    ideal = dcg_at_k(sorted(rels, reverse=True), k)
    return dcg_at_k(rels, k) / ideal if ideal > 0 else 0.0
--- tests
import numpy as np
assert abs(dcg_at_k([3, 2, 3, 0, 1, 2], 6) - (7 + 3 / np.log2(3) + 7 / 2 + 0 + 1 / np.log2(6) + 3 / np.log2(7))) < 1e-9, "Check gains (2^rel − 1) and discounts log2(i + 1)"
assert ndcg_at_k([3, 2, 1], 3) == 1.0, "An ideally ordered list has NDCG 1"
assert ndcg_at_k([0, 0, 0], 3) == 0.0, "No relevant results: NDCG is 0"
assert ndcg_at_k([1, 3], 2) < ndcg_at_k([3, 1], 2), "The best result ranked second scores lower"
assert abs(ndcg_at_k([0, 3, 0, 0], 1)) < 1e-12, "At k = 1 only the first result counts"
--- hint
Positions i = 1..k have discount log2(i + 1), i.e. `np.log2(np.arange(2, k + 2))`. The ideal DCG uses the grades sorted in descending order.
:::

:::quiz
Q: A user clicks the second result far less than the first, even when both are relevant. What is this called?
+ Position bias
- Popularity bias
- Selection of the wrong metric
E: Users examine and click top positions more, regardless of relevance.

Q: Relevance grades in ranked order are [0, 3]. What is DCG@2? (gain 2^rel − 1, discount log2(i + 1))
= 7/log2(3)
E: Position 1 contributes 0; position 2 contributes (2³ − 1)/log₂3 = 7/1.585 ≈ 4.42.

Q: Which approach optimises the quality of the whole ranked list?
- Pointwise
- Pairwise
+ Listwise
E: Listwise methods like LambdaMART target list metrics such as NDCG.

Q: Why are cross-encoders usually used only for re-ranking the top results?
+ They're too slow for thousands of documents
- They can't be trained on more than a few documents
- They only work for short queries and short documents
E: They read the query and each document together, which is accurate but costly. Cheap retrieval narrows the candidates; the expensive model polishes the top.
:::
