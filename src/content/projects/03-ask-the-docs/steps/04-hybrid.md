---
id: hybrid
title: Hybrid retrieval
file: askdocs/hybrid.py
xp: 50
minutes: 30
---
--- prompt
Keyword and dense retrieval fail in *different* ways. BM25 nails exact terms, names and error codes but misses paraphrases; dense search catches paraphrases but can drift to a vaguely related topic. **Hybrid retrieval** runs both and merges the results, and it's a common default in production RAG systems.

The merge is harder than it sounds: a BM25 score of 12.7 and a cosine of 0.43 are on different scales, so you can't just add them. **Reciprocal rank fusion (RRF)** ignores the scores and uses only *ranks*:

$$\text{RRF}(d) = \sum_{\text{rankings } r} \frac{1}{k + \text{rank}_r(d)}$$

Ranks start at 1, and a document missing from a ranking gets nothing from it. With the usual $k = 60$, a document that's decently placed in **both** lists beats one that tops a single list. That's exactly the agreement you want to reward. (Smaller $k$ lets top ranks dominate more.)

1. **`reciprocal_rank_fusion(rankings, k=60)`** takes lists of document ids and returns `[(doc, fused score)]`, best first, ties to the lower id.
2. **`HybridRetriever(keyword, dense, depth=50, k_rrf=60)`**: `search(query, k)` asks each retriever for its top `depth` results, keeps only the document ids, fuses them, and returns the top `k`.

Why fetch `depth` = 50 instead of `k`? A chunk ranked 8th by both retrievers is a strong hit after fusion, but it would never be seen if each retriever only returned 5.

--- starter
"""Hybrid retrieval: fuse keyword and dense rankings with reciprocal rank fusion (RRF)."""


def reciprocal_rank_fusion(rankings, k=60):
    """Fuse ranked lists of document ids. Each list gives a document 1 / (k + rank), with ranks from 1.
    Returns [(doc, fused score)] best first (ties: lower doc id first)."""
    # TODO
    raise NotImplementedError('reciprocal_rank_fusion')


class HybridRetriever:
    def __init__(self, keyword, dense, depth=50, k_rrf=60):
        self.keyword, self.dense, self.depth, self.k_rrf = keyword, dense, depth, k_rrf

    def search(self, query, k=5):
        """[(doc index, fused score)] for the k best documents across both retrievers."""
        # TODO
        raise NotImplementedError('HybridRetriever.search')

--- hint
Accumulate into a dict: for each ranking, `for rank, doc in enumerate(ranking, start=1): scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)`. Then sort with the key `(-score, doc)`.

--- hint
In `search`: `keyword = [i for i, _ in self.keyword.search(query, self.depth)]`, the same for `dense`, then return `reciprocal_rank_fusion([keyword, dense], self.k_rrf)[:k]`.

--- tests
import math

from askdocs.hybrid import HybridRetriever, reciprocal_rank_fusion


class Fixed:
    """A pretend retriever that always returns the same ranking."""

    def __init__(self, ranking):
        self.ranking = ranking
        self.asked = None

    def search(self, query, k):
        self.asked = k
        return [(d, 1.0) for d in self.ranking[:k]]


def test_rrf_formula():
    fused = dict(reciprocal_rank_fusion([[3, 1, 2], [1, 3]], k=60))
    assert math.isclose(fused[1], 1 / 62 + 1 / 61) and math.isclose(fused[3], 1 / 61 + 1 / 62) and math.isclose(fused[2], 1 / 63)


def test_rrf_order_and_ties():
    assert [d for d, _ in reciprocal_rank_fusion([[3, 1, 2], [1, 3]])] == [1, 3, 2], 'ties go to the lower id'
    assert reciprocal_rank_fusion([]) == []


def test_agreement_beats_a_single_first_place():
    order = [d for d, _ in reciprocal_rank_fusion([['a', 'b', 'c'], ['d', 'e', 'c']])]
    assert order[0] == 'c', 'third in both lists beats first in one'


def test_hybrid_fuses_and_limits():
    hybrid = HybridRetriever(Fixed([0, 1, 2, 3]), Fixed([2, 4, 0]), depth=10)
    assert [d for d, _ in hybrid.search('anything', k=3)] == [0, 2, 1]


def test_hybrid_asks_each_retriever_for_depth_results():
    keyword, dense = Fixed(list(range(100))), Fixed([99])
    hybrid = HybridRetriever(keyword, dense, depth=5)
    docs = [d for d, _ in hybrid.search('anything', k=10)]
    assert keyword.asked == 5 and dense.asked == 5
    assert docs == [0, 99, 1, 2, 3, 4] and 50 not in docs
