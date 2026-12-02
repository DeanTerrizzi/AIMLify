"""Hybrid retrieval: fuse keyword and dense rankings with reciprocal rank fusion (RRF)."""


def reciprocal_rank_fusion(rankings, k=60):
    """Fuse ranked lists of document ids. Each list gives a document 1 / (k + rank), with ranks from 1.
    Returns [(doc, fused score)] best first (ties: lower doc id first)."""
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    def __init__(self, keyword, dense, depth=50, k_rrf=60):
        self.keyword, self.dense, self.depth, self.k_rrf = keyword, dense, depth, k_rrf

    def search(self, query, k=5):
        """[(doc index, fused score)] for the k best documents across both retrievers."""
        keyword = [i for i, _ in self.keyword.search(query, self.depth)]
        dense = [i for i, _ in self.dense.search(query, self.depth)]
        return reciprocal_rank_fusion([keyword, dense], self.k_rrf)[:k]
