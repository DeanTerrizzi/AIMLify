"""Dense retrieval: embed texts as vectors and search by cosine similarity.

The embedding here is latent semantic analysis (TF-IDF compressed with an SVD), which runs anywhere with
NumPy. A neural embedding model plugs into the same DenseIndex: anything with an embed(texts) method works.
"""
import math
from collections import Counter

import numpy as np

from .bm25 import tokenize
from .linalg import randomized_svd


class TfidfEmbedder:
    def __init__(self, dim=128, min_df=2, max_features=6000, seed=0):
        self.dim, self.min_df, self.max_features, self.seed = dim, min_df, max_features, seed

    def fit(self, texts):
        """Learn the vocabulary, IDF weights and an SVD projection from `texts`. Returns self."""
        tokenized = [tokenize(t) for t in texts]
        df = Counter()
        for tokens in tokenized:
            df.update(set(tokens))
        frequent = [t for t, n in df.items() if n >= self.min_df]
        terms = sorted(sorted(frequent, key=lambda t: (-df[t], t))[: self.max_features])
        self.vocab = {t: j for j, t in enumerate(terms)}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in terms])
        X = self._tfidf(tokenized)
        k = min(self.dim, X.shape[0] - 1, X.shape[1] - 1)
        _, _, Vt = randomized_svd(X, k, seed=self.seed)
        self.components = Vt.T  # (vocabulary, k)
        return self

    def tfidf(self, texts):
        return self._tfidf([tokenize(t) for t in texts])

    def _tfidf(self, tokenized):
        """Rows of sublinear TF-IDF ((1 + ln count) × idf), each scaled to unit length."""
        X = np.zeros((len(tokenized), len(self.vocab)))
        for r, tokens in enumerate(tokenized):
            for term, count in Counter(tokens).items():
                j = self.vocab.get(term)
                if j is not None:
                    X[r, j] = (1.0 + math.log(count)) * self.idf[j]
        return _unit_rows(X)

    def embed(self, texts):
        """Unit-length vectors in the SVD space; a text with no known words gets the zero vector."""
        return _unit_rows(self.tfidf(texts) @ self.components)


def _unit_rows(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norms == 0, 1.0, norms)


class DenseIndex:
    def __init__(self, embedder, documents):
        self.embedder = embedder
        self.vectors = embedder.embed(documents)

    def search(self, query, k=5):
        """[(doc index, cosine similarity)] for the k most similar documents (ties: lower index first)."""
        q = self.embedder.embed([query])[0]
        if not q.any():
            return []
        sims = self.vectors @ q
        order = np.argsort(-sims, kind='stable')[:k]
        return [(int(i), float(sims[i])) for i in order]
