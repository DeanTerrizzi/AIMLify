---
id: dense
title: Semantic search with vectors
file: askdocs/dense.py
xp: 70
minutes: 60
---
--- prompt
BM25 only matches words that literally appear. Ask "How do I make a big language model fit on a smaller graphics card?" and it never finds a lesson that talks about *quantisation* and *GPU memory*. **Dense retrieval** turns every text into a vector so that texts *about* the same thing end up close together, even when they share few words.

Production systems use a neural embedding model. You'll build the classic version that runs anywhere: **latent semantic analysis (LSA)**. It's TF-IDF vectors compressed with an SVD, which groups words that keep showing up together ("quantisation", "int8", "memory") into shared directions. The search code you write doesn't care which embedder it uses: swap in a neural model later and nothing else changes.

**`TfidfEmbedder.fit(texts)`** learns:
1. the **vocabulary**: words appearing in at least `min_df` documents, keeping the `max_features` most frequent (ties broken alphabetically), stored as `self.vocab`, a dict from word to column, **sorted alphabetically**;
2. **`self.idf`**: an array with $\ln\frac{1+N}{1+n_t} + 1$ per vocabulary word (the smoothed IDF scikit-learn uses);
3. **`self.components`**: run the given `randomized_svd(X, k, seed=self.seed)` on the TF-IDF matrix of the training texts, with `k = min(dim, rows - 1, columns - 1)`, and keep `Vt.T`, a `(vocabulary, k)` projection.

**`_tfidf(tokenized)`**: one row per text, with weight $(1 + \ln \text{count}) \cdot \mathrm{idf}$ for each known word. This is *sublinear* term frequency: a word used 10 times isn't 10× as important. Then scale each row to unit length. Unknown words are ignored, and a text with none of the known words stays a zero row.

**`embed(texts)`**: `tfidf(texts) @ components`, with each row scaled to unit length again.

**`DenseIndex(embedder, documents)`** embeds every document once. **`search(query, k)`** embeds the query and ranks documents by **cosine similarity**, which for unit vectors is just a dot product. Return `[(doc index, similarity)]`, best first, ties to the lower index. A query with no known words returns `[]`.

--- starter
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
        # TODO: self.vocab (word → column, alphabetical), self.idf (array), self.components ((vocab, k) array)
        raise NotImplementedError('fit')

    def tfidf(self, texts):
        return self._tfidf([tokenize(t) for t in texts])

    def _tfidf(self, tokenized):
        """Rows of sublinear TF-IDF ((1 + ln count) × idf), each scaled to unit length."""
        # TODO
        raise NotImplementedError('_tfidf')

    def embed(self, texts):
        """Unit-length vectors in the SVD space; a text with no known words gets the zero vector."""
        # TODO
        raise NotImplementedError('embed')


class DenseIndex:
    def __init__(self, embedder, documents):
        self.embedder = embedder
        self.vectors = embedder.embed(documents)

    def search(self, query, k=5):
        """[(doc index, cosine similarity)] for the k most similar documents (ties: lower index first)."""
        # TODO
        raise NotImplementedError('DenseIndex.search')

--- hint
Vocabulary: count document frequencies with a `Counter` updated by `set(tokens)` per text. Keep words with `df >= min_df`, take the top `max_features` by `(-df[t], t)`, then sort those alphabetically and number them: `self.vocab = {t: j for j, t in enumerate(terms)}`.

--- hint
A unit-length helper saves repetition: `norms = np.linalg.norm(X, axis=1, keepdims=True)`, then `X / np.where(norms == 0, 1.0, norms)`. Zero rows stay zero instead of turning into NaN. Use it at the end of `_tfidf` and of `embed`.

--- hint
In `search`, `q = self.embedder.embed([query])[0]`, and `return []` if `not q.any()`. Then `sims = self.vectors @ q` and `order = np.argsort(-sims, kind='stable')[:k]`. The stable sort keeps ties in index order. Convert to plain Python numbers: `(int(i), float(sims[i]))`.

--- tests
import math

import numpy as np

from askdocs.dense import DenseIndex, TfidfEmbedder

DOCS = [
    'gradient descent trains neural networks',
    'gradient descent minimises the loss',
    'neural networks use gradient updates',
    'cats and dogs are pets',
    'dogs and cats need walks',
    'pets like cats and dogs',
    'attention helps transformers',
    'transformers use attention heads',
    'attention heads in transformers',
]


def test_vocabulary_and_idf():
    emb = TfidfEmbedder(dim=4).fit(DOCS)
    expected = sorted(['gradient', 'descent', 'neural', 'networks', 'use', 'cats', 'dogs', 'pets', 'attention', 'transformers', 'heads'])
    assert list(emb.vocab) == expected, 'keep words in at least 2 documents, numbered alphabetically'
    assert emb.vocab['attention'] == 0
    assert math.isclose(emb.idf[emb.vocab['gradient']], math.log(10 / 4) + 1)
    assert emb.components.shape == (11, 4)


def test_tfidf_is_sublinear_and_unit_length():
    emb = TfidfEmbedder(dim=4).fit(DOCS)
    X = emb.tfidf(['gradient gradient gradient descent', 'zebra quokka'])
    assert np.isclose(np.linalg.norm(X[0]), 1.0) and not X[1].any()
    g, d = X[0, emb.vocab['gradient']], X[0, emb.vocab['descent']]
    ratio = (1 + math.log(3)) * emb.idf[emb.vocab['gradient']] / emb.idf[emb.vocab['descent']]
    assert math.isclose(g / d, ratio), 'weight = (1 + ln count) × idf'


def test_embeddings_are_unit_vectors_and_reproducible():
    a = TfidfEmbedder(dim=4, seed=0).fit(DOCS).embed(DOCS)
    b = TfidfEmbedder(dim=4, seed=0).fit(DOCS).embed(DOCS)
    assert a.shape == (9, 4) and np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.allclose(a, b)


def test_similar_documents_end_up_close():
    index = DenseIndex(TfidfEmbedder(dim=4).fit(DOCS), DOCS)
    assert {i for i, _ in index.search('cats dogs pets', 3)} == {3, 4, 5}
    assert {i for i, _ in index.search('transformers attention', 3)} == {6, 7, 8}


def test_search_is_sorted_and_handles_unknown_queries():
    index = DenseIndex(TfidfEmbedder(dim=4).fit(DOCS), DOCS)
    hits = index.search('gradient networks', 5)
    sims = [s for _, s in hits]
    assert len(hits) == 5 and sims == sorted(sims, reverse=True) and all(-1.000001 <= s <= 1.000001 for s in sims)
    assert all(isinstance(i, int) and isinstance(s, float) for i, s in hits)
    assert index.search('zebra quokka', 3) == []
