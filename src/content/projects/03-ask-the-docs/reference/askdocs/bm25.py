"""Keyword search with BM25, the ranking function behind classic search engines (and Elasticsearch)."""
import math
import re
from collections import Counter, defaultdict

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have having
    he her here hers herself him himself his how i if in into is it its itself just me more most my myself no
    nor not now of off on once only or other our ours ourselves out over own same she should so some such than
    that the their theirs them themselves then there these they this those through to too under until up very
    was we were what when where which while who whom why will with would you your yours yourself yourselves""".split()
)


def tokenize(text):
    """Lower-case alphanumeric words, without stopwords."""
    return [w for w in re.findall(r'[a-z0-9]+', text.lower()) if w not in STOPWORDS]


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        counts = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(c.values()) for c in counts]
        self.n_docs = len(counts)
        self.avgdl = sum(self.lengths) / max(1, self.n_docs)
        self.postings = defaultdict(list)  # term → [(doc index, term frequency)]
        for i, c in enumerate(counts):
            for term, f in c.items():
                self.postings[term].append((i, f))
        self.idf = {t: math.log((self.n_docs - len(p) + 0.5) / (len(p) + 0.5) + 1.0) for t, p in self.postings.items()}

    def search(self, query, k=5):
        """[(doc index, score)] for the k best documents with a positive score (ties: lower index first)."""
        scores = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):  # each distinct query term once
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, f in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                scores[i] += idf * f * (self.k1 + 1) / (f + norm)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
