"""Answer questions with sentences quoted from the retrieved chunks, cite them, and admit when we don't know."""
import re

from .bm25 import tokenize


def split_sentences(text):
    """Sentences of at least four words (shorter fragments are rarely useful answers)."""
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if len(p.split()) >= 4]


def coverage(question, text, idf):
    """IDF-weighted share of the question's distinct words that appear in `text`. Words the corpus has
    never seen count as the rarest of all, so off-topic questions score low."""
    words = list(dict.fromkeys(tokenize(question)))
    if not words:
        return 0.0
    rare = max(idf.values()) + 1.0 if idf else 1.0
    present = set(tokenize(text))
    total = sum(idf.get(w, rare) for w in words)
    return sum(idf.get(w, rare) for w in words if w in present) / total


def answer(question, retriever, chunks, idf, k=3, max_sentences=2, min_coverage=0.4):
    """{'answer', 'sources', 'abstained'}: the best-matching sentences from the top k chunks, in reading
    order, with one source per chunk used. Abstains when the retrieved chunks, together, cover too little
    of the question."""
    hits = retriever.search(question, k)
    context = ' '.join(chunks[i].search_text for i, _ in hits)
    if not hits or coverage(question, context, idf) < min_coverage:
        return {'answer': None, 'sources': [], 'abstained': True}
    words = set(tokenize(question))
    candidates = []
    for rank, (i, _) in enumerate(hits):
        for pos, sentence in enumerate(split_sentences(chunks[i].text)):
            score = sum(idf.get(w, 0.0) for w in words & set(tokenize(sentence)))
            if score > 0:
                candidates.append((score, rank, pos, i, sentence))
    best = sorted(candidates, key=lambda c: (-c[0], c[1], c[2]))[:max_sentences]
    if not best:
        return {'answer': None, 'sources': [], 'abstained': True}
    best.sort(key=lambda c: (c[1], c[2]))  # reading order
    sources = []
    for _, _, _, i, _ in best:
        source = {'lesson_id': chunks[i].lesson_id, 'title': chunks[i].title, 'heading': chunks[i].heading}
        if source not in sources:
            sources.append(source)
    return {'answer': ' '.join(c[4] for c in best), 'sources': sources, 'abstained': False}
