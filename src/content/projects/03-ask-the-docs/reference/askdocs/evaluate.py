"""Measure retrieval honestly: did the right lesson come back, and how high up?"""


def first_relevant_rank(retrieved, relevant):
    """1-based rank of the first item in `retrieved` that is in `relevant`, or None."""
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return rank
    return None


def hit_rate_at_k(ranks, k):
    """Fraction of questions whose first relevant result is in the top k (None means not found)."""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mean_reciprocal_rank(ranks):
    """Average of 1 / rank of the first relevant result (0 when it wasn't found)."""
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks) if ranks else 0.0


def evaluate(search, questions, chunks, k=10):
    """Run `search(question, k)` for every answerable question. Returns (metrics, details): metrics has
    'hit@1', 'hit@3', 'hit@5', 'hit@10' and 'mrr'; details has one dict per question with 'id', 'question',
    'expected' (its lessons), 'rank' and 'retrieved' (the lesson ids of the results, in order)."""
    details = []
    for q in questions:
        if not q.get('answerable', True):
            continue
        retrieved = [chunks[i].lesson_id for i, _ in search(q['question'], k)]
        rank = first_relevant_rank(retrieved, set(q['lessons']))
        details.append({'id': q['id'], 'question': q['question'], 'expected': q['lessons'], 'rank': rank, 'retrieved': retrieved})
    ranks = [d['rank'] for d in details]
    metrics = {f'hit@{n}': hit_rate_at_k(ranks, n) for n in (1, 3, 5, 10)}
    metrics['mrr'] = mean_reciprocal_rank(ranks)
    return metrics, details
