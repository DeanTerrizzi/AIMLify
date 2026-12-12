---
id: evaluate
title: Measure it honestly
file: askdocs/evaluate.py
xp: 60
minutes: 40
---
--- prompt
"It seems to work" isn't evidence. Teams that build good RAG systems start from a **labelled evaluation set**: questions paired with the documents that answer them. Then every change (chunk size, a new embedder, hybrid on or off) becomes a measured experiment instead of a vibe. Yours is `data/questions.jsonl`, 145 questions written for the 116 lessons in `data/lessons/`. Each has the `lessons` that answer it and a `style`:

- **direct** questions use the lessons' own words ("What is training-serving skew?");
- **paraphrase** questions use everyday words ("My model was great at launch but got worse months later. Why?").

There are also 14 **off-topic** questions (`answerable: false`) that the system should refuse to answer. You'll use those in the next step.

Write the metrics:

1. **`first_relevant_rank(retrieved, relevant)`**: the 1-based position of the first retrieved item that's in the `relevant` set, or `None`.
2. **`hit_rate_at_k(ranks, k)`**: the share of questions whose first relevant result is in the top `k`. For RAG this matters most: if the right chunk isn't among the ones you hand the LLM, the answer can't be grounded.
3. **`mean_reciprocal_rank(ranks)`**: the average of $1/\text{rank}$, counting 0 when nothing relevant came back. It rewards putting the right chunk *first*.
4. **`evaluate(search, questions, chunks, k=10)`**: for every **answerable** question, call `search(question, k)`, map each result's chunk to its `lesson_id`, and find the rank of the first chunk from one of the question's lessons. Return `(metrics, details)`:
   - `metrics` has `hit@1`, `hit@3`, `hit@5`, `hit@10` and `mrr`;
   - `details` holds per-question dicts with `id`, `question`, `expected` (its lessons), `rank`, and `retrieved` (the lesson ids, in order).

Keep the details: the questions you *miss* are where all the learning is.

An evaluation set belongs to the corpus it was labelled on. AIMLify has grown well past these 116 lessons, and many newer lessons cover the same ideas. If they were added here, a retriever that found one of them would be scored as a miss. That's why the corpus stays fixed. Real teams version their evaluation sets together with their documents for the same reason, and re-label when the documents change.

--- starter
"""Measure retrieval honestly: did the right lesson come back, and how high up?"""


def first_relevant_rank(retrieved, relevant):
    """1-based rank of the first item in `retrieved` that is in `relevant`, or None."""
    # TODO
    raise NotImplementedError('first_relevant_rank')


def hit_rate_at_k(ranks, k):
    """Fraction of questions whose first relevant result is in the top k (None means not found)."""
    # TODO
    raise NotImplementedError('hit_rate_at_k')


def mean_reciprocal_rank(ranks):
    """Average of 1 / rank of the first relevant result (0 when it wasn't found)."""
    # TODO
    raise NotImplementedError('mean_reciprocal_rank')


def evaluate(search, questions, chunks, k=10):
    """Run `search(question, k)` for every answerable question. Returns (metrics, details): metrics has
    'hit@1', 'hit@3', 'hit@5', 'hit@10' and 'mrr'; details has one dict per question with 'id', 'question',
    'expected' (its lessons), 'rank' and 'retrieved' (the lesson ids of the results, in order)."""
    # TODO
    raise NotImplementedError('evaluate')

--- hint
`first_relevant_rank` is `enumerate(retrieved, start=1)` with an early `return rank`. Both averages should return `0.0` for an empty list rather than dividing by zero.

--- hint
In `evaluate`, skip questions where `q.get('answerable', True)` is false. For the others, `retrieved = [chunks[i].lesson_id for i, _ in search(q['question'], k)]` and `rank = first_relevant_rank(retrieved, set(q['lessons']))`. Build the metrics from the list of ranks at the end.

--- tests
import math

from askdocs.chunking import Chunk
from askdocs.evaluate import evaluate, first_relevant_rank, hit_rate_at_k, mean_reciprocal_rank


def test_first_relevant_rank():
    assert first_relevant_rank(['a', 'b', 'c'], {'c', 'x'}) == 3
    assert first_relevant_rank(['a', 'b'], {'z'}) is None
    assert first_relevant_rank([], {'a'}) is None


def test_hit_rate_and_mrr():
    ranks = [1, 3, None, 2]
    assert hit_rate_at_k(ranks, 1) == 0.25 and hit_rate_at_k(ranks, 3) == 0.75 and hit_rate_at_k(ranks, 10) == 0.75
    assert math.isclose(mean_reciprocal_rank(ranks), (1 + 1 / 3 + 0 + 1 / 2) / 4)
    assert hit_rate_at_k([], 5) == 0.0 and mean_reciprocal_rank([]) == 0.0


def test_evaluate_with_a_pretend_retriever():
    chunks = [Chunk(f'{name}#0', name, name, '', name) for name in ['a', 'b', 'c', 'd']]
    results = {'q1': [(2, 1.0), (0, 0.5)], 'q2': [(1, 1.0)], 'q3': []}
    asked = []

    def search(question, k):
        asked.append(k)
        return results[question][:k]

    questions = [
        {'id': '1', 'question': 'q1', 'lessons': ['a'], 'answerable': True},
        {'id': '2', 'question': 'q2', 'lessons': ['b', 'c'], 'answerable': True},
        {'id': '3', 'question': 'q3', 'lessons': ['d'], 'answerable': True},
        {'id': '4', 'question': 'q4', 'lessons': [], 'answerable': False},
    ]
    metrics, details = evaluate(search, questions, chunks, k=7)
    assert asked == [7, 7, 7], 'unanswerable questions are skipped, and k is passed through'
    assert [d['rank'] for d in details] == [2, 1, None]
    assert details[0]['retrieved'] == ['c', 'a'] and details[0]['expected'] == ['a'] and details[0]['id'] == '1'
    assert math.isclose(metrics['hit@1'], 1 / 3) and math.isclose(metrics['hit@3'], 2 / 3)
    assert math.isclose(metrics['mrr'], 0.5) and set(metrics) == {'hit@1', 'hit@3', 'hit@5', 'hit@10', 'mrr'}
