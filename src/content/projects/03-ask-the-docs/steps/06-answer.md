---
id: answer
title: Answers with citations
file: askdocs/answer.py
xp: 70
minutes: 50
---
--- prompt
Retrieval finds the passages; the "generation" half of RAG turns them into an answer. Hooking up an LLM to write fluent answers is an optional extra at the end of this project. Here you'll build the part every RAG system needs whatever writes the prose: **grounded answers with citations, and the discipline to say "I don't know".**

Your answers are *extractive*: they quote the most relevant sentences from the retrieved chunks, so every claim can be traced to its source. Write:

1. **`split_sentences(text)`**: split after `.`, `!` or `?` followed by whitespace (`re.split(r'(?<=[.!?])\s+', text)`), and keep sentences of **at least four words**. Fragments like "Short one." rarely answer anything.
2. **`coverage(question, text, idf)`**: how much of the question the text actually covers. Take the question's distinct tokens and add up their IDF weights; coverage is the share of that weight belonging to tokens that appear in `text`. Words the corpus has **never seen** count as rarer than any known word (the largest IDF + 1). So "Who painted the Mona Lisa?", whose key words aren't in the lessons at all, scores near zero.
3. **`answer(question, retriever, chunks, idf, k=3, max_sentences=2, min_coverage=0.4)`**:
   - Retrieve `k` chunks. If there are none, or their combined `search_text` covers less than `min_coverage` of the question, **abstain**: `{'answer': None, 'sources': [], 'abstained': True}`.
   - Otherwise, score every sentence of every retrieved chunk by the summed IDF of the question tokens it contains. Keep the best `max_sentences` with a positive score; ties go to the higher-ranked chunk, then the earlier sentence.
   - Put them back in **reading order** (chunk rank, then position).
   - Return the joined sentences as `answer`, plus `sources`: one `{'lesson_id', 'title', 'heading'}` per distinct chunk quoted, in order.

Abstaining is a feature. A system that confidently answers off-topic questions with whatever it happened to retrieve is how RAG demos turn into embarrassing screenshots. Your report will measure both ways it can go wrong: answering what it shouldn't, and refusing what it could have answered.

--- starter
"""Answer questions with sentences quoted from the retrieved chunks, cite them, and admit when we don't know."""
import re

from .bm25 import tokenize


def split_sentences(text):
    """Sentences of at least four words (shorter fragments are rarely useful answers)."""
    # TODO
    raise NotImplementedError('split_sentences')


def coverage(question, text, idf):
    """IDF-weighted share of the question's distinct words that appear in `text`. Words the corpus has
    never seen count as the rarest of all, so off-topic questions score low."""
    # TODO
    raise NotImplementedError('coverage')


def answer(question, retriever, chunks, idf, k=3, max_sentences=2, min_coverage=0.4):
    """{'answer', 'sources', 'abstained'}: the best-matching sentences from the top k chunks, in reading
    order, with one source per chunk used. Abstains when the retrieved chunks, together, cover too little
    of the question."""
    # TODO
    raise NotImplementedError('answer')

--- hint
`coverage`: `words = list(dict.fromkeys(tokenize(question)))` (return `0.0` if empty), `rare = max(idf.values()) + 1.0`, `present = set(tokenize(text))`. Then the weighted share is `sum(idf.get(w, rare) for w in words if w in present) / sum(idf.get(w, rare) for w in words)`.

--- hint
In `answer`, build `context = ' '.join(chunks[i].search_text for i, _ in hits)` for the coverage check. Collect candidates as tuples `(score, rank, position, chunk index, sentence)` and sort by `(-score, rank, position)` to pick the best. Then re-sort the chosen few by `(rank, position)` for reading order.

--- hint
Only add a source the first time its chunk is quoted: build the source dict and skip it if it's already in `sources`. If no sentence has a positive score, abstain rather than return an empty answer.

--- tests
from askdocs.answer import answer, coverage, split_sentences
from askdocs.bm25 import BM25
from askdocs.chunking import Chunk, build_chunks, load_lessons

CHUNKS = [
    Chunk('dropout#0', 'dropout', 'Dropout', 'What it does', 'Dropout randomly zeroes activations during training. At test time every unit is kept and the outputs are scaled. This stops units from co-adapting.'),
    Chunk('adam#0', 'adam', 'Adam', 'The update', 'Adam keeps running averages of gradients and squared gradients. It corrects their bias early in training.'),
    Chunk('cnn#0', 'cnn', 'Convolutions', 'Shapes', 'A convolution slides a small filter across the image. Stride and padding control the output size.'),
]
BM = BM25([c.search_text for c in CHUNKS])


def test_split_sentences():
    text = 'First sentence is here. Short one. Is this the third sentence? Yes it really is!'
    assert split_sentences(text) == ['First sentence is here.', 'Is this the third sentence?', 'Yes it really is!']


def test_coverage_is_idf_weighted():
    assert coverage('dropout test time', 'dropout at test time', BM.idf) == 1.0
    assert coverage('Who painted the Mona Lisa?', CHUNKS[0].search_text, BM.idf) == 0.0
    partial = coverage('dropout filter', 'dropout only', BM.idf)
    assert 0.0 < partial < 1.0
    assert coverage('the and of', 'anything', BM.idf) == 0.0


def test_answers_quote_the_right_sentence_and_cite_it():
    a = answer('What does dropout do at test time?', BM, CHUNKS, BM.idf, k=2)
    assert not a['abstained'] and 'At test time every unit is kept' in a['answer']
    assert a['sources'][0] == {'lesson_id': 'dropout', 'title': 'Dropout', 'heading': 'What it does'}


def test_answers_keep_reading_order_and_the_limit():
    a = answer('dropout zeroes activations during training test time units', BM, CHUNKS, BM.idf, k=1, max_sentences=2)
    first, second = 'Dropout randomly zeroes activations during training.', 'At test time every unit is kept and the outputs are scaled.'
    assert a['answer'] == f'{first} {second}' and len(a['sources']) == 1


def test_abstains_when_the_documents_do_not_cover_it():
    for q in ['Who painted the Mona Lisa?', '', 'What is the boiling point of mercury?']:
        assert answer(q, BM, CHUNKS, BM.idf) == {'answer': None, 'sources': [], 'abstained': True}, q


def test_on_the_real_lessons():
    chunks = build_chunks(load_lessons())
    bm = BM25([c.search_text for c in chunks])
    a = answer('What is training-serving skew?', bm, chunks, bm.idf)
    assert not a['abstained'] and a['sources'][0]['lesson_id'] == 'feature-stores'
    assert answer('Who painted the Mona Lisa?', bm, chunks, bm.idf)['abstained']
