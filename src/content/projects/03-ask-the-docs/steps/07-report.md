---
id: report
title: The evaluation report
file: report.py
kind: run
run: report.py
xp: 90
minutes: 45
timeout: 600
---
--- prompt
Everything comes together in `report.py`. It chunks all 116 lessons, builds all three retrievers, evaluates them on the 145 labelled questions, checks how well your system refuses off-topic questions, and writes a report you'll put in your README. The report writing, chart and examples are done; you write the two functions that produce the numbers.

**`compare(retrievers, questions, chunks)`** takes a dict of name → retriever (`bm25`, `dense`, `hybrid`) and returns, for each name, a dict with:
- `'direct'` and `'paraphrase'`: the metrics from `evaluate` on just the questions of that `style`;
- `'all'`: the metrics on every answerable question;
- `'_details'`: the per-question details from that `'all'` run, used to list the misses.

**`refusal_rates(retriever, questions, chunks, idf)`** returns two numbers:
1. the share of **unanswerable** questions where `answer(...)` abstains: higher is better;
2. the share of **answerable** questions where it *wrongly* abstains: lower is better.

These two numbers pull against each other, and the `min_coverage` threshold decides the trade. Every real system has a knob like this, and saying how you set it is great interview material.

Then press **Run report.py**. It takes a few seconds. Read `results/report.md` carefully, especially the **misses**: the questions where the right lesson didn't make the top 5, and what came back instead. That failure analysis is what makes this a portfolio project rather than a tutorial. Expect all three retrievers to find about 95% of the direct questions, and only about 60% of the paraphrased ones. Your write-up should say *why*: both of your indexes only know the words in these lessons, so neither can tell that a graphics card is a GPU unless a lesson says so. Hybrid often comes out slightly ahead on paraphrases, but there are only 31 of them. A lead of one or two questions could easily be luck, so don't claim more than the numbers show.

--- starter
"""Build the search indexes, evaluate three retrievers on labelled questions, and write an evaluation report.

    python report.py      # a few seconds; writes results/
"""
import json
import os
import time

from askdocs import BM25, DenseIndex, HybridRetriever, TfidfEmbedder, answer, build_chunks, evaluate, load_lessons

STYLES = ('direct', 'paraphrase')
EXAMPLES = [
    'What is training-serving skew?',
    'How does LoRA fine-tune only a small fraction of the weights?',
    'My model was great at launch but got worse months later. Why?',
    'Who painted the Mona Lisa?',
]


def load_questions(path='data/questions.jsonl'):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def build_indexes(lessons):
    chunks = build_chunks(lessons)
    texts = [c.search_text for c in chunks]
    bm25 = BM25(texts)
    dense = DenseIndex(TfidfEmbedder().fit(texts), texts)
    return chunks, {'bm25': bm25, 'dense': dense, 'hybrid': HybridRetriever(bm25, dense)}


def compare(retrievers, questions, chunks):
    """{retriever name: {style: metrics}} for each style in STYLES and for 'all' answerable questions,
    plus the 'all' details under '_details' (used to list the misses)."""
    # TODO
    raise NotImplementedError('compare')


def refusal_rates(retriever, questions, chunks, idf):
    """(share of unanswerable questions the system refuses, share of answerable questions it wrongly refuses)."""
    # TODO
    raise NotImplementedError('refusal_rates')


def misses(details, k=5, limit=10):
    """Questions whose expected lesson was not in the top k, worst first."""
    missed = [d for d in details if d['rank'] is None or d['rank'] > k]
    return sorted(missed, key=lambda d: -(d['rank'] or 99))[:limit]


def write_report(results, refusals, examples, n_chunks, n_lessons, path):
    lines = ['# Ask the Docs: retrieval evaluation', '', f'{n_lessons} lessons, {n_chunks} chunks.', '']
    for scope in ('all', *STYLES):
        lines += [f'## {scope.capitalize()} questions', '', '| retriever | hit@1 | hit@3 | hit@5 | hit@10 | MRR |', '|---|---|---|---|---|---|']
        for name, by_style in results.items():
            m = by_style[scope]
            lines.append(f"| {name} | {m['hit@1']:.3f} | {m['hit@3']:.3f} | {m['hit@5']:.3f} | {m['hit@10']:.3f} | {m['mrr']:.3f} |")
        lines.append('')
    off, wrong = refusals
    lines += ['## Knowing when not to answer', '', f'Refused {off:.0%} of off-topic questions, and wrongly refused {wrong:.0%} of answerable ones.', '']
    lines += ['## Misses (hybrid, not in the top 5)', '']
    for d in misses(results['hybrid']['_details']):
        lines.append(f"- **{d['question']}** expected `{', '.join(d['expected'])}`, got `{', '.join(d['retrieved'][:3])}`")
    lines += ['', '## Example answers', '']
    for q, a in examples:
        lines.append(f'**Q: {q}**')
        lines.append('')
        if a['abstained']:
            lines.append("_I couldn't find this in the lessons._")
        else:
            lines.append(f"> {a['answer']}")
            lines.append('')
            lines.append('Sources: ' + '; '.join(f"{s['title']} › {s['heading'] or 'Introduction'}" for s in a['sources']))
        lines.append('')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def plot(results, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    ks = ['hit@1', 'hit@3', 'hit@5', 'hit@10']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, style in zip(axes, STYLES):
        for j, name in enumerate(results):
            ax.bar(np.arange(len(ks)) + (j - 1) * 0.27, [results[name][style][k] for k in ks], width=0.27, label=name)
        ax.set_xticks(range(len(ks)), ks)
        ax.set_title(f'{style} questions')
        ax.set_ylim(0, 1)
    axes[0].set_ylabel('share of questions answered by a relevant chunk')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    os.makedirs('results', exist_ok=True)
    start = time.time()
    lessons = load_lessons()
    questions = load_questions()
    chunks, retrievers = build_indexes(lessons)
    results = compare(retrievers, questions, chunks)
    idf = retrievers['bm25'].idf
    refusals = refusal_rates(retrievers['hybrid'], questions, chunks, idf)
    examples = [(q, answer(q, retrievers['hybrid'], chunks, idf)) for q in EXAMPLES]
    write_report(results, refusals, examples, len(chunks), len(lessons), 'results/report.md')
    plot(results, 'results/retrieval.png')
    metrics = {
        'retrievers': {name: {k: v for k, v in r.items() if k != '_details'} for name, r in results.items()},
        'refused_off_topic': refusals[0],
        'wrongly_refused': refusals[1],
        'chunks': len(chunks),
        'lessons': len(lessons),
        'questions': len(questions),
        'answerable_questions': sum(1 for q in questions if q['answerable']),
        'seconds': round(time.time() - start, 1),
    }
    with open('results/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    for name, r in results.items():
        print(f"{name:7s} hit@5 {r['all']['hit@5']:.3f}  MRR {r['all']['mrr']:.3f}   paraphrased: hit@5 {r['paraphrase']['hit@5']:.3f}")
    print(f'Refused {refusals[0]:.0%} of off-topic questions; wrongly refused {refusals[1]:.0%} of answerable ones.')
    print('Wrote results/report.md, results/metrics.json and results/retrieval.png')


if __name__ == '__main__':
    main()

--- hint
`compare` is two nested loops. For each `name, retriever` and each `style`, call `evaluate(retriever.search, [q for q in questions if q.get('style') == style], chunks)` and keep the metrics. Then one more `evaluate` on all questions gives `'all'` and `'_details'`. (`evaluate` already skips unanswerable questions.)

--- hint
`refusal_rates`: split `questions` by `q['answerable']`, then count `answer(q['question'], retriever, chunks, idf)['abstained']` in each group and divide by the group's size. Guard against an empty group with `max(1, len(group))`.

--- tests
import json
import os

import pytest

from askdocs.bm25 import BM25
from askdocs.chunking import Chunk
from report import compare, refusal_rates

RESULTS = 'results/metrics.json'


class Fixed:
    def __init__(self, results):
        self.results = results

    def search(self, query, k):
        return self.results.get(query, [])[:k]


CHUNKS = [Chunk(f'{n}#0', n, n.title(), '', f'{n} text') for n in ['alpha', 'beta']]
QUESTIONS = [
    {'id': '1', 'question': 'q-alpha', 'lessons': ['alpha'], 'answerable': True, 'style': 'direct'},
    {'id': '2', 'question': 'q-beta', 'lessons': ['beta'], 'answerable': True, 'style': 'paraphrase'},
    {'id': '3', 'question': 'q-none', 'lessons': [], 'answerable': False, 'style': 'off-topic'},
]


def test_compare_by_style():
    good = Fixed({'q-alpha': [(0, 1.0)], 'q-beta': [(1, 1.0)]})
    bad = Fixed({'q-alpha': [(1, 1.0)], 'q-beta': [(1, 1.0)]})
    results = compare({'good': good, 'bad': bad}, QUESTIONS, CHUNKS)
    assert set(results) == {'good', 'bad'}
    assert set(results['good']) == {'direct', 'paraphrase', 'all', '_details'}
    assert results['good']['all']['hit@1'] == 1.0 and results['bad']['direct']['hit@1'] == 0.0 and results['bad']['paraphrase']['hit@1'] == 1.0
    assert len(results['bad']['_details']) == 2


def test_refusal_rates():
    chunks = [Chunk('dropout#0', 'dropout', 'Dropout', '', 'Dropout zeroes random activations during training and keeps every unit at test time.')]
    bm = BM25([c.search_text for c in chunks])
    questions = [
        {'question': 'What does dropout do during training?', 'answerable': True},
        {'question': 'How do transformers use attention heads?', 'answerable': True},
        {'question': 'Who painted the Mona Lisa?', 'answerable': False},
    ]
    refused, wrongly = refusal_rates(bm, questions, chunks, bm.idf)
    assert refused == 1.0 and wrongly == 0.5


def _metrics():
    if not os.path.exists(RESULTS):
        pytest.fail('No results yet: press "Run report.py", then run the tests again.')
    with open(RESULTS) as f:
        return json.load(f)


def test_your_retrievers_find_the_right_lessons():
    m = _metrics()
    r = m['retrievers']
    assert set(r) == {'bm25', 'dense', 'hybrid'} and m['chunks'] > 500 and m['questions'] >= 140
    assert r['hybrid']['all']['hit@5'] >= 0.82, f"hybrid hit@5 is {r['hybrid']['all']['hit@5']:.3f}"
    # There are only 31 paraphrased questions, so a gap of two or three either way is noise.
    assert r['hybrid']['paraphrase']['hit@5'] >= r['bm25']['paraphrase']['hit@5'] - 0.1, 'hybrid should keep up with BM25 on paraphrased questions'
    assert r['bm25']['direct']['hit@5'] >= 0.9


def test_your_system_knows_when_not_to_answer():
    m = _metrics()
    assert m['refused_off_topic'] >= 0.75, f"refused only {m['refused_off_topic']:.0%} of off-topic questions"
    assert m['wrongly_refused'] <= 0.12, f"wrongly refused {m['wrongly_refused']:.0%} of answerable questions"


def test_the_report_was_written():
    with open('results/report.md', encoding='utf-8') as f:
        report = f.read()
    assert '| retriever |' in report and '## Misses' in report and 'Sources:' in report
    with open('results/retrieval.png', 'rb') as f:
        assert f.read(4) == b'\x89PNG'
