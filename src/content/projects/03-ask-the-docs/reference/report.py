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
    results = {}
    for name, retriever in retrievers.items():
        results[name] = {}
        for style in STYLES:
            metrics, _ = evaluate(retriever.search, [q for q in questions if q.get('style') == style], chunks)
            results[name][style] = metrics
        metrics, details = evaluate(retriever.search, questions, chunks)
        results[name]['all'] = metrics
        results[name]['_details'] = details
    return results


def refusal_rates(retriever, questions, chunks, idf):
    """(share of unanswerable questions the system refuses, share of answerable questions it wrongly refuses)."""
    unanswerable = [q for q in questions if not q['answerable']]
    answerable = [q for q in questions if q['answerable']]
    refused = lambda qs: sum(answer(q['question'], retriever, chunks, idf)['abstained'] for q in qs) / max(1, len(qs))
    return refused(unanswerable), refused(answerable)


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
