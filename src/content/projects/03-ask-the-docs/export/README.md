# Ask the Docs

**A retrieval-augmented question-answering system over {{metric:results/metrics.json:lessons}} machine-learning lessons, with an honest evaluation.** Hybrid retrieval (BM25 + dense vectors, fused with reciprocal rank fusion) finds a passage from the right lesson in its top 5 results for **{{percent:results/metrics.json:retrievers.hybrid.all.hit@5}}** of {{metric:results/metrics.json:answerable_questions}} labelled questions, and the system refuses to answer off-topic questions instead of making something up.

{{writeup:overview}}

## How well it works

| Retriever | Direct questions, hit@5 | Paraphrased questions, hit@5 | All questions, MRR |
|---|---|---|---|
| BM25 (keywords) | {{percent:results/metrics.json:retrievers.bm25.direct.hit@5}} | {{percent:results/metrics.json:retrievers.bm25.paraphrase.hit@5}} | {{metric:results/metrics.json:retrievers.bm25.all.mrr}} |
| Dense (LSA vectors) | {{percent:results/metrics.json:retrievers.dense.direct.hit@5}} | {{percent:results/metrics.json:retrievers.dense.paraphrase.hit@5}} | {{metric:results/metrics.json:retrievers.dense.all.mrr}} |
| Hybrid (RRF) | {{percent:results/metrics.json:retrievers.hybrid.direct.hit@5}} | {{percent:results/metrics.json:retrievers.hybrid.paraphrase.hit@5}} | {{metric:results/metrics.json:retrievers.hybrid.all.mrr}} |

Off-topic questions refused: **{{percent:results/metrics.json:refused_off_topic}}** · answerable questions wrongly refused: **{{percent:results/metrics.json:wrongly_refused}}**.

![Retrieval comparison](results/retrieval.png)

{{writeup:results}}

The full report, with every miss and example answers with citations, is in [`results/report.md`](results/report.md).

## How it works

| File | What it does |
|---|---|
| [`askdocs/chunking.py`](askdocs/chunking.py) | Cleans the Markdown (drops quizzes, widgets and code) and splits it into overlapping chunks labelled with their lesson and section |
| [`askdocs/bm25.py`](askdocs/bm25.py) | BM25 keyword search with an inverted index |
| [`askdocs/dense.py`](askdocs/dense.py) | Dense retrieval: sublinear TF-IDF compressed with a randomized SVD, searched by cosine similarity |
| [`askdocs/hybrid.py`](askdocs/hybrid.py) | Reciprocal rank fusion of both rankings |
| [`askdocs/evaluate.py`](askdocs/evaluate.py) | Hit rate at k and mean reciprocal rank over labelled questions |
| [`askdocs/answer.py`](askdocs/answer.py) | Extractive answers that quote and cite the passages, and abstain when coverage is too low |
| [`report.py`](report.py) | Builds everything, compares the retrievers, and writes `results/` |
| [`generate.py`](generate.py) | Optional: an LLM writes the answer from the retrieved passages (any OpenAI-compatible endpoint) |
| [`data/questions.jsonl`](data/questions.jsonl) | 145 labelled questions, direct and paraphrased, plus off-topic ones |

{{writeup:design}}

## What I'd do next

{{writeup:next}}

## Run it yourself

```bash
pip install -r requirements.txt
pytest              # every test
python report.py    # rebuilds the indexes and rewrites results/ in a few seconds
```

---

Built by {{name}} as a portfolio project with [AIMLify](https://github.com/DeanTerrizzi/AIMLify). The corpus in `data/lessons/` is AIMLify's lesson text, used under its MIT License. Released under the MIT License.
