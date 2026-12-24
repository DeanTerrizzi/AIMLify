---
id: rag
title: Retrieval-Augmented Generation
summary: Grounding a language model in your own documents. Chunking, embeddings, keyword and hybrid search, reranking, citations, and evaluating retrieval separately from generation.
minutes: 24
xp: 100
tags: rag, retrieval, embeddings, ai engineering
---

A language model knows only what was in its training data, frozen at a cutoff date, and none of your company's private documents. **Retrieval-augmented generation (RAG)** fixes this: find the passages relevant to the question, put them in the prompt, and ask the model to answer from them. RAG powers internal knowledge assistants, support bots and documentation search everywhere.

## The pipeline

**Indexing (offline):**

1. **Load** documents: wikis, PDFs, tickets, code.
2. **Chunk** them into passages small enough to be specific but large enough to be self-contained (often a few hundred tokens, with some overlap).
3. **Embed** each chunk with an embedding model, and store the vectors (plus the text and metadata) in a vector index. Often build a **keyword index** (BM25) too.

**Answering (online):**

1. **Retrieve** the top-$k$ chunks for the question: by embedding similarity, keywords, or both (**hybrid search**).
2. **Rerank** the candidates with a more accurate (and slower) model that reads the question and passage together.
3. **Generate**: put the best passages in the prompt with instructions to answer only from them and to **cite** which passage supports each claim.

:::widget rag
:::

## Retrieval is the foundation

If the right passage isn't retrieved, no prompt can save the answer. So evaluate retrieval on its own, with a set of questions labelled with the passages that answer them:

- **Recall@k**: what share of the relevant passages are in the top $k$? When each question has just one, this is simply how often it was found.
- **MRR** (mean reciprocal rank): how high does the first relevant passage appear?

Then evaluate generation separately: is the answer **faithful** to the retrieved text (no unsupported claims), and is it **correct** and complete?

## Keyword, dense and hybrid

| Method | Strengths | Weaknesses |
|---|---|---|
| **BM25 (keywords)** | Exact terms, product names, error codes, IDs; no training | Misses paraphrases ("time off" vs "vacation") |
| **Dense embeddings** | Meaning and paraphrase | Can miss exact identifiers; quality depends on the embedding model and domain |
| **Hybrid** | Combines both, usually by merging the ranked lists | Slightly more machinery |

The lab shows the paraphrase problem directly: keyword methods (and the toy dense method there, which has only seen eight documents) fail when the question uses different words from the document. Production systems use neural embedding models trained on huge corpora, plus hybrid search and reranking.

## Common failure modes

- **Bad chunking**: a table split in half, an answer separated from its heading. Chunk along document structure where possible, and keep titles and section names in each chunk's text or metadata.
- **Stale or conflicting documents**: add dates and sources to the metadata, filter, and prefer recent versions.
- **Too much context**: dumping 50 chunks into the prompt dilutes the relevant ones and costs money. Retrieve broadly, then rerank and keep a few.
- **Answering anyway**: tell the model to say "I couldn't find this in the documents" when the context doesn't contain the answer, and test that it does.
- **Permissions**: users must only retrieve documents they're allowed to see. Filter at retrieval time, not after generation.

:::callout interview Interview insight
"Our RAG chatbot gives wrong answers. How do you debug it?" Split the pipeline: take the failing questions, check whether the right passages were retrieved (retrieval problem: chunking, embeddings, hybrid search, reranking) or retrieved but ignored or misread (generation problem: prompt, context size, model). Build a labelled set so you can measure each fix.
:::

:::exercise
id: rag-bm25
title: BM25 from scratch
--- prompt
Write `bm25_scores(docs, query, k1=1.5, b=0.75)` where `docs` is a list of token lists and `query` a list of tokens. For each document return
$\sum_{t \in \text{query}} \text{idf}(t)\,\frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1\,(1 - b + b\,|d| / \text{avgdl})}$,
with $\text{idf}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$, where $f(t, d)$ counts $t$ in document $d$, $|d|$ is the document's length, avgdl the average length, $N$ the number of documents and $n_t$ the number of documents containing $t$. Count each distinct query term once.
--- starter
def bm25_scores(docs, query, k1=1.5, b=0.75):
    return [0.0 for _ in docs]
--- solution
from collections import Counter
from math import log

def bm25_scores(docs, query, k1=1.5, b=0.75):
    N = len(docs)
    avgdl = sum(len(d) for d in docs) / N
    df = Counter()
    for d in docs:
        df.update(set(d))
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t in set(query):
            f = tf.get(t, 0)
            if not f:
                continue
            idf = log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(s)
    return scores
--- tests
docs = [
    "the gpu has high memory bandwidth".split(),
    "cats sleep most of the day".split(),
    "memory bandwidth limits llm decoding speed".split(),
    "the gpu the gpu the gpu".split(),
]
s = bm25_scores(docs, "memory bandwidth decoding".split())
assert max(range(4), key=lambda i: s[i]) == 2, "The document matching all three terms should rank first"
assert s[1] == 0.0, "A document sharing no query terms scores 0"
s2 = bm25_scores(docs, ["gpu"])
assert s2[3] > s2[0] > 0, "More occurrences raise the score"
assert s2[3] < 3 * s2[0], "…but with diminishing returns: tf saturates in BM25"
from math import log
N, n = 4, 2
idf = log(1 + (N - n + 0.5) / (n + 0.5))
avgdl = sum(len(d) for d in docs) / 4
expected = idf * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 6 / avgdl))
assert abs(s2[0] - expected) < 1e-9, "Check the formula on document 0"
assert abs(s2[3] - idf * 3 * 2.5 / (3 + 1.5)) < 1e-9, "Three occurrences in a document of average length"
uneven = bm25_scores([["gpu"], ["gpu", "cat", "dog"]], ["gpu", "gpu"])
assert abs(uneven[0] - 0.235254) < 1e-6 and abs(uneven[1] - 0.148834) < 1e-6, "The shorter document scores higher, and repeating a word in the query changes nothing"
--- hint
Precompute document frequencies with a Counter over `set(d)` for each document, then loop over documents and the distinct query terms.
:::

:::quiz
Q: The right passage never appears in the top 10 retrieved chunks. What will improving the generation prompt do?
+ Very little, because the model never sees the information it needs
- Fix the problem, if the prompt is good enough
- Increase recall@10
E: Retrieval failures must be fixed in retrieval: chunking, embeddings, hybrid search or reranking.

Q: Users search for error codes like "E-4021" and the dense retriever misses them. What helps most?
+ Adding keyword search (BM25) to the dense one
- A larger language model for generation, which knows more error codes
- Smaller chunks only
E: Exact identifiers are where keyword search shines. Combining the two is called hybrid search.

Q: Each test question has one relevant passage. What does recall@5 measure?
+ The fraction of questions whose relevant passage is in the top 5 results
- The fraction of retrieved passages that are relevant
- How fast retrieval runs
E: It asks whether the right information reached the model at all.

Q: Where should document permissions be enforced in a RAG system?
+ At retrieval time, so unauthorised documents never enter the prompt
- After generation, by filtering the answer
- Only in the user interface
E: Once a restricted document is in the context, the model can leak it in the answer.
:::
