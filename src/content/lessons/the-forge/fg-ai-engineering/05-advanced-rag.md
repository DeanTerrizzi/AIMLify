---
id: advanced-rag
title: Advanced Retrieval-Augmented Generation
summary: Make RAG work on real documents. Chunking strategies, query rewriting, hybrid search with reciprocal rank fusion, rerankers, permissions, long context versus retrieval, and evaluating retrieval and grounding separately.
minutes: 26
xp: 95
tags: ai engineering, rag, retrieval, reranking, evaluation
added: 0.5.0
---

A basic RAG pipeline (split documents, embed the chunks, retrieve the nearest few, paste them into the prompt) works in a demo and disappoints in production. This lesson is about the fixes. The first rule: **check retrieval before you blame the model**. If the right passage never reaches the model, no prompt can save the answer.

## Where basic RAG breaks

- The right chunk exists but ranks 14th, so it never reaches the prompt.
- The chunk is retrieved, but it's missing the context that makes it meaningful: "it increased 12%", but *what* did?
- The question needs facts from two documents (multi-hop).
- The query uses different words from the documents: "laptop won't charge" against "battery charging fault".
- Sources conflict or are out of date.
- The model ignores the context, or blends it with what it "knows".

## Chunking

- **Fixed-size chunks with overlap** are the baseline: a few hundred tokens, with 10–20% overlap so sentences aren't cut off from their context.
- **Structure-aware chunking** splits on headings, paragraphs, list items and table rows, so each chunk is a coherent unit.
- **Small-to-big retrieval**: match on small, precise chunks, but pass the surrounding section or parent document to the model.
- **Contextual chunks** (Anthropic calls this *contextual retrieval*): before embedding, prepend a short description of where the chunk sits ("From the 2024 annual report, section on European revenue: …"). It's cheap, and it fixes many "missing context" failures.

## Better queries

- **Query rewriting**: have a model turn a chatty, context-dependent message ("what about for contractors?") into a standalone search query, or into several queries whose results are merged.
- **Hypothetical document embeddings (HyDE)**: have a model write a plausible answer and embed *that*. It often lands closer to real answer passages than the question does.
- **Decomposition** for multi-hop questions: split the question, retrieve for each part, then combine.
- **Metadata filters**: restrict by date, product, language, and above all by **permissions**. Filter *before* retrieval results reach the model, so users can never see documents they aren't allowed to read.

## Hybrid search and fusion

Keyword search (BM25) is precise on names, codes and rare terms; dense retrieval matches meaning. Running both and merging the result lists is one of the most reliable upgrades. The standard merge is **reciprocal rank fusion (RRF)**:

$$\text{RRF}(d) = \sum_{\text{lists } i} \frac{1}{k + \text{rank}_i(d)},$$

with $k$ around 60, and ranks starting from 1. RRF only uses ranks, so it doesn't need the two systems' scores to be on the same scale. A document ranked well by either list rises; one ranked well by both rises further.

## Rerankers

Embedding retrieval encodes the query and each chunk *separately*, which is fast but approximate. A **cross-encoder reranker** reads the query and a candidate chunk *together* and scores their relevance. That's far more accurate, but too slow to run over the whole corpus. So retrieve generously (say 50–100 candidates by hybrid search), rerank, and keep the top 5–10. It's often one of the biggest quality gains available.

## Long context or retrieval?

Models can now read hundreds of thousands of tokens, and some more than a million. Why retrieve at all?

- **Cost and latency** grow with every token you send, on every request.
- **Attention dilutes**: models use information at the start and end of long contexts more reliably than information in the middle.
- **Freshness and permissions**: retrieval reads today's documents and respects access rules per user.

In practice the two combine: retrieve well, then give the model generous context around the hits.

## Evaluating RAG

Evaluate retrieval and generation **separately**, or you won't know which to fix.

- **Retrieval**: build a test set of questions, each with the chunks that answer it. Measure **recall@k** (did the relevant chunks make the top $k$?), **MRR** (how high was the first relevant chunk?), and **nDCG@k** when relevance is graded:

$$\begin{aligned} \text{DCG@}k &= \sum_{i=1}^{k} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)} \\[0.8em] \text{nDCG@}k &= \frac{\text{DCG@}k}{\text{DCG@}k \text{ of the ideal ordering}} \end{aligned}$$

- **Generation**: **faithfulness** (is every claim supported by the retrieved context?), **answer relevance** (does it address the question?) and **citation accuracy**. These are usually scored by an LLM judge that has been checked against human labels.

:::callout tip Beyond the pipeline
**Agentic RAG** lets a model decide when and what to search, iterating until it has enough. **Graph-based RAG** extracts entities and relationships into a knowledge graph to answer questions that span many documents. Both help with hard multi-hop questions and cost more per query. Reach for them when evaluation shows simpler fixes have stalled.
:::

:::exercise
id: aie-rrf-ndcg
title: Reciprocal rank fusion and nDCG
--- prompt
Write two functions:

- `rrf(rankings, k=60)` takes several ranked lists of document ids (best first) and returns all the ids, sorted by fused score Σ 1 / (k + rank), with ranks starting at 1. Break ties by first appearance across the lists, in order.
- `ndcg_at_k(ranked, relevance, k)` returns nDCG@k for the ranked list `ranked`, where `relevance` maps ids to graded relevance (missing ids count as 0). Use gain 2^rel − 1 and discount log₂(i + 1) for position i, starting at 1. Return 0 if the ideal DCG is 0.
--- starter
import math

def rrf(rankings, k=60):
    seen = []
    for ranking in rankings:
        for d in ranking:
            if d not in seen:
                seen.append(d)
    return seen


def ndcg_at_k(ranked, relevance, k):
    hits = sum(1 for d in ranked[:k] if relevance.get(d, 0) > 0)
    return hits / k
--- solution
import math

def rrf(rankings, k=60):
    scores, order = {}, []
    for ranking in rankings:
        for rank, d in enumerate(ranking, start=1):
            if d not in scores:
                scores[d] = 0.0
                order.append(d)
            scores[d] += 1 / (k + rank)
    return sorted(order, key=lambda d: -scores[d])


def ndcg_at_k(ranked, relevance, k):
    def dcg(rels):
        return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = dcg(sorted(relevance.values(), reverse=True))
    if ideal == 0:
        return 0.0
    return dcg([relevance.get(d, 0) for d in ranked]) / ideal
--- tests
fused = rrf([["a", "b", "c"], ["c", "a", "d"]])
assert fused[:2] == ["a", "c"], f"Got {fused}: 'a' (ranks 1 and 2) should beat 'c' (ranks 3 and 1)"
assert set(fused) == {"a", "b", "c", "d"}, "Return every document that appears in any list"
assert fused.index("b") < fused.index("d"), "'b' (rank 2) beats 'd' (rank 3); equal scores keep first-appearance order"
assert rrf([["x", "y"], ["y", "x"]]) == ["x", "y"], "Ties go to the document seen first"
rel = {"a": 3, "b": 2, "c": 0, "d": 1}
assert abs(ndcg_at_k(["a", "b", "d", "c"], rel, 4) - 1.0) < 1e-12, "The ideal ordering scores 1"
expected = ((2**2 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3)) / ((2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3))
assert abs(ndcg_at_k(["b", "a", "x"], rel, 2) - expected) < 1e-12, "Use gains 2^rel − 1 and discounts log2(i + 1)"
assert ndcg_at_k(["a"], {"z": 0}, 3) == 0, "No relevant documents at all: return 0"
assert rrf([["doc a", "doc b"], ["doc c", "doc b"]], k=1) == ["doc b", "doc a", "doc c"], "With k = 1 and ranks from 1, 'doc b' scores 1/3 + 1/3 and the others 1/2"
assert abs(ndcg_at_k(["unknown", "a"], rel, 2) - (7 / math.log2(3)) / (7 + 3 / math.log2(3))) < 1e-12, "A document without a judgement has relevance 0, but it still takes up a position"
--- hint
For RRF, keep a dict of scores and a list recording first appearance; add `1 / (k + rank)` with `enumerate(ranking, start=1)`, then sort the list by `-score` (Python's sort is stable, so ties keep their order). For nDCG, write a small `dcg` helper over the first k relevance values and divide by the DCG of the relevance values sorted in descending order.
:::

:::quiz
Q: A user asks "what about for contractors?" halfway through a conversation about holiday policy, and retrieval returns nothing useful. What is the most direct fix?
+ Rewrite the message as a standalone query first
- Increase the chunk size, so that each holds more topics
- Use a bigger generation model, which can guess what's meant
- Lower the temperature
E: Follow-up messages depend on the conversation; search engines need self-contained queries. Here that might be "holiday policy for contractors".

Q: Document d is ranked 1st by keyword search and 4th by dense search. With k = 60, what is its RRF score? (Give 4 decimal places.)
= 0.0320 ~ 1%
E: 1/61 + 1/64 ≈ 0.01639 + 0.01563 = 0.0320.

Q: Why retrieve 50 candidates and rerank them, rather than retrieving 5 directly?
+ The reranker is accurate, but too slow for everything
- Rerankers are cheaper than embeddings, so more can be checked
- Models need at least 50 chunks of context to answer reliably
- It reduces the size of the index, as only 50 chunks are kept
E: Cheap, broad retrieval followed by an accurate, expensive reranker gets the best of both.

Q: Your RAG answers are often wrong. Retrieval recall@5 on your test set is 45%. Where should you focus first?
+ Retrieval, as passages aren't reaching the model
- The generation prompt, which should tell the model to read the passages twice
- The temperature
- The output format
E: More than half of the needed passages never reach the model, and no prompt can make up for that. Fix chunking, queries, hybrid search or reranking first.
:::
