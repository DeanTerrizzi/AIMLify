---
id: sentence-embeddings
title: Sentence Embeddings and Semantic Search
summary: Turning whole sentences into vectors you can compare. Pooling, why raw BERT vectors make poor embeddings, contrastive training with in-batch and hard negatives, bi-encoders versus cross-encoders versus late interaction, measuring retrieval with recall@k and MRR, benchmarks like MTEB, and Matryoshka embeddings.
minutes: 26
xp: 95
tags: embeddings, semantic-search, contrastive-learning, retrieval, colbert, mteb
added: 0.5.0
---

Word embeddings gave every word a vector. Most applications want the same for whole sentences, paragraphs and documents: one vector each, placed so that **texts with similar meanings land close together**. Then a search query can find passages that share no words with it, near-duplicate support tickets can be merged, documents can be clustered by topic, and an LLM can be handed the right context in a RAG system.

## Pooling token vectors

An encoder such as BERT outputs one vector per token. To get one vector per text, we **pool**:

- **The `[CLS]` vector**, the output at the special first token.
- **Mean pooling**, the average of all the token vectors.

Mean pooling usually works better. It must use the **attention mask**: in a batch, shorter texts are padded to a common length, and averaging in the padding vectors would change a sentence's embedding depending on what else was in its batch.

The pooled vector is usually scaled to unit length, so that the dot product equals cosine similarity and nearest-neighbour search is simple.

### Why raw BERT vectors disappoint

Take a pretrained BERT, mean-pool its outputs, and compare sentences by cosine similarity. The results are poor. On standard sentence-similarity benchmarks, they lose even to simply averaging old GloVe word vectors.

The vectors are **anisotropic**: they crowd into a narrow cone, so almost every pair of sentences has a high cosine similarity, around 0.6 to 0.9, whatever they mean. Masked language modelling never asked the model to make sentence vectors comparable. That takes training aimed at exactly that goal.

## Training with contrast

The core idea is the same contrastive learning used for images in the self-supervised vision lesson. Collect pairs of texts that should match: a question and its answer, a search query and the page that was clicked, a title and its article, two paraphrases. Then train an encoder so that each text is closer to its partner than to anything else.

The standard loss is **InfoNCE with in-batch negatives**. Take a batch of $B$ pairs $(q_i, p_i)$, embed everything, and treat the task as classification. For query $q_i$ the right answer is $p_i$, and the other $B - 1$ passages in the batch are wrong answers:

$$\mathcal{L}_i = -\log \frac{e^{s(q_i, p_i)/\tau}}{\sum_{j=1}^{B} e^{s(q_i, p_j)/\tau}}$$

Here $s$ is cosine similarity and $\tau$ a temperature, often about 0.05. Every batch gives every query $B - 1$ negatives for free, which is why these models are trained with very large batches.

Random negatives are easy to tell apart. **Hard negatives** are passages that look relevant but aren't, for example the top results from BM25 or from an earlier model that are not marked as correct. They teach the fine distinctions. They also bring a danger: some "negatives" are actually relevant but unlabelled (**false negatives**), and pushing them away hurts. Careful pipelines filter them with a stronger model.

### How today's embedding models are trained

Sentence-BERT (2019) fine-tuned BERT on sentence pairs labelled for meaning, such as entailment pairs from natural language inference datasets, and made sentence embeddings practical. Today's leading models (E5, BGE, GTE and others) use two stages:

1. **Weakly supervised pretraining** on hundreds of millions of naturally occurring pairs: titles and bodies, questions and answers, posts and comments.
2. **Supervised fine-tuning** on smaller, high-quality labelled datasets with mined hard negatives.

Many models expect **prefixes or instructions** that say how a text will be used, such as "query: " and "passage: ". Search is *asymmetric*, since short questions must match long passages, and the prefixes let one model handle both sides as well as symmetric tasks such as finding duplicates.

## Three ways to score a query against a document

| Design | How it scores | Speed | Accuracy |
|---|---|---|---|
| Bi-encoder | Embed query and document separately; compare vectors | Documents embedded once, ahead of time; search is a fast vector lookup | Good |
| Cross-encoder | Read query and document together; output a relevance score | One full model pass per query–document pair | Best |
| Late interaction (ColBERT) | Keep a vector per token; match each query token to its best document token | Fast, but stores many vectors per document | Close to cross-encoder |

**Bi-encoders** scale. Embed ten million passages offline, put them in an approximate nearest-neighbour index (see the vector search lesson), and each query costs one encoder pass plus a lookup. But all of a document's meaning must fit in one vector, computed before the query was known.

**Cross-encoders** let attention compare every query word with every document word, which is far more accurate. But nothing can be precomputed, and scoring a whole corpus per query is impossible. The original Sentence-BERT paper put it starkly: finding the most similar pair among 10,000 sentences takes about 50 million cross-encoder passes (some 65 hours), against about 5 seconds with embeddings.

So production systems **combine** them: a bi-encoder (often together with BM25) retrieves a few hundred candidates, and a cross-encoder reranks them.

**Late interaction** sits in between. ColBERT keeps one vector per token. A query is scored against a document by matching each query token with its most similar document token and adding up those similarities:

$$s(q, d) = \sum_{i \in q} \max_{j \in d} \mathbf{q}_i \cdot \mathbf{d}_j$$

Document token vectors are computed ahead of time, so search is fast, and the token-level matching recovers much of a cross-encoder's accuracy. The price is storage: a vector for every token of every document, which is why ColBERT systems compress their vectors aggressively.

## Measuring retrieval

Retrieval is evaluated on queries whose relevant documents are known:

- **Recall@k**: the fraction of a query's relevant documents found in the top $k$, averaged over queries. For a RAG system, this matters most: a passage the retriever misses can't help the LLM, however good it is.
- **MRR (mean reciprocal rank)**: average $1/\text{rank}$ of the *first* relevant result. It rewards putting a good answer at the very top.
- **nDCG@k**: rewards relevant results near the top, and can use graded relevance (see the advanced RAG lesson).

Public benchmarks help you shortlist models. **BEIR** tests retrieval across many domains without training on them, and showed how often early neural retrievers lost to BM25 outside their training domain. **MTEB** covers dozens of tasks (retrieval, clustering, classification, reranking and more) across many languages, and its leaderboard is where new embedding models are compared.

Treat leaderboards with care. Some models have trained on data close to the test sets, and averages hide task differences. **The benchmark that matters is a few hundred real queries from your own application**, with relevance judged by people or a carefully checked LLM.

## Practical choices

- **Dimension and cost.** Embeddings typically have 384 to 4,096 dimensions. Memory and search cost grow with both the dimension and the number of documents.
- **Matryoshka embeddings.** Some models are trained so that the first 256 or 512 dimensions are themselves a good embedding. You can truncate their vectors to trade a little accuracy for big savings.
- **Quantisation.** Storing each dimension in 8 bits, or even 1 bit, cuts memory by 4× or 32×. A common pattern searches the compressed vectors and rescores the best hits at full precision.
- **Length limits.** Encoders read a limited number of tokens, often 512, and silently cut off the rest. Long documents must be chunked, and the chunking strategy has a large effect on retrieval quality.
- **Changing models.** Vectors from different models live in different spaces and can't be compared. Switching models means re-embedding the entire corpus, so record the model version alongside every index.

:::exercise
id: emb-pool-retrieve
title: Pooling, similarity and retrieval metrics
--- prompt
Write four functions with NumPy:

- `mean_pool(token_embs, mask)`: `token_embs` has shape `(batch, seq, d)` and `mask` has shape `(batch, seq)`, with 1 for real tokens and 0 for padding. Return the `(batch, d)` average of the real tokens' vectors.
- `cosine_matrix(a, b)`: for arrays of shape `(n, d)` and `(m, d)`, return the `(n, m)` matrix of cosine similarities.
- `recall_at_k(scores, relevant, k)`: `scores` has shape `(queries, docs)` (higher means more relevant) and `relevant` is a list with one set of relevant document indices per query. For each query, take the `k` highest-scoring documents and compute the fraction of its relevant documents among them. Return the mean over queries.
- `mrr(scores, relevant)`: the mean over queries of 1 / (rank of the first relevant document), with ranks starting at 1.
--- starter
import numpy as np


def mean_pool(token_embs, mask):
    return np.asarray(token_embs).mean(axis=1)


def cosine_matrix(a, b):
    return np.asarray(a) @ np.asarray(b).T


def recall_at_k(scores, relevant, k):
    return 0.0


def mrr(scores, relevant):
    return 0.0
--- solution
import numpy as np


def mean_pool(token_embs, mask):
    m = np.asarray(mask, dtype=float)[..., None]
    return (np.asarray(token_embs, dtype=float) * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)


def cosine_matrix(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def recall_at_k(scores, relevant, k):
    top = np.argsort(-np.asarray(scores), axis=1, kind="stable")[:, :k]
    return float(np.mean([len({int(d) for d in row} & set(rel)) / len(rel) for row, rel in zip(top, relevant)]))


def mrr(scores, relevant):
    order = np.argsort(-np.asarray(scores), axis=1, kind="stable")
    reciprocal = []
    for row, rel in zip(order, relevant):
        rank = next((i + 1 for i, d in enumerate(row) if int(d) in rel), None)
        reciprocal.append(1 / rank if rank else 0.0)
    return float(np.mean(reciprocal))
--- tests
import numpy as np

E = np.array([
    [[1.0, 0.0], [3.0, 4.0], [100.0, 100.0]],
    [[2.0, 2.0], [0.0, 0.0], [50.0, -50.0]],
])
M = np.array([[1, 1, 0], [1, 0, 0]])
assert np.allclose(mean_pool(E, M), [[2.0, 2.0], [2.0, 2.0]]), "Average only the real tokens (mask = 1); padding must not count"

S = cosine_matrix(np.array([[1.0, 0.0], [1.0, 1.0]]), np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, -1.0]]))
r = 1 / np.sqrt(2)
assert np.allclose(S, [[1, 0, -r], [r, r, -1]]), "Cosine similarity: scale each row to unit length, then take dot products"

scores = np.array([
    [0.9, 0.1, 0.8, 0.3, 0.2],
    [0.2, 0.7, 0.1, 0.9, 0.4],
    [0.5, 0.4, 0.3, 0.2, 0.6],
])
relevant = [{2}, {1, 2}, {4}]
assert abs(recall_at_k(scores, relevant, 1) - 1 / 3) < 1e-9, "recall@1: only the third query has a relevant document first"
assert abs(recall_at_k(scores, relevant, 2) - (1 + 0.5 + 1) / 3) < 1e-9, "recall@2: the second query finds 1 of its 2 relevant documents"
assert abs(recall_at_k(scores, relevant, 5) - 1) < 1e-9
assert abs(mrr(scores, relevant) - (1 / 2 + 1 / 2 + 1) / 3) < 1e-9, "First relevant ranks are 2, 2 and 1"
assert abs(mrr(scores[:2], relevant[:2]) - 0.5) < 1e-9 and abs(mrr(scores[2:], relevant[2:]) - 1) < 1e-9, "Ranks start at 1: a relevant document in second place scores 1/2, and in first place 1"
--- hint
For pooling, multiply by the mask with an extra axis, `mask[..., None]`, sum over the sequence axis and divide by the number of real tokens. For the metrics, `np.argsort(-scores, axis=1)` gives each query's documents from best to worst.
:::

:::quiz
Q: Why does mean pooling need the attention mask?
+ Otherwise the padding would be averaged in
- The mask tells the model which tokens are nouns
- It makes the embedding longer for longer texts
- Mean pooling only works on the special [CLS] token
E: A sentence's embedding would then depend on what else was in its batch. Padding is an artefact of batching and must not change the result.

Q: You must search 10 million passages per query in about 100 ms, as accurately as possible. Which design fits?
+ A bi-encoder to find candidates, then a cross-encoder to rerank
- A cross-encoder over every passage, split between enough machines to finish in time
- Only a cross-encoder, with no first stage
- Re-embedding the whole corpus for each query
E: Each stage does what it's good at: the bi-encoder scales, and the cross-encoder is accurate on a short list.

Q: Three queries have their first relevant result at ranks 1, 2 and 4. What is the MRR?
= 0.583 ~ 1%
E: (1 + 1/2 + 1/4) / 3 = 1.75 / 3 ≈ 0.583.

Q: With in-batch negatives and a batch of 256 query–passage pairs, how many negatives does each query get?
= 255
E: Every other passage in the batch serves as a negative.

Q: A query has 4 relevant passages, and 3 of them appear in the top 5 results. What is its recall@5?
= 0.75
E: 3 of the 4 relevant passages were retrieved.

Q: Why does ColBERT need much more storage than a bi-encoder?
+ It stores a vector for every token of every document, not one per document
- It stores the raw text twice
- It keeps a separate model for each document
- It needs a cross-encoder's weights for every query
E: Late interaction trades storage for accuracy, and compression narrows the gap.
:::
