---
id: vector-search
title: Embeddings and Vector Search
summary: Searching millions of embeddings in milliseconds. Exact versus approximate nearest neighbours, IVF and HNSW indexes, quantisation, filters, and measuring recall.
minutes: 22
xp: 90
tags: vector search, embeddings, ann, retrieval
---

Semantic search, recommendations, RAG and deduplication all reduce to one operation: given a query vector, find the stored vectors most similar to it. With a few thousand vectors, brute force is fine. With a hundred million, it isn't, and **approximate nearest-neighbour (ANN)** indexes take over.

## Exact search

For normalised embeddings, cosine similarity is a dot product, so exact search over $N$ vectors of dimension $d$ is one matrix–vector product plus a top-$k$ selection: $O(Nd)$ per query. At $N = 10^8$ and $d = 768$ that's about $7.7 \times 10^{10}$ multiply-adds per query, far too slow for interactive use, and the vectors alone take about 300 GB in float32.

:::widget embeddings
:::

## Approximate nearest neighbours

ANN indexes trade a little **recall** (sometimes missing a true neighbour) for orders-of-magnitude speed-ups.

**IVF (inverted file index).** Cluster the vectors with k-means into, say, 4,096 lists. At query time, find the `nprobe` centroids nearest the query and search only those lists. Raising `nprobe` raises recall and cost together.

**HNSW (hierarchical navigable small-world graphs).** Link each vector to its near neighbours in a multi-layer graph. A query starts at the sparse top layer and greedily walks towards closer nodes, descending layer by layer. It has excellent speed and recall, at the cost of extra memory, and it's the default in many vector databases.

**Product quantisation (PQ).** Compress each vector into a few bytes by splitting it into sub-vectors and replacing each with the ID of its nearest codebook entry. Distances are computed approximately from lookup tables. It's often combined with IVF to search billions of vectors in memory.

## Measuring ANN quality

Always measure **recall@k** against exact search on a sample of real queries, alongside latency and memory. Then tune the index parameters (`nprobe`, HNSW's `ef_search`) to the recall your application needs. Retrieval for RAG usually wants high recall, since a missed passage can't be recovered later.

## Practicalities

- **Metadata filters** ("only documents this user may see", "only in-stock items") interact badly with ANN: filtering after search can leave too few results. Use indexes with built-in filtering, or partition by the filter field.
- **Updates and deletes**: some indexes handle them gracefully, others need periodic rebuilds.
- **Embedding model changes** mean re-embedding everything: vectors from different models aren't comparable. Store the model version alongside each vector.
- **Libraries and services**: FAISS, ScaNN and hnswlib (libraries); pgvector and dedicated vector databases (services).

:::exercise
id: vec-ivf-search
title: An IVF index
--- prompt
Implement a tiny IVF search. `build_ivf(X, centroids)` assigns each row of `X` to its nearest centroid (by squared Euclidean distance) and returns a list with, for each centroid, an array of the row indices assigned to it. `ivf_search(X, centroids, lists, q, k, nprobe)` finds the `nprobe` centroids nearest to `q`, gathers the candidate rows from their lists, and returns the indices of the `k` candidates nearest to `q`, nearest first.
--- starter
import numpy as np

def build_ivf(X, centroids):
    return [np.arange(len(X))]

def ivf_search(X, centroids, lists, q, k, nprobe):
    return np.arange(k)
--- solution
import numpy as np

def build_ivf(X, centroids):
    d = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
    assign = d.argmin(axis=1)
    return [np.where(assign == j)[0] for j in range(len(centroids))]

def ivf_search(X, centroids, lists, q, k, nprobe):
    cd = ((centroids - q) ** 2).sum(-1)
    probe = np.argsort(cd)[:nprobe]
    cand = np.concatenate([lists[j] for j in probe])
    dist = ((X[cand] - q) ** 2).sum(-1)
    return cand[np.argsort(dist)[:k]]
--- tests
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(3000, 16))
centroids = X[rng.choice(3000, 32, replace=False)]
lists = build_ivf(X, centroids)
assert len(lists) == 32 and sum(len(l) for l in lists) == 3000, "Every vector belongs to exactly one list"
queries = rng.normal(size=(50, 16))
def exact(q, k):
    return np.argsort(((X - q) ** 2).sum(-1))[:k]
full = [set(ivf_search(X, centroids, lists, q, 10, 32)) == set(exact(q, 10)) for q in queries]
assert all(full), "Probing every list must give exactly the brute-force answer"
recall = np.mean([len(set(ivf_search(X, centroids, lists, q, 10, 4)) & set(exact(q, 10))) / 10 for q in queries])
assert 0.3 < recall < 1.0, f"Probing 4 of 32 lists trades some recall for speed (recall@10 = {recall:.2f})"
nearest = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(-1).argmin(axis=1)
assert all((nearest[l] == j).all() for j, l in enumerate(lists)), "Each vector belongs to the list of its nearest centroid, by straight-line distance"
closest = [((centroids - q) ** 2).sum(-1).argmin() for q in queries]
assert all(set(ivf_search(X, centroids, lists, q, 5, 1)) <= set(lists[j]) for q, j in zip(queries, closest)), "With nprobe = 1, search only the list whose centroid is nearest to the query"
--- hint
Assign with `argmin` over the (n, k) distance matrix. To search, sort the centroids by distance to `q`, concatenate the first `nprobe` lists, and sort those candidates by distance.
:::

:::quiz
Q: In an IVF index, what happens as you increase nprobe?
+ Recall goes up and so does query time
- Recall goes down and queries get faster
- Nothing changes
E: Searching more lists finds more true neighbours but scans more vectors.

Q: How do you measure the quality of an approximate nearest-neighbour index?
+ Its recall@k against an exact search
- The training loss of the embedding model
- The number of vectors stored for each document
E: ANN quality is how many of the true neighbours it returns, at what cost. Measure latency and memory alongside it.

Q: You switch to a new embedding model. What must you do with the existing index?
+ Embed all the documents again with the new model
- Nothing; similarity is model-independent, so old and new vectors can be mixed freely
- Only re-embed new documents
E: Each model defines its own vector space, so vectors from different models can't be compared.

Q: About how much memory do 100 million float32 vectors of dimension 768 take? (GB)
= 307.2
E: 10⁸ × 768 × 4 bytes ≈ 3.07 × 10¹¹ bytes ≈ 307 GB, which is why product quantisation matters.
:::
