---
id: knowledge-graphs
title: Knowledge Graphs and Their Embeddings
summary: Facts stored as triples, and what knowledge graphs are used for. Completing them with embedding models (TransE, DistMult, ComplEx, RotatE) and relational GNNs, training with corrupted triples, evaluating with filtered ranking metrics, a famous benchmark leak, and how knowledge graphs and language models work together, including GraphRAG.
minutes: 26
xp: 100
tags: knowledge-graphs, transe, link-prediction, graphrag, embeddings
added: 0.5.0
---

A **knowledge graph** stores facts as **triples**: (head, relation, tail). For example:

- (Marie Curie, *won*, Nobel Prize in Physics)
- (Paris, *capital of*, France)
- (aspirin, *treats*, headache)

The entities are the nodes, and each triple is a directed edge labelled with its relation. Unlike the graphs of the previous lessons, there are many kinds of edge, and the kind is the whole point.

Large public examples include **Wikidata**, with more than 100 million items, and DBpedia, which is extracted from Wikipedia. Google's Knowledge Graph powers the fact panels beside search results. Companies build product graphs (this phone *is compatible with* that charger), and biomedical graphs link drugs, genes, diseases and side effects. Knowledge graphs are queried with languages such as SPARQL, for the RDF standard, and Cypher, for property graph databases.

## Completing the graph

Knowledge graphs are always incomplete. In 2014, Google researchers found that about 70% of the people in Freebase, then a major public graph, had no recorded place of birth. **Knowledge graph completion** predicts missing facts: given the query (Marie Curie, *born in*, ?), rank every entity as a candidate answer. It is link prediction with typed edges.

## Embedding models

The classic approach gives every entity a vector $\mathbf{e}$ and every relation its own parameters, and defines a score $f(h, r, t)$ that should be high for true triples and low for false ones.

**TransE** (2013) treats each relation as a *translation*: if the triple is true, then $\mathbf{e}_h + \mathbf{r} \approx \mathbf{e}_t$. Its score is minus the distance:

$$f(h, r, t) = -\lVert \mathbf{e}_h + \mathbf{r} - \mathbf{e}_t \rVert$$

It is simple and surprisingly effective, but the geometry has limits:

- **One-to-many relations.** If (Marie Curie, *won*, physics prize) and (Marie Curie, *won*, chemistry prize) are both true, both prizes are pushed towards the same point.
- **Symmetric relations.** If $\mathbf{h} + \mathbf{r} \approx \mathbf{t}$ and $\mathbf{t} + \mathbf{r} \approx \mathbf{h}$, adding the two gives $\mathbf{r} \approx \mathbf{0}$, so the relation *married to* would put every couple at a single point.

Later models fix these limits with richer relation parameters:

- **DistMult** (2015) scores with a three-way product, $\sum_k h_k r_k t_k$. The score is the same when head and tail swap, so it can model *married to*, but it can't tell (parent, *parent of*, child) from (child, *parent of*, parent).
- **ComplEx** (2016) uses complex-valued vectors and conjugates the tail, $\text{Re}\big(\sum_k h_k r_k \bar{t}_k\big)$. This breaks the symmetry when needed.
- **RotatE** (2019) makes each relation a *rotation* in the complex plane: every coordinate of $\mathbf{r}$ has length 1, and a true triple satisfies $\mathbf{t} \approx \mathbf{h} \circ \mathbf{r}$, an elementwise product. A rotation by 180° applied twice brings you back, which models symmetry. Rotations can be undone, which models inverse relations, and they add up, which models composition, as in "my mother's husband is my father".

| Model | Symmetric | Antisymmetric | Inverse | Composition |
|---|---|---|---|---|
| TransE | no | yes | yes | yes |
| DistMult | yes | no | no | no |
| ComplEx | yes | yes | yes | no |
| RotatE | yes | yes | yes | yes |

Graph neural networks apply too. The **relational GCN** (R-GCN, 2018) passes messages with a separate weight matrix for each relation type. It then scores triples from the resulting entity vectors, often with DistMult. Message passing lets an entity's vector draw on its neighbourhood, which helps entities with few facts of their own.

## Training with corrupted triples

A knowledge graph contains only true facts, so the negatives have to be invented. The standard trick **corrupts** each true triple by replacing its head or its tail with a random entity: (Marie Curie, *won*, Eiffel Tower). Training then pushes the true triple's score above the corrupted ones', either with a margin loss or by treating each query as a classification over all entities with a softmax. Scoring every entity at once, called *1-N scoring*, is often the strongest option when the number of entities allows it.

Two refinements matter in practice:

- **Harder negatives.** Random corruptions are mostly absurd and quickly become too easy. *Self-adversarial sampling*, introduced with RotatE, weights each negative by how plausible the current model finds it.
- **False negatives.** A corrupted triple might be true but missing from the graph, since the graph is incomplete. Training treats it as false anyway, which is one reason scores are noisy.

## Evaluating with filtered ranking

For each test triple $(h, r, t)$, score every entity as the tail and find the **rank** of the true one. Repeat with the head replaced. Then report:

- **Mean reciprocal rank (MRR):** the average of $1/\text{rank}$. A rank of 1 scores 1, a rank of 2 scores 0.5, and very poor ranks score almost nothing.
- **Hits@k:** the share of test triples whose true answer ranks in the top $k$, usually with $k$ = 1, 3 or 10.

Queries often have several correct answers, which creates a problem. Suppose the test triple is (Marie Curie, *won*, chemistry prize), and the model puts the physics prize first and the chemistry prize second. The model did nothing wrong, since both are true, yet the raw rank is 2. The **filtered** setting removes every *other* known true answer (from the training, validation and test sets) before ranking, so the filtered rank here is 1. Filtered metrics are the standard.

Ties need care too. A broken model that gives every entity the same score must not be credited with rank 1. Sound evaluation counts ties against the model, or averages over the tied positions. A 2020 re-evaluation found that some published models gave many candidates identical scores, and that a lenient tie rule had inflated their results.

## A benchmark that leaked

For years, the standard benchmarks were **FB15k** (from Freebase) and **WN18** (from WordNet). Then researchers noticed that many test triples had their inverse in the training set: with (dog, *hypernym of*, puppy) in training, the test triple (puppy, *hyponym of*, dog) is trivial. A simple rule that just looks for the inverse of each test triple matched the best models of the day. The cleaned-up versions, **FB15k-237** and **WN18RR**, remove those inverse pairs, and they are the ones to use.

A follow-up study found something else familiar from the recommender lessons: old models such as RESCAL, retrained with modern training recipes, rivalled newer ones. Much of the reported progress had come from better training rather than better models.

## Knowledge graphs and language models

Language models store a huge number of facts in their weights, but they can't cite a source, are hard to update, and sometimes invent facts. Knowledge graphs are the opposite: explicit, editable, auditable, and patchy. The two complement each other:

- **Grounding.** Retrieval-augmented generation can retrieve facts or small subgraphs about the entities in a question and put them in the prompt. *Entity linking* connects the mentions in a text ("Curie", "she") to entries in the graph.
- **Building graphs.** Language models are good at extracting (head, relation, tail) triples from documents, which makes building a graph far cheaper than doing it by hand.
- **Querying.** A language model can translate a natural-language question into SPARQL or Cypher, so answers come from the database rather than from memory.
- **GraphRAG** (Microsoft, 2024) combines these ideas. An LLM extracts entities and relations from a document collection into a graph. A community-detection algorithm groups the graph into clusters, and the LLM writes a summary of each. Broad questions such as "what are the main themes in these reports?" are then answered from the community summaries. Ordinary chunk retrieval struggles with such questions, because no single chunk contains the answer. The cost is a large, LLM-heavy indexing step.

:::exercise
id: kg-transe-eval
title: Scoring and ranking with TransE
--- prompt
Write three functions with NumPy:

- `transe_scores(E, R, h, r)`: `E` holds one entity vector per row and `R` one relation vector per row. Return the TransE score of **every** entity as the tail of the query `(h, r, ?)`: minus the distance between `E[h] + R[r]` and the entity's vector.
- `filtered_rank(scores, true_tail, known_tails)`: return the rank of `true_tail` (1 is best). First ignore every entity in `known_tails` other than `true_tail` itself, since those are other correct answers. **Ties count against the model**: any remaining entity whose score is greater than *or equal to* the true tail's ranks above it.
- `mrr_and_hits(ranks, k=10)`: return the mean reciprocal rank and the share of ranks that are at most `k`, as a pair of floats.
--- starter
import numpy as np


def transe_scores(E, R, h, r):
    return np.linalg.norm(E[h] + R[r] - E, axis=1)


def filtered_rank(scores, true_tail, known_tails):
    return int(1 + np.sum(scores > scores[true_tail]))


def mrr_and_hits(ranks, k=10):
    ranks = np.asarray(ranks, dtype=float)
    return float(np.mean(1 / ranks)), float(np.mean(ranks <= k))
--- solution
import numpy as np


def transe_scores(E, R, h, r):
    E = np.asarray(E, dtype=float)
    return -np.linalg.norm(E[h] + R[r] - E, axis=1)


def filtered_rank(scores, true_tail, known_tails):
    scores = np.asarray(scores, dtype=float)
    keep = np.ones(len(scores), dtype=bool)
    keep[list(known_tails)] = False
    keep[true_tail] = False
    return int(1 + np.sum(scores[keep] >= scores[true_tail]))


def mrr_and_hits(ranks, k=10):
    ranks = np.asarray(ranks, dtype=float)
    return float(np.mean(1 / ranks)), float(np.mean(ranks <= k))
--- tests
import numpy as np

E = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
R = np.array([[1.0, 0.0]])
s = np.asarray(transe_scores(E, R, 0, 0), dtype=float)
assert s.shape == (5,), f"Expected one score per entity, got shape {s.shape}"
assert np.allclose(s, [-1, 0, -np.sqrt(2), -1, -1]), f"Expected [-1, 0, -1.414, -1, -1], got {np.round(s, 3)}. The score is minus the distance between E[h] + R[r] and each entity, so closer is better."

scores = np.array([0.1, 0.9, 0.5, 0.7])
assert filtered_rank(scores, 2, [2]) == 3, "With nothing else filtered, two entities score higher than the true tail, so its rank is 3"
assert filtered_rank(scores, 2, [1, 2]) == 2, "Entity 1 is another correct answer, so ignore it: the filtered rank is 2"
assert filtered_rank(np.full(5, 0.3), 0, [0]) == 5, "Ties count against the model: if every entity gets the same score, the true tail ranks last"
assert filtered_rank(np.array([0.2, 0.9, 0.9, 0.1]), 1, [1, 2]) == 1, "A tie with another known answer doesn't count, because that answer is filtered out"

mrr, hits = mrr_and_hits([1, 2, 10, 50], k=10)
assert np.isclose(mrr, (1 + 1 / 2 + 1 / 10 + 1 / 50) / 4) and np.isclose(hits, 0.75), f"Expected MRR 0.405 and Hits@10 0.75, got {mrr:.3f} and {hits:.3f}"

# A tiny graph of who visited which city. Entities: 0 Ada, 1 Ben, 2 Paris, 3 Rome, 4 Oslo.
E = np.array([[0.0, 0.0], [0.0, 2.0], [1.0, 0.05], [1.0, -0.1], [1.0, 2.0]])
R = np.array([[1.0, 0.0]])
known = {(0, 0): [2, 3], (1, 0): [4]}
test = [(0, 0, 3), (1, 0, 4)]
raw = [filtered_rank(transe_scores(E, R, h, r), t, [t]) for h, r, t in test]
filtered = [filtered_rank(transe_scores(E, R, h, r), t, known[(h, r)]) for h, r, t in test]
assert raw == [2, 1] and filtered == [1, 1], f"Expected raw ranks [2, 1] and filtered ranks [1, 1], got {raw} and {filtered}"
assert np.isclose(mrr_and_hits(raw)[0], 0.75) and np.isclose(mrr_and_hits(filtered)[0], 1.0), "Filtering stops the model being penalised for ranking Paris, another true answer, first"
--- hint
`np.linalg.norm(E[h] + R[r] - E, axis=1)` gives every distance at once: negate it. For the rank, build a boolean mask that drops the known answers and the true tail itself, then count how many of the remaining scores are `>=` the true tail's score.
:::

:::quiz
Q: In a 2D TransE model, e_h = (1, 2) and r = (3, −1). What is the score of a candidate tail with vector (4, 4)?
= -3 ~ 0.01
E: e_h + r = (4, 1), which is 3 away from (4, 4), so the score is −3.

Q: Why does TransE struggle with a symmetric relation such as *married to*?
+ It forces r ≈ 0, which puts each couple at a single point
- It can't store more than one relation, so that all of them share the same vector
- Symmetric relations have no tails
- Its vectors must have unit length
E: Both h + r ≈ t and t + r ≈ h have to hold. DistMult, ComplEx and RotatE can all represent symmetric relations.

Q: Why can't DistMult model *parent of*?
+ Its score is the same when head and tail swap
- It has too few parameters per entity to store a family
- It can't handle relations between two people at all
- Its scores are always negative
E: ComplEx breaks this symmetry by conjugating the tail's complex vector.

Q: The test triple is (France, *has city*, Lyon). The model ranks Paris first and Lyon second, and (France, *has city*, Paris) is in the training set. What is Lyon's filtered rank?
= 1
E: Paris is another known true answer, so it's removed before ranking. The model isn't penalised for it.

Q: The ranks of three test answers are 1, 4 and 2. What is the mean reciprocal rank?
= 0.583 ~ 0.005
E: (1 + 1/4 + 1/2) / 3 ≈ 0.583.

Q: What was wrong with the FB15k and WN18 benchmarks?
+ Many test triples had their inverse in training
- They contained no symmetric relations, which are hard
- Their test sets were larger than their training sets
- Every entity had exactly one relation to one other
E: A simple rule could answer those. FB15k-237 and WN18RR remove the inverse pairs and are the versions to use.

Q: What kind of question is GraphRAG designed for?
+ Broad questions about a whole collection of documents
- Questions about a single exact quote, which the graph stores word for word
- Arithmetic questions
- Questions that need no retrieval at all
E: No single chunk holds the answer to a global question, so chunk retrieval struggles. Community summaries cover the whole collection.
:::
