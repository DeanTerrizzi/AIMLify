---
topic: graphs
---

:::problem
id: graph-degree-normalisation
title: Why Normalise by Degree?
difficulty: 1
tags: gnns, message passing, normalisation
source: AIMLify
added: 0.5.0
--- prompt
A simple GNN layer sets each node's new features to the **sum** of its neighbours' features. In a social graph, some users have 5 friends and some 5,000. What goes wrong, and what is the usual fix?
--- choices
+ High-degree nodes get features thousands of times larger, which destabilises training; normalise by degree (a mean, or the symmetric normalisation GCNs use)
- Nothing: sums work the same at every degree
- Low-degree nodes get larger features
- The layer can't be computed for high-degree nodes
--- hint
How big is a sum of 5,000 vectors compared with a sum of 5?
--- solution
Unnormalised sums scale with degree, so a few hubs dominate and their activations explode with depth. Averaging, or dividing by $\sqrt{d_i d_j}$ as GCNs do, keeps scales comparable. Sums aren't always wrong, though: they keep information about neighbourhood size that a mean throws away, which matters for telling graph structures apart.
:::

:::problem
id: graph-k-hops
title: How Far Can a GNN See?
difficulty: 1
tags: gnns, receptive field
source: AIMLify
added: 0.5.0
--- prompt
A message-passing GNN has 3 layers. Which nodes can influence a given node's final representation?
--- choices
+ Nodes within 3 hops of it
- Only its direct neighbours
- Every node in the graph
- Nodes exactly 3 hops away
--- hint
Each layer passes information one edge further.
--- solution
After $k$ layers, each node's representation depends on its $k$-hop neighbourhood. That's why depth matters for tasks that need long-range information, and why deep GNNs run into over-smoothing and over-squashing as that neighbourhood grows to cover most of the graph.
:::

:::problem
id: graph-sampled-neighbourhood
title: Sampling Neighbours in GraphSAGE
difficulty: 2
tags: graphsage, sampling, scalability
answer: 1 + 25 + 25*10
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
A 2-layer GraphSAGE model samples 25 neighbours at the first hop and 10 neighbours of each of those at the second hop. How many nodes, at most, are involved in computing one target node's embedding, including the target itself?
--- hint
Target, plus its sampled neighbours, plus their sampled neighbours.
--- solution
$1 + 25 + 250 = 276$ at most (fewer if neighbourhoods overlap). Without sampling, in a graph where nodes have 100 neighbours on average, two hops would touch about 10,000 nodes per target, and hub nodes far more. Fixed fan-outs bound the cost per target, which is what makes mini-batch training on huge graphs possible.
:::

:::problem
id: graph-wl-limit
title: Two Triangles or a Hexagon?
difficulty: 3
tags: expressiveness, weisfeiler-lehman, gnns
source: Classic
added: 0.5.0
--- prompt
Graph A is two separate triangles. Graph B is a single 6-cycle. Every node in both has degree 2 and identical features. What does a standard message-passing GNN produce for them?
--- choices
+ Identical graph representations, because every node sees the same thing at every layer; adding features such as cycle counts or random node identifiers can tell them apart
- Different representations, because the graphs aren't isomorphic
- An error, because the graphs have different numbers of components
- Random representations
--- hint
What does each node receive from its neighbours at layer 1, layer 2, and so on?
--- solution
Every node has two neighbours that look exactly like itself, so every message and update is the same in both graphs, forever. This is the 1-Weisfeiler–Lehman limit: message-passing GNNs can't distinguish graphs that colour refinement can't. In chemistry, telling a ring of six from two rings of three matters, which is why structural features and more expressive architectures were developed.
:::

:::problem
id: graph-heterophily
title: When Neighbours Are Different
difficulty: 3
tags: heterophily, gnns, fraud
source: AIMLify
added: 0.5.0
--- prompt
In a payments graph, fraudsters mostly connect to ordinary users, not to each other. A GCN that averages neighbours' features performs worse than a model that ignores the graph. Why, and what helps?
--- choices
+ The GCN assumes linked nodes are similar (homophily); here they aren't, so averaging blurs fraudsters into their victims. Keep a node's own features separate from the aggregate, use other aggregations or higher-order neighbourhoods
- GCNs can't handle large graphs
- The graph has too few edges
- Fraud labels are always noisy
--- hint
What does averaging do to a node whose neighbours all belong to the other class?
--- solution
Averaging is a smoothing operation, and smoothing helps only when neighbours share labels. Under heterophily, it erases the signal. Architectures that concatenate self and neighbour representations with separate weights, use attention, or look at two-hop neighbours (who may be similar to the node again) cope much better.
:::

:::problem
id: graph-transductive
title: Transductive or Inductive?
difficulty: 2
tags: graph learning, inductive learning, embeddings
source: AIMLify
added: 0.5.0
--- prompt
A marketplace learns a free embedding vector for each seller from the seller graph (as node2vec does). New sellers join every day. What's the problem, and what kind of model avoids it?
--- choices
+ Free per-node embeddings exist only for nodes seen in training, so new sellers have none; an inductive GNN computes embeddings from features and neighbours, so it works for new nodes
- Embeddings can't be computed for graphs with more than a million nodes
- New sellers must wait a year before getting recommendations
- Inductive models need retraining for every new node
--- hint
Is the embedding a function of the node's data, or a lookup table?
--- solution
A lookup-table embedding is transductive: it's learned for a fixed set of nodes. GraphSAGE-style models learn a function from a node's features and neighbourhood to an embedding, so a new seller gets one immediately, as soon as they have features or a few edges.
:::

:::problem
id: graph-link-negatives
title: Too-Easy Link Prediction
difficulty: 3
tags: link prediction, evaluation, negative sampling
source: AIMLify
added: 0.5.0
--- prompt
A link prediction model reaches an AUC of 0.99 when telling held-out edges from random pairs of nodes. In production, ranking candidate friends for each user, it's mediocre. Why?
--- choices
+ Random node pairs are almost always far apart and trivially unlinked; production asks the model to rank plausible candidates against each other, so evaluate by ranking each true edge against hard negatives such as friends of friends
- AUC can't be computed for link prediction
- The model overfits the test edges
- Production graphs have no structure
--- hint
How hard is it to tell that two random users in a huge network aren't friends?
--- solution
In a sparse graph, almost any feature (degree, common neighbours) separates real edges from random pairs. The real task is ranking among nearby nodes, which is much harder. Ranking metrics against many sampled candidates, including hard negatives from the local neighbourhood, give numbers that track production quality.
:::

:::problem
id: graph-pagerank-teleport
title: Why PageRank Teleports
difficulty: 2
tags: pagerank, random walks, markov chains
source: Classic
added: 0.5.0
--- prompt
PageRank's random surfer follows a random outgoing link with probability $d$ (usually 0.85) and jumps to a random page with probability $1 - d$. Why the jump?
--- choices
+ It guarantees a unique stationary distribution: without it, the surfer can get stuck in pages with no exits or in closed loops, and the ranking would depend on the start
- It makes the algorithm faster by skipping pages
- It removes spam pages
- It gives every page the same score
--- hint
What happens to a surfer who reaches a page with no outgoing links, or a group of pages that only link to each other?
--- solution
Teleporting makes the Markov chain irreducible and aperiodic, so power iteration converges to a unique distribution from any start. Pages with no outgoing links are handled by treating them as linking to every page. The damping factor also limits how much rank can pile up inside link farms.
:::

:::problem
id: graph-transe-one-to-many
title: Where TransE Struggles
difficulty: 3
tags: knowledge graphs, embeddings, transe
source: AIMLify
added: 0.5.0
--- prompt
TransE scores a triple (head, relation, tail) as plausible when $h + r \approx t$. Which kind of relation does it handle badly?
--- choices
+ One-to-many relations such as (country, has city, ?), because all the different tails would have to sit at the same point $h + r$
- One-to-one relations such as (country, capital, ?)
- Relations with few training triples
- Relations between entities of the same type
--- hint
If France has many cities, where must all their embeddings be?
--- solution
For $h + r \approx t$ to hold for many tails, those tails must cluster around one point, which makes the cities indistinguishable in that relation. Symmetric relations have a similar problem ($r$ must be near zero). Models such as TransH, RotatE and ComplEx give relations more freedom, through projections, rotations or complex numbers.
:::

:::problem
id: graph-filtered-rank
title: Filtered Rank in Knowledge Graph Completion
difficulty: 2
tags: knowledge graphs, evaluation, mrr
answer: 1/3
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
For the query (Ada, speaks, ?), the test answer is "French", which the model ranks 5th among all entities. Two of the four entities ranked above it, "English" and "German", are also true answers from the training data. What is the filtered reciprocal rank?
--- hint
Filtering removes other true answers before ranking.
--- solution
Removing the two other true answers moves French from rank 5 to rank 3, so the reciprocal rank is $1/3$ instead of $1/5$. Without filtering, a model is penalised for ranking correct answers highly, which distorts comparisons between models.
:::

:::problem
id: graph-readout
title: From Nodes to a Whole Graph
difficulty: 2
tags: graph classification, readout, pooling
source: AIMLify
added: 0.5.0
--- prompt
To predict a property of a whole molecule, a GNN combines its node embeddings into one vector. Why might summing them work better than averaging for predicting a molecule's mass-like properties?
--- choices
+ A sum grows with the number of atoms, so it keeps information about size that a mean throws away
- A sum is cheaper to compute
- Means can't be differentiated
- A sum makes the result independent of the graph
--- hint
What is the mean of the node embeddings of a molecule and of two copies of it?
--- solution
The mean of two identical copies of a molecule equals the mean of one, so mean pooling can't tell them apart, but properties like mass double. Sum pooling preserves counts, which is also why GIN uses sums. For size-independent properties, means or attention pooling can be better, and some models use several readouts together.
:::

:::problem
id: graph-oversquashing-fixes
title: Fixing Over-Squashing
difficulty: 3
tags: over-squashing, graph transformers, rewiring
source: AIMLify
added: 0.5.0
--- prompt
A task needs information from nodes 10 hops apart, but signals from distant nodes are squeezed through a few edges and fixed-size vectors. Which change addresses this most directly?
--- choices
+ Add shortcut connections: rewire the graph, add a virtual node linked to every node, or use a graph transformer that attends across all nodes
- Add more message-passing layers
- Reduce the hidden dimension
- Use mean aggregation instead of sum
--- hint
More layers increase the reach but not the width of the bottleneck.
--- solution
Over-squashing is a bottleneck in the graph's structure, not a lack of depth: exponentially many distant nodes must pass through a few edges. Shortcuts widen the bottleneck. Graph transformers do it fully, at a cost quadratic in the number of nodes, and need positional encodings to know the graph structure at all.
:::

:::problem
id: graph-laplacian-pe
title: Positional Encodings for Graphs
difficulty: 4
tags: graph transformers, positional encodings, laplacian
source: AIMLify
added: 0.5.0
--- prompt
Graph transformers often use eigenvectors of the graph Laplacian as positional encodings. What subtlety must they handle?
--- choices
+ Eigenvectors are only defined up to sign (and up to rotation when eigenvalues repeat), so the model must not depend on an arbitrary choice; random sign flips in training or sign-invariant architectures handle it
- Laplacian eigenvectors are always the same for every graph
- They can only be computed for trees
- They make the model depend on node ordering
--- hint
If $v$ is an eigenvector, so is $-v$.
--- solution
A solver returns $v$ or $-v$ arbitrarily, so the same graph can get different encodings. Training with random sign flips teaches the model to ignore the sign; architectures such as SignNet build in the invariance. Repeated eigenvalues are worse: any rotation within the eigenspace is valid, which needs basis-invariant methods.
:::

:::problem
id: graph-batching
title: Batching Many Small Graphs
difficulty: 2
tags: graph neural networks, mini-batching, implementation
source: AIMLify
added: 0.5.0
--- prompt
How do graph learning libraries usually put 64 molecules of different sizes into one mini-batch?
--- choices
+ As one big graph made of 64 disconnected pieces, with a vector recording which graph each node belongs to, used for pooling
- By padding every molecule to the size of the largest
- By processing the molecules one at a time
- By merging all molecules into one connected graph
--- hint
Message passing never crosses between disconnected components.
--- solution
Stacking the graphs as disconnected components of one big sparse adjacency matrix needs no padding, and message passing keeps them separate automatically. The batch vector tells pooling which nodes to combine into each graph's representation.
:::

:::problem
id: graph-design-fraud-rings
title: Finding Fraud Rings in a Payment Graph
difficulty: 4
tags: system design, graph learning, fraud detection
source: Design case
added: 0.5.0
--- prompt
A payments company sees organised fraud: groups of accounts that share devices, addresses and cards, and move money between themselves before cashing out. Design a system that uses the graph of accounts and their shared attributes to catch these rings. Cover the graph, features, model, labels, serving and evaluation.
--- hint
The entities that link accounts (devices, cards, addresses) can be nodes too.
--- hint
Fraud labels arrive weeks later, and fraudsters adapt.
--- solution
**Graph.** A heterogeneous graph: accounts, devices, cards, addresses, IP ranges as nodes; "uses", "sends money to" as edges with timestamps. Build it so it can be queried as of any moment, to avoid using future links in training.

**Features.** Per account: age, activity, verification status. From the graph: number of accounts sharing each device or card, size of the connected component through shared attributes, fraction of known fraudsters within two hops, money-flow patterns (fast in-and-out), community detection outputs.

**Model.** Start with gradient boosting on graph features, a strong and explainable baseline. Add a heterogeneous GNN (relation-specific message passing, sampled neighbourhoods) to learn patterns the features miss. Under heterophily (fraudsters linking to victims), keep self and neighbour representations separate.

**Labels.** Chargebacks and investigator decisions, which arrive late and cover only caught fraud: train with label delays in mind, and use investigators' review of flagged clusters to collect labels at the ring level.

**Serving.** Score new accounts and transactions in near real time with precomputed graph features updated by streaming; flag whole connected clusters for review, not single accounts.

**Evaluation.** Time-based splits, precision at the investigators' daily capacity, money caught, and how quickly new rings are found. Monitor for adaptation, such as rings spreading over more devices.
:::

:::problem
id: graph-code-pagerank
title: PageRank by Power Iteration
difficulty: 3
tags: pagerank, power iteration, numpy
source: Classic
added: 0.5.0
--- prompt
Write `pagerank(A, d=0.85, iters=100)`. `A` is an $n \times n$ NumPy array with `A[i, j] = 1` if page `i` links to page `j`. Start from the uniform distribution and repeat `iters` times: each page passes a share $d$ of its rank equally along its outgoing links, a page with no outgoing links spreads its share $d$ equally over **all** pages, and every page also receives $(1 - d)/n$. Return the rank vector (it sums to 1).
--- starter
import numpy as np

def pagerank(A, d=0.85, iters=100):
    # TODO: pages with no outgoing links leak rank, so the total shrinks
    n = len(A)
    out = A.sum(axis=1)
    r = np.ones(n) / n
    for _ in range(iters):
        r = (1 - d) / n + d * (A / np.maximum(out, 1)[:, None]).T @ r
    return r
--- reference
import numpy as np

def pagerank(A, d=0.85, iters=100):
    A = np.asarray(A, dtype=float)
    n = len(A)
    out = A.sum(axis=1)
    P = np.where(out[:, None] > 0, A / np.maximum(out, 1)[:, None], 1.0 / n)
    r = np.ones(n) / n
    for _ in range(iters):
        r = (1 - d) / n + d * P.T @ r
    return r
--- tests
import numpy as np
cycle = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
assert np.allclose(pagerank(cycle), 1 / 3), "A cycle ranks every page equally"
A = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0]])
r = pagerank(A)
assert abs(r.sum() - 1) < 1e-9
assert np.argmax(r) == 2, "Page 2 receives links from three pages"
D = np.array([[0, 1, 0], [0, 0, 0], [1, 1, 0]])
r = pagerank(D)
assert abs(r.sum() - 1) < 1e-9, "A page with no outgoing links must not leak rank"
n = 3
P = np.array([[0, 1, 0], [1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0]])
exact = np.linalg.solve(np.eye(n) - 0.85 * P.T, np.full(n, 0.15 / n))
assert np.allclose(r, exact), "Matches solving the linear system directly"
--- hint
Build a transition matrix whose rows sum to 1: divide each row by its number of links, and replace empty rows with $1/n$ everywhere.
--- hint
Each step: `r = (1 - d) / n + d * P.T @ r`.
--- solution
PageRank is the stationary distribution of a random walk that follows links with probability $d$ and teleports with probability $1 - d$. Pages without links ("dangling" pages) must send their rank somewhere, or the total leaks away each step and the ranks no longer form a distribution. Power iteration converges geometrically at rate $d$, so 100 iterations is ample; on web-scale graphs the matrix is kept sparse.
:::

:::problem
id: graph-code-wl
title: Weisfeiler–Lehman Colour Refinement
difficulty: 3
tags: weisfeiler-lehman, graph isomorphism, expressiveness
source: Classic
added: 0.5.0
--- prompt
Write `wl_signature(adj, iters=3)`. `adj` is a list where `adj[v]` is the list of node `v`'s neighbours. Give every node colour 0. Then repeat `iters` times: each node's new colour is `hash((its colour, tuple(sorted(its neighbours' colours))))`, computed for all nodes from the previous colours. Return the sorted list of final colours. Two graphs with different signatures are certainly not isomorphic.
--- starter
def wl_signature(adj, iters=3):
    # TODO: degrees alone are only the first round of refinement
    return sorted(len(nbrs) for nbrs in adj)
--- reference
def wl_signature(adj, iters=3):
    colors = [0] * len(adj)
    for _ in range(iters):
        colors = [hash((colors[v], tuple(sorted(colors[u] for u in adj[v])))) for v in range(len(adj))]
    return sorted(colors)
--- tests
t1 = [[1], [0, 2], [1, 3, 5], [2, 4], [3], [2]]
t2 = [[1], [0, 2, 5], [1, 3], [2, 4], [3], [1]]
assert sorted(len(a) for a in t1) == sorted(len(a) for a in t2), "Same degrees"
assert wl_signature(t1) != wl_signature(t2), "Refinement tells these trees apart after two rounds"
perm = [4, 3, 0, 1, 5, 2]
relabelled = [[] for _ in t1]
for v, nbrs in enumerate(t1):
    relabelled[perm[v]] = sorted(perm[u] for u in nbrs)
assert wl_signature(relabelled) == wl_signature(t1), "Renumbering the nodes doesn't change the signature"
two_triangles = [[1, 2], [0, 2], [0, 1], [4, 5], [3, 5], [3, 4]]
hexagon = [[1, 5], [0, 2], [1, 3], [2, 4], [3, 5], [4, 0]]
assert wl_signature(two_triangles) == wl_signature(hexagon), "1-WL can't tell these apart, and neither can message-passing GNNs"
assert wl_signature([[1], [0]], iters=1) == [hash((0, (0,)))] * 2, "After one round, a node with one neighbour has the colour hash((0, (0,)))"
assert wl_signature(t1, iters=1) == wl_signature(t2, iters=1), "One round only sees each node's number of neighbours, and those agree"
--- hint
Compute all the new colours from the old ones, then replace the old list; don't update in place.
--- hint
Sorting the neighbours' colours makes the result independent of how neighbours are ordered.
--- solution
Colour refinement is message passing with an injective update: each node's colour encodes its own colour and the multiset of its neighbours' colours. After round $k$, a colour summarises the node's $k$-hop tree of neighbours. Message-passing GNNs are at most this powerful, which is why they also can't separate two triangles from a hexagon. (Python's `hash` of tuples of integers is deterministic, so signatures can be compared within a run.)
:::

:::problem
id: graph-assist-edge-split
title: The Assistant's Link Prediction Split
difficulty: 2
tags: link prediction, leakage, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for `split_edges(edges, test_frac, seed)` for an undirected graph. `edges` is a list of pairs `(u, v)`. It should shuffle the edges reproducibly with `random.Random(seed)`, hold out `round(test_frac * len(edges))` of them as test edges, and return `(msg, test)`, where `msg` lists the remaining edges **in both directions** for message passing.

The draft has two bugs. Find and fix them.
--- assistant
import random

def split_edges(edges, test_frac, seed):
    edges = list(edges)
    random.shuffle(edges)
    n_test = int(round(test_frac * len(edges)))
    test = edges[:n_test]
    msg = [(u, v) for u, v in edges if (u, v) not in test] + [(v, u) for u, v in edges]
    return msg, test
--- reference
import random

def split_edges(edges, test_frac, seed):
    edges = list(edges)
    random.Random(seed).shuffle(edges)
    n_test = int(round(test_frac * len(edges)))
    test = edges[:n_test]
    train = edges[n_test:]
    msg = [(u, v) for u, v in train] + [(v, u) for u, v in train]
    return msg, test
--- tests
edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i * j + i + j) % 3 != 0]
msg, test = split_edges(edges, 0.25, seed=1)
assert len(test) == round(0.25 * len(edges))
for u, v in test:
    assert (u, v) not in msg and (v, u) not in msg, "Test edges must not appear in the message-passing graph in either direction"
assert len(msg) == 2 * (len(edges) - len(test)), "Every training edge in both directions"
assert split_edges(edges, 0.25, seed=1) == (msg, test), "The same seed gives the same split"
assert split_edges(edges, 0.25, seed=2)[1] != test, "Another seed should hold out other edges"
--- hint
In an undirected graph, the edge $(u, v)$ is also stored as $(v, u)$. Which direction does the draft remove?
--- hint
Does the draft use `seed` anywhere?
--- solution
Two bugs:

1. **Reverse edges leak.** The draft removes each test edge in one direction but adds every edge reversed, so $(v, u)$ is still in the message-passing graph and the model can simply see the links it's asked to predict. Build both directions from the training edges only.
2. **The seed is ignored.** `random.shuffle` uses the global generator, so splits can't be reproduced and results can't be compared across runs. Use `random.Random(seed)`.

Leaking test edges into message passing is one of the most common mistakes in link prediction papers, and it inflates scores dramatically.
:::
