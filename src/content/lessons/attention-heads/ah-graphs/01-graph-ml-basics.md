---
id: graph-ml-basics
title: Graphs as Data
summary: Why so much data is really a graph, how to store one, the three levels of graph task, classic features such as degree, clustering and PageRank, the graph Laplacian, node embeddings from random walks, and how to split graph data without leaking the answer.
minutes: 26
xp: 100
tags: graphs, graph-ml, pagerank, laplacian, node2vec
added: 0.5.0
---

A **graph** is a set of **nodes** joined by **edges**. Once you start looking, graphs are everywhere:

- people and friendships in a social network;
- atoms and bonds in a molecule;
- junctions and roads in a map;
- papers and citations, or web pages and links;
- bank accounts and the payments between them;
- users and the items they bought: the graph behind the recommender lessons;
- entities and facts in a knowledge graph.

Images and text are graphs too, of a very regular kind: pixels on a grid, and words on a chain. That regularity is what convolutions and transformers exploit. General graphs have none of it: nodes come in no natural order, each node has a different number of neighbours, and two graphs can have completely different sizes. This module is about models that cope with that.

## Storing a graph

There are three common representations:

- **Adjacency matrix** $A$: an $n \times n$ matrix with $A_{ij} = 1$ when nodes $i$ and $j$ are linked. It is symmetric for an undirected graph, and can hold weights instead of ones. It is convenient for maths, but wasteful in memory: a social network with a billion users, each with a few hundred friends, would need $10^{18}$ entries that are almost all zero.
- **Edge list**: one pair of node ids per edge. Graph libraries such as PyTorch Geometric store a $2 \times |E|$ array of indices, alongside an $n \times d$ matrix $X$ of node features and, optionally, edge features.
- **Adjacency lists** (or the compressed sparse row format): each node's list of neighbours, for fast lookups.

A node's **degree** is its number of neighbours, and $D$ is the diagonal matrix of degrees. Real networks usually have **heavy-tailed** degree distributions: most nodes have a few links, and a few hubs have an enormous number.

Graphs come in several flavours. Edges can be **directed** (follows, citations) or undirected (friendships), and **weighted** or not. A **bipartite** graph has two kinds of node, with edges only between kinds, such as users and items. A **heterogeneous** graph has several node and edge types, such as authors, papers and venues. A **dynamic** graph has timestamped edges.

## The numbering doesn't matter

The ids given to nodes are arbitrary. Renumbering them shuffles the rows and columns of the adjacency matrix: $A$ becomes $PAP^\top$ for a permutation matrix $P$. The graph itself hasn't changed, so neither should the answers:

- a prediction about the **whole graph** must not change at all (**permutation invariance**);
- predictions about **each node** must stay the same, just listed in the new order (**permutation equivariance**).

Flattening the adjacency matrix into an ordinary neural network fails both tests, and can't handle graphs of different sizes. Sums, means and maxima over a node's neighbours don't depend on the order of the neighbours. They are the building block of the graph neural networks in the next lesson.

## Three levels of task

- **Node level:** predict something about each node, such as the topic of a paper in a citation network, whether an account is a bot or a fraudster, or the function of a protein in an interaction network. The setting is often *semi-supervised*: one large graph with only a few labelled nodes.
- **Edge level (link prediction):** predict whether two nodes are, or will be, linked. Friend suggestions, recommendations, drug–target interactions and completing a knowledge graph are all link prediction.
- **Graph level:** predict a property of a whole graph, such as whether a molecule is toxic or how well it dissolves. Generating new graphs, for example candidate drug molecules, belongs here too.

There are unsupervised tasks as well, such as **community detection**: finding groups of nodes that are densely linked to each other and sparsely linked to the rest.

## Classic hand-crafted features

Before graph neural networks, graph problems were solved by computing features and feeding them to an ordinary model, such as gradient-boosted trees. These features remain strong baselines and useful extra inputs.

**For nodes:**

- **Degree.**
- **Clustering coefficient:** of all the pairs of a node's neighbours, the share that are linked to each other. Do my friends know each other?
- **Centrality:** *betweenness* is the share of shortest paths between other nodes that pass through this node, which picks out brokers and bridges. *Closeness* is based on the average distance to everyone else. *Eigenvector centrality* calls a node important if its neighbours are important. PageRank, below, is a refinement of that idea.

**For pairs of nodes**, the classic link-prediction scores are:

- **common neighbours**;
- **Jaccard similarity**, which divides the common neighbours by all neighbours of either node;
- **Adamic–Adar**, where a shared neighbour counts for more when it has few other links: a mutual friend with 10 friends says more than a celebrity with 10 million followers;
- the **Katz index**, which counts the paths of every length between the two nodes, with longer paths discounted.

**For whole graphs**, there are counts of small subgraphs (*graphlets*) and the **Weisfeiler–Lehman** procedure. It repeatedly relabels every node by combining its own label with the multiset of its neighbours' labels, then compares the histograms of labels between graphs. It returns in the next lesson as the yardstick for how expressive graph neural networks can be.

The clustering coefficient of node $i$, with degree $k_i$, is

$$c_i = \frac{\text{links among the neighbours of } i}{k_i(k_i - 1)/2}$$

Matrix powers count it neatly. Entry $(A^3)_{ii}$ counts the walks of length 3 that start and end at $i$, and each triangle through $i$ gives two such walks, one in each direction. So node $i$ is in $(A^3)_{ii}/2$ triangles.

## PageRank

PageRank, Google's original ranking signal, imagines a **random surfer**. At each step, with probability $d$ (usually 0.85) the surfer follows a random link from the current page, and otherwise jumps to a page chosen uniformly at random. A page's PageRank is the long-run share of time the surfer spends there:

$$r_j = \frac{1-d}{n} + d \sum_{i \to j} \frac{r_i}{\text{out}(i)}$$

where $\text{out}(i)$ is the number of links leaving page $i$. In matrix form, $\mathbf{r} = \frac{1-d}{n}\mathbf{1} + d\,P^\top \mathbf{r}$, where $P$ divides each row of the adjacency matrix by that page's number of outgoing links.

**Power iteration** solves this: start with equal scores and apply the update until the scores stop changing. Each step shrinks the error by at least a factor of $d$, so with $d = 0.85$ about 140 steps reach a precision of $10^{-10}$, however large the web. The random jumps matter: they guarantee a single answer, because the surfer can never be trapped in a corner of the graph.

Two details need care:

- A **dangling** page has no outgoing links, so its row of $P$ is empty and its score would leak away. The usual fix treats it as linking to every page.
- **Personalised PageRank** jumps back to one chosen node, or a small set, instead of to a random page. The scores then measure how close every node is to that starting point. Twitter's "who to follow" service was built on this idea, and a version of it reappears in the next lesson as a cure for over-smoothing.

## The graph Laplacian

The **Laplacian** of a graph is $L = D - A$. Give every node a number $x_i$, a *signal* on the graph. Then

$$\mathbf{x}^\top L\, \mathbf{x} = \sum_{(i,j) \in E} (x_i - x_j)^2$$

so $L$ measures how much a signal changes across edges. It is small for a *smooth* signal, one where linked nodes have similar values. Some useful facts follow:

- $L$ is symmetric and positive semi-definite, so its eigenvalues are at least 0.
- A constant signal changes across no edge, so 0 is always an eigenvalue. In fact, the number of zero eigenvalues equals the number of connected components.
- The eigenvector of the second-smallest eigenvalue, the **Fiedler vector**, varies as slowly as possible over the graph, and splitting the nodes by its sign gives a good cut. **Spectral clustering** uses the first few eigenvectors as coordinates for each node and runs k-means on them.

The normalised Laplacian $I - D^{-1/2} A D^{-1/2}$ has eigenvalues between 0 and 2. Its eigenvectors act as the graph's Fourier modes, from smooth to rapidly varying, which is the starting point of *graph signal processing*. The graph convolutional network of the next lesson began as a cheap approximation to a smoothing filter in this frequency domain.

## Node embeddings from random walks

Before graph neural networks took over, the popular way to learn node vectors borrowed from word embeddings:

- **DeepWalk** (2014) runs many short random walks, treats each walk as a "sentence" of node ids, and trains word2vec's skip-gram model on them. Nodes that often appear near each other in walks get similar vectors.
- **node2vec** (2016) biases the walks with two parameters. One kind of walk stays close to home, like breadth-first search, and captures a node's local role, such as being a hub. The other wanders outwards, like depth-first search, and captures community membership.

These methods turn out to be implicitly factorising a matrix of walk co-occurrence statistics, much like the matrix factorisation of the recommender lessons. They also share its limits. Each node gets its own free vector in a lookup table, so:

- the model is **transductive**: a node added after training has no vector until you retrain;
- node features, such as a user's profile or a paper's text, are ignored;
- the number of parameters grows with the number of nodes.

Graph neural networks fix all three by computing each node's vector from its features and its neighbourhood, with weights shared by every node.

## Splitting graph data without leaking

Ordinary random splits assume independent examples. Graph data is connected by definition, so splitting it needs care:

- **Transductive** node classification keeps the whole graph visible during training, including the test nodes and their features, and hides only the test labels. The classic citation benchmarks (Cora, CiteSeer and PubMed) work this way. They are small, and results on them swing with the choice of split. The **Open Graph Benchmark** (2020) brought larger datasets with realistic splits.
- **Inductive** tasks test on nodes or graphs never seen during training, such as new users or new molecules.
- **Link prediction** must remove the held-out edges from the graph the model reads. Otherwise a model that passes messages along edges can simply see the answer. Evaluation ranks each true edge against many sampled non-edges, and easy, random negatives make every model look good.
- **Evolving graphs** should be split by time: train on edges before a date and test on later ones.
- **Molecules** are often split by *scaffold*, their core ring structure, so the test set holds genuinely new chemistry. Random splits overestimate how well a model generalises to new compounds.

:::exercise
id: graph-pagerank
title: PageRank and clustering coefficients
--- prompt
Write two functions with NumPy:

- `pagerank(A, d=0.85, tol=1e-10, max_iter=1000)`: `A[i, j] = 1` when page `i` links to page `j`. Build the transition matrix by dividing each row by its number of outgoing links. A page with no outgoing links should link to every page equally (including itself). Start from equal scores and repeat `r = d * P.T @ r + (1 - d) / n` until the scores change by less than `tol` in total (the sum of absolute changes), or `max_iter` steps have run. Return the scores.
- `local_clustering(A)`: for an undirected graph with no self-loops, return each node's clustering coefficient: the links among its neighbours divided by `k * (k - 1) / 2`, where `k` is its degree. Nodes with fewer than two neighbours get 0.
--- starter
import numpy as np


def pagerank(A, d=0.85, tol=1e-10, max_iter=1000):
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    P = A / np.maximum(A.sum(axis=1, keepdims=True), 1)
    r = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        r = d * P.T @ r + (1 - d) / n
    return r


def local_clustering(A):
    A = np.asarray(A, dtype=float)
    return np.zeros(A.shape[0])
--- solution
import numpy as np


def pagerank(A, d=0.85, tol=1e-10, max_iter=1000):
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    out = A.sum(axis=1)
    P = np.where(out[:, None] > 0, A / np.maximum(out, 1)[:, None], 1.0 / n)
    r = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        new = d * P.T @ r + (1 - d) / n
        if np.abs(new - r).sum() < tol:
            return new
        r = new
    return r


def local_clustering(A):
    A = np.asarray(A, dtype=float)
    k = A.sum(axis=1)
    triangles = np.diag(A @ A @ A) / 2
    pairs = k * (k - 1) / 2
    return np.where(pairs > 0, triangles / np.maximum(pairs, 1), 0.0)
--- tests
import numpy as np

# A tiny web in which page 3 links nowhere.
A = np.array([
    [0, 1, 1, 0],
    [0, 0, 1, 0],
    [1, 0, 0, 1],
    [0, 0, 0, 0],
])
r = np.asarray(pagerank(A))
assert r.shape == (4,), f"Expected one score per page, got shape {r.shape}"
assert abs(r.sum() - 1) < 1e-8, f"The scores should sum to 1, but they sum to {r.sum():.4f}. A page with no links should spread its score over every page."

n = 4
out = A.sum(axis=1)
P = np.where(out[:, None] > 0, A / np.maximum(out, 1)[:, None], 1 / n)
exact = np.linalg.solve(np.eye(n) - 0.85 * P.T, np.full(n, 0.15 / n))
assert np.allclose(r, exact, atol=1e-8), f"Expected {np.round(exact, 4)}, got {np.round(r, 4)}"

half = np.asarray(pagerank(A, d=0.5))
exact_half = np.linalg.solve(np.eye(n) - 0.5 * P.T, np.full(n, 0.5 / n))
assert np.allclose(half, exact_half, atol=1e-8), "Use the damping factor d that the function receives"

star = np.zeros((6, 6))
star[1:, 0] = 1
star[0, 1:] = 1
rs = np.asarray(pagerank(star))
assert rs[0] > 0.4 and np.allclose(rs[1:], rs[1]), "In a star, the hub should rank first and the five leaves should tie"

G = np.zeros((5, 5))
for i, j in [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]:
    G[i, j] = G[j, i] = 1
c = np.asarray(local_clustering(G), dtype=float)
assert np.allclose(c, [1, 1, 1 / 3, 0, 0]), f"Expected [1, 1, 0.333, 0, 0], got {np.round(c, 3)}"
--- hint
For dangling pages, replace the empty row of `P` with `1 / n` in every column: `np.where(out[:, None] > 0, A / out[:, None], 1 / n)` (guard the division). For clustering, `np.diag(A @ A @ A) / 2` counts the triangles through each node.
:::

:::quiz
Q: You renumber the nodes of a molecule's graph. What should happen to a model's prediction of the molecule's toxicity?
+ Nothing: a graph-level prediction must be invariant to the numbering
- It should be renumbered in the same way
- It should be averaged over every possible numbering
- It changes, because the adjacency matrix changed
E: The molecule is the same, so the answer must be too. Node-level predictions are reordered along with the nodes instead.

Q: A node has 4 neighbours, and 2 pairs of those neighbours are linked to each other. What is its clustering coefficient?
= 0.333 ~ 0.01
E: Four neighbours make 4 × 3 / 2 = 6 pairs, and 2 of them are linked: 2/6 ≈ 0.333.

Q: With damping d = 0.85, each step of PageRank's power iteration shrinks the error by a factor of 0.85. About how many steps shrink the error by a factor of a million?
= 85 ~ 3
E: 0.85^k = 10^-6 gives k = ln(10^-6) / ln(0.85) ≈ 85, whatever the size of the graph.

Q: What does the number of zero eigenvalues of a graph's Laplacian tell you?
+ How many connected components the graph has
- How many triangles the graph contains
- The largest degree in the graph
- How many edges must be cut to split the graph
E: Each component carries its own constant signal, which changes across no edge, giving one zero eigenvalue per component.

Q: Why can't DeepWalk or node2vec embed a node added after training?
+ A node's vector is a free parameter, so a new node has none
- Random walks can't visit new nodes, because the walks were all drawn before training
- Skip-gram only works for text
- The embeddings are normalised to unit length
E: These shallow embeddings are transductive. Graph neural networks compute vectors from features and neighbourhoods instead, so they can embed new nodes.

Q: You evaluate link prediction by holding out 10% of the edges. What must you also do?
+ Remove the held-out edges from the graph the model reads during training
- Remove the nodes at both ends of each held-out edge
- Add the held-out edges twice so the model notices them
- Shuffle the node ids
E: Otherwise message passing along the very edges you are trying to predict leaks the answer.
:::
