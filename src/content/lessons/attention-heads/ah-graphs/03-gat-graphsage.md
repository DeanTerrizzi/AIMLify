---
id: gat-graphsage
title: GraphSAGE, Graph Attention and Graph Transformers
summary: Scaling GNNs to graphs with billions of edges by sampling neighbourhoods (GraphSAGE and PinSage), learning how much each neighbour matters (GAT, and why GATv2 was needed), graph transformers and their positional encodings, how to choose a model, and where GNNs are used in practice.
minutes: 28
xp: 110
tags: graphsage, graph-attention, gat, graph-transformers, scalability
added: 0.5.0
---

The GCN of the previous lesson has two weaknesses. It trains on the whole graph at once, which is impossible when the graph has billions of edges. And it weights every neighbour by a fixed formula based only on degrees, however relevant or irrelevant that neighbour is. This lesson covers the two most influential fixes, GraphSAGE and graph attention, and then the graph transformers that followed.

## GraphSAGE: learning to aggregate

**GraphSAGE** (Hamilton, Ying and Leskovec, 2017) was designed to be *inductive*, embedding nodes that didn't exist during training, such as new users or new posts. Each layer computes

$$\mathbf{h}_v' = \sigma\Big(W \cdot \big[\,\mathbf{h}_v \,\|\, \text{agg}\{\mathbf{h}_u : u \in S(v)\}\,\big]\Big)$$

followed by scaling each vector to unit length. Here $\|$ means concatenation, and $S(v)$ is a **fixed-size random sample** of $v$'s neighbours. Three design choices stand out:

- **Concatenation, not averaging.** The node's own vector and the summary of its neighbours sit side by side, so the model can learn to weigh them differently. This helps on heterophilous graphs, where neighbours can be misleading.
- **A choice of aggregator.** The paper tried the mean, an LSTM over the neighbours in random order, and *max-pooling*, which passes each neighbour through a small network and takes the elementwise maximum.
- **Sampling.** A fixed number of neighbours per node keeps the cost of each node predictable, however many neighbours it really has.

## Training on huge graphs

Full-batch training needs every node's vector at every layer in memory at once. The mini-batch alternative picks a batch of target nodes and builds only the computation trees they need. With **neighbour sampling**, a two-layer model with fan-outs of 25 and 10, the settings in the GraphSAGE paper, needs at most 25 first-hop neighbours per target and 10 second-hop neighbours for each of those: 276 nodes per target, including itself, rather than an entire neighbourhood that can include a celebrity with millions of followers.

The cost still multiplies with depth: three layers with a fan-out of 10 can touch 1,111 nodes per target. This **neighbourhood explosion** is another reason GNNs stay shallow. Several approaches tame it:

- **PinSage** (Pinterest, 2018) ran a GraphSAGE-style model on a graph of 3 billion nodes and 18 billion edges to recommend pins. Instead of uniform samples, it defined each node's neighbourhood as the nodes most often visited by short random walks from it, which works like personalised PageRank. Each neighbour was weighted by its visit count.
- **Subgraph sampling** methods, such as Cluster-GCN and GraphSAINT, cut the graph into dense clusters or sample whole subgraphs, and train on one at a time with ordinary full-batch layers.
- **Precomputation** sidesteps the problem. Following SGC, compute the smoothed features $\hat{A}X, \hat{A}^2X, \dots$ once with sparse matrix products, then train an ordinary network on them in mini-batches, like tabular data.

## Graph attention networks

The **graph attention network (GAT)** (Veličković and colleagues, 2018) lets each node learn how much to listen to each neighbour. With $\mathbf{z}_i = W\mathbf{h}_i$, node $i$ scores each neighbour $j$, and itself, as

$$e_{ij} = \text{LeakyReLU}\big(\mathbf{a}^\top [\,\mathbf{z}_i \,\|\, \mathbf{z}_j\,]\big)$$

The scores are turned into weights with a softmax over the node's neighbourhood, and the new vector is the weighted sum of the neighbours' vectors:

$$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}(i) \cup \{i\}} \exp(e_{ik})}$$

$$\mathbf{h}_i' = \sigma\Big(\sum_{j \in \mathcal{N}(i) \cup \{i\}} \alpha_{ij}\, \mathbf{z}_j\Big)$$

This is transformer attention with a mask: each node attends only to its neighbours. Like transformers, GAT uses several **heads**, each with its own $W$ and $\mathbf{a}$. Hidden layers concatenate the heads' outputs, and the final layer averages them. The cost is one score per edge, so it scales with the number of edges, not the square of the number of nodes. Learned weights help when neighbours differ in relevance, and they let the model down-weight noisy or spurious edges.

## Static versus dynamic attention

GAT has a subtle flaw, pointed out by Brody, Alon and Yahav (2022). Split $\mathbf{a}$ into the half that multiplies $\mathbf{z}_i$ and the half that multiplies $\mathbf{z}_j$:

$$e_{ij} = \text{LeakyReLU}\big(\mathbf{a}_1^\top \mathbf{z}_i + \mathbf{a}_2^\top \mathbf{z}_j\big)$$

The first term is the same for every neighbour of $i$, and LeakyReLU only ever increases. So the neighbours are ranked by $\mathbf{a}_2^\top \mathbf{z}_j$ alone, and **every node ranks shared neighbours in the same order**. If one neighbour is the favourite of node $i$, it is the favourite of every node that can see it. GAT computes *static* attention. It can't express "node $i$ prefers $j$ while node $k$ prefers $m$" when all of them are neighbours.

**GATv2** fixes it by applying the nonlinearity before the final dot product:

$$e_{ij} = \mathbf{a}^\top\, \text{LeakyReLU}\big(W [\,\mathbf{h}_i \,\|\, \mathbf{h}_j\,]\big)$$

Now the query node and the neighbour interact inside the nonlinearity, so each node can have its own ranking: *dynamic* attention. GATv2 costs the same as GAT, and it is the better default. The exercise below shows the difference on a small graph.

## Graph transformers

Why restrict attention to edges at all? **Graph transformers** let every node attend to every other node, which deals with over-squashing and long-range interactions in one step. The price is quadratic cost, so they suit small and medium graphs such as molecules. Full attention, though, ignores the graph completely, so the structure has to be put back in some other way:

- **Laplacian positional encodings** give each node its entries in the first few eigenvectors of the graph Laplacian, the graph's version of the sinusoidal positions in a language transformer. Eigenvectors are only defined up to their sign, so training randomly flips their signs, or uses networks built to ignore the sign.
- **Random-walk encodings** give each node its probabilities of returning to itself after 1, 2, 3, … steps of a random walk. These reveal, for example, whether it sits on a triangle or a ring of six.
- **Attention biases** add a learned term to each attention score that depends on how far apart the two nodes are. Graphormer, which used shortest-path distances, won a large quantum chemistry challenge in 2021.

Hybrid designs such as **GraphGPS** combine local message passing with global attention in every layer, plus positional or structural encodings, and are strong on molecular benchmarks.

## Choosing a model

| Situation | A good first choice |
|---|---|
| A small or medium graph, few labels, linked nodes alike | GCN, or SGC as a fast baseline |
| A huge graph, or new nodes arriving after training | GraphSAGE with neighbour sampling |
| Neighbours differ in relevance, or some edges are noise | GATv2 |
| Graph classification where structure matters | GIN, with structural features |
| Long-range interactions in small graphs, such as molecules | A graph transformer with positional encodings |
| Mostly tabular data, with a graph on the side | Gradient-boosted trees on graph features such as degree, PageRank and neighbour averages |

The last row deserves emphasis. If each row of your data is an entity in a graph, aggregates of its neighbours' features fed to gradient-boosted trees are often a strong and cheap baseline, and a GNN has to beat it to earn its place.

## Graph neural networks in the wild

- **Fraud and abuse.** Payment networks and social platforms use GNNs to spot rings of accounts that look innocent one at a time but suspicious together.
- **Recommendations.** PinSage at Pinterest, and GNN-based retrieval at several large platforms, work on the graph of users and items.
- **Travel times.** Google Maps predicts arrival times with a GNN over road segments, and reported large accuracy gains in some cities.
- **Science.** A message-passing network screening molecules found halicin, a new antibiotic candidate (2020). GraphCast (2023) forecasts the weather with a GNN on a mesh around the globe, and beat the leading operational forecast on about 90% of the targets it was checked against. DeepMind's GNoME (2023) proposed hundreds of thousands of new stable crystal structures.

:::exercise
id: gat-attention
title: Static and dynamic graph attention
--- prompt
Write two functions with NumPy. Each returns an `(n, n)` matrix of attention weights: row `i` holds how much node `i` attends to every node. Each node attends to its neighbours **and itself**, other nodes get exactly 0, and each row is a softmax, so it sums to 1. `A` is a symmetric 0/1 adjacency matrix and `H` holds one feature vector per row. LeakyReLU is `x` for `x > 0` and `slope * x` otherwise.

- `gat_attention(A, H, W, a, slope=0.2)`: with `Z = H @ W`, the score is `e[i, j] = leaky_relu(a @ concat(Z[i], Z[j]))`, where `a` has twice as many entries as `Z` has columns.
- `gatv2_attention(A, H, W, a, slope=0.2)`: the score is `e[i, j] = a @ leaky_relu(concat(H[i], H[j]) @ W)`, where `W` has twice as many rows as `H` has columns.

Subtract each row's largest score before exponentiating, so large scores can't overflow. The starter already computes GAT's scores, but not the rest.
--- starter
import numpy as np


def leaky_relu(x, slope=0.2):
    return np.where(x > 0, x, slope * x)


def gat_attention(A, H, W, a, slope=0.2):
    Z = np.asarray(H, dtype=float) @ W
    k = Z.shape[1]
    e = leaky_relu((Z @ a[:k])[:, None] + (Z @ a[k:])[None, :], slope)
    w = np.exp(e)
    return w / w.sum(axis=1, keepdims=True)


def gatv2_attention(A, H, W, a, slope=0.2):
    return gat_attention(A, H, W, a, slope)
--- solution
import numpy as np


def leaky_relu(x, slope=0.2):
    return np.where(x > 0, x, slope * x)


def masked_softmax(e, A):
    mask = (np.asarray(A) > 0) | np.eye(len(e), dtype=bool)
    e = np.where(mask, e, -np.inf)
    e = e - e.max(axis=1, keepdims=True)
    w = np.exp(e)
    return w / w.sum(axis=1, keepdims=True)


def gat_attention(A, H, W, a, slope=0.2):
    Z = np.asarray(H, dtype=float) @ W
    k = Z.shape[1]
    e = leaky_relu((Z @ a[:k])[:, None] + (Z @ a[k:])[None, :], slope)
    return masked_softmax(e, A)


def gatv2_attention(A, H, W, a, slope=0.2):
    H = np.asarray(H, dtype=float)
    f = H.shape[1]
    pair = (H @ W[:f])[:, None, :] + (H @ W[f:])[None, :, :]
    e = leaky_relu(pair, slope) @ a
    return masked_softmax(e, A)
--- tests
import numpy as np


def lrelu(x):
    return np.where(x > 0, x, 0.2 * x)


def loop_softmax(A, score):
    n = len(A)
    out = np.zeros((n, n))
    for i in range(n):
        nbrs = [j for j in range(n) if A[i][j] or i == j]
        s = np.array([score(i, j) for j in nbrs])
        w = np.exp(s - s.max())
        out[i, nbrs] = w / w.sum()
    return out


rng = np.random.default_rng(3)
A = np.array([
    [0, 1, 1, 0, 0],
    [1, 0, 1, 1, 0],
    [1, 1, 0, 0, 0],
    [0, 1, 0, 0, 1],
    [0, 0, 0, 1, 0],
])
H = rng.normal(size=(5, 3))
W = rng.normal(size=(3, 4))
a = rng.normal(size=8)

alpha = np.asarray(gat_attention(A, H, W, a), dtype=float)
assert alpha.shape == (5, 5), f"Expected a (5, 5) matrix, got shape {alpha.shape}"
assert np.allclose(alpha[(A == 0) & ~np.eye(5, dtype=bool)], 0), "Nodes that aren't neighbours must get exactly zero attention"
assert np.allclose(alpha.sum(axis=1), 1) and np.all(np.diag(alpha) > 0), "Each row should be a softmax over the node's neighbours and itself"
Z = H @ W
assert np.allclose(alpha, loop_softmax(A, lambda i, j: lrelu(a @ np.concatenate([Z[i], Z[j]])))), "The GAT score is leaky_relu(a @ concat(Z[i], Z[j])) with Z = H @ W"
assert np.all(np.isfinite(np.asarray(gat_attention(A, H, 1000 * W, a), dtype=float))), "Large scores overflowed: subtract each row's largest score before exponentiating"

W2 = rng.normal(size=(6, 4))
a2 = rng.normal(size=4)
beta = np.asarray(gatv2_attention(A, H, W2, a2), dtype=float)
assert np.allclose(beta, loop_softmax(A, lambda i, j: a2 @ lrelu(np.concatenate([H[i], H[j]]) @ W2))), "The GATv2 score is a @ leaky_relu(concat(H[i], H[j]) @ W)"

# On a graph where everyone is linked to everyone, compare each node's favourite
# in ten random settings of the features and weights.
full = np.ones((6, 6)) - np.eye(6)
disagreements = 0
for _ in range(10):
    Hf = rng.normal(size=(6, 3))
    top_gat = np.asarray(gat_attention(full, Hf, rng.normal(size=(3, 4)), rng.normal(size=8))).argmax(axis=1)
    assert len(set(top_gat.tolist())) == 1, "GAT's attention is static: every node should have the same favourite"
    top_v2 = np.asarray(gatv2_attention(full, Hf, rng.normal(size=(6, 4)), rng.normal(size=4))).argmax(axis=1)
    disagreements += len(set(top_v2.tolist())) > 1
assert disagreements > 0, "GATv2's attention is dynamic: in some of these settings the nodes should disagree about their favourite"
--- hint
Build a boolean mask `(A > 0) | np.eye(n, dtype=bool)`, set the scores outside it to `-np.inf` with `np.where`, subtract each row's maximum and apply the softmax: `exp(-inf)` is exactly 0. For GATv2, split `W` into the rows that multiply `H[i]` and those that multiply `H[j]`, broadcast them into an `(n, n, k)` array, apply LeakyReLU, then multiply by `a`.
:::

:::quiz
Q: What does GraphSAGE's fixed-size neighbour sample buy?
+ A predictable cost for every node
- Higher accuracy than using every one of the neighbours
- Permutation invariance, which full neighbourhoods lack
- Support for directed edges
E: A hub with millions of links costs the same as any other node. GraphSAGE's concatenation of self and neighbours is what makes it inductive and robust, and sampling makes it scale.

Q: GraphSAGE samples 25 neighbours at the first hop and 10 for each of those at the second. At most how many nodes, including the target itself, feed one target's prediction?
= 276
E: 1 + 25 + 25 × 10 = 276.

Q: In a GAT layer, what is the softmax taken over?
+ The node's neighbours and itself
- Every node in the graph, linked or not
- The heads, so that one of them wins
- The feature dimensions of each vector
E: It is masked attention: scores exist only along edges and self-loops.

Q: Why is the original GAT's attention called static?
+ Every node ranks the same neighbours in the same order
- Its weights are frozen after the first epoch, so that the later layers can settle
- It uses fixed weights based on degrees, like a GCN
- It can't use more than one head
E: The query's term is the same for every neighbour, and LeakyReLU only ever increases. GATv2 applies the nonlinearity before the final dot product, so the query and the neighbour interact and each node can rank neighbours differently.

Q: A graph transformer lets every node attend to every node. What must it add to know the graph's structure?
+ Information about each node's position
- Nothing: attention discovers the edges automatically
- A larger number of heads
- Causal masking, as in language models that read left to right
E: Laplacian eigenvectors, random-walk statistics and distance-based attention biases are common choices. Without them, full attention would treat the nodes as an unordered set and ignore the edges.

Q: Your data is a table of customers, plus a graph of who refers whom. What is a strong first model?
+ Boosted trees on the table plus graph features
- A 12-layer graph transformer over all of the customers
- Node2vec embeddings on their own, without the table
- A GCN on the graph, ignoring what the table contains
E: Useful features are degree, PageRank and averages over each customer's neighbours. Cheap graph features often capture most of the signal. Add a GNN if it clearly beats this baseline.
:::
