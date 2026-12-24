---
id: message-passing
title: Message Passing and Graph Convolutional Networks
summary: How graph neural networks work. Nodes repeatedly gather messages from their neighbours with shared weights. The graph convolutional network and its normalisation, why GNNs stay shallow (over-smoothing and over-squashing), what happens on heterophilous graphs, how expressive message passing can be (the Weisfeiler–Lehman test and GIN), and readouts for graphs and links.
minutes: 30
xp: 110
tags: graph-neural-networks, gcn, message-passing, over-smoothing, gin
added: 0.5.0
---

The previous lesson's hand-crafted features and random-walk embeddings each solved part of the problem. **Graph neural networks (GNNs)** solve it in one go: they learn node representations from node features and graph structure together, with weights that work on any graph. Almost all of them follow one recipe, called **message passing**.

## The recipe

Every node starts with its feature vector, $\mathbf{h}_v^{(0)} = \mathbf{x}_v$. Each layer then does three things at every node at once:

1. **Message:** each neighbour $u$ sends a message, usually a learned transformation of its current vector $\mathbf{h}_u$, sometimes also using edge features.
2. **Aggregate:** the node combines the incoming messages with an operation that ignores their order, such as a sum, mean or maximum.
3. **Update:** the node combines the aggregate with its own current vector to get its new vector, usually with a small neural network.

$$\begin{aligned} \mathbf{m}_v &= \text{aggregate}\big\{\text{message}(\mathbf{h}_u^{(\ell)}) : u \in \mathcal{N}(v)\big\} \\[0.4em] \mathbf{h}_v^{(\ell+1)} &= \text{update}\big(\mathbf{h}_v^{(\ell)},\ \mathbf{m}_v\big) \end{aligned}$$

Three properties follow directly:

- Because the aggregation ignores order, the whole network is **permutation equivariant**: renumbering the nodes just renumbers the outputs.
- The same weights are used at every node, so the model has a fixed number of parameters whatever the graph's size. It can be applied to nodes and graphs it has never seen: it is **inductive**.
- After $L$ layers, a node's vector depends on everything within $L$ hops: its **receptive field**. Unrolling the layers gives each node a *computation tree*: itself at the root, its neighbours below, their neighbours below those, and so on.

## The graph convolutional network

The **graph convolutional network (GCN)** of Kipf and Welling (2017) is the simplest widely used GNN. One layer computes

$$H^{(\ell+1)} = \sigma\big(\hat{A}\, H^{(\ell)}\, W^{(\ell)}\big)$$

$$\hat{A} = \tilde{D}^{-1/2}(A + I)\,\tilde{D}^{-1/2}$$

where $H^{(\ell)}$ stacks the node vectors as rows, $W^{(\ell)}$ is a learned weight matrix shared by all nodes, $\sigma$ is a nonlinearity such as ReLU, and $\tilde{D}$ holds the degrees after adding the self-loops. For a single node, this is a weighted sum over its neighbours and itself:

$$\mathbf{h}_i' = \sigma\Big(\sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{1}{\sqrt{\tilde{d}_i\,\tilde{d}_j}}\; W^\top \mathbf{h}_j\Big)$$

Both ingredients of $\hat{A}$ matter:

- The **self-loops** ($A + I$) keep each node's own features in the mix, rather than replacing them with the neighbours'.
- The **symmetric normalisation** keeps the scale steady. A plain sum would give hubs enormous vectors, and stacking layers would make values explode. Dividing by $\sqrt{\tilde{d}_i \tilde{d}_j}$ makes the update close to an average, and also discounts messages from hubs that talk to everyone.

For node classification, a two-layer GCN computes class scores $Z = \hat{A}\,\text{ReLU}(\hat{A} X W_1)\,W_2$ and is trained with cross-entropy on the labelled nodes only. All the nodes take part in the forward pass, so the unlabelled nodes' features still help. That is why GCNs shine in the semi-supervised setting, with a handful of labels in one large graph.

:::widget message-passing
:::

## How much of a GCN is the averaging?

**Simplified graph convolution** (SGC, 2019) removed the nonlinearities between layers. The model collapses to $\hat{A}^K X W$: smooth the features $K$ times with a fixed operator, then fit a logistic regression. On the standard citation benchmarks it came close to the full GCN's accuracy, and it trained up to a hundred times faster on large graphs, because $\hat{A}^K X$ can be computed once in advance. The lab above does exactly this, with an even simpler classifier. Much of a GCN's power is the smoothing itself, which is useful to know when you need a fast baseline.

## Why GNNs stay shallow

Image networks have hundreds of layers. Most GNNs have two to four. Two problems explain why.

**Over-smoothing.** Each layer averages a node with its neighbours. Repeat that enough times and every node in a connected graph converges to the same thing: in the GCN's case, each feature column becomes proportional to $\sqrt{\tilde{d}_i}$, so nodes differ only by their degree. In the lab, accuracy climbs for a few layers and then decays towards chance. The usual remedies are:

- **residual connections**, which add each layer's input to its output;
- **jumping knowledge**, which feeds the outputs of every layer to the final classifier, so each node can use whichever depth suits it;
- **APPNP**, which propagates with personalised PageRank. Each round keeps a share $\alpha$ of every node's starting representation: $H \leftarrow (1-\alpha)\,\hat{A} H + \alpha H^{(0)}$. This is the lab's teleport slider, and it lets information travel many hops without ever collapsing.

**Over-squashing.** A node's $L$-hop neighbourhood can grow exponentially with $L$, yet everything in it must be squeezed into one fixed-size vector, often through a few bottleneck edges. Information from far away gets drowned out, so tasks that depend on distant nodes suffer. Remedies include *rewiring* the graph with extra edges, adding a *virtual node* linked to every node, and graph transformers (next lesson).

## When neighbours are different: heterophily

Averaging over neighbours assumes **homophily**: linked nodes tend to be alike. Citation networks and friendship graphs are strongly homophilous. Plenty of graphs are not:

- fraudsters mostly transact with ordinary accounts;
- in many proteins, amino acids of different types bond;
- on a dating site, many links join people of different genders.

On such **heterophilous** graphs, averaging blends each node with nodes of other classes and destroys the signal, as the lab shows when you lower the homophily. Models built for heterophily keep a node's own representation separate from its neighbours' (concatenating them instead of averaging them together), use neighbours two or more hops away, or learn weights that can be negative, to express "unlike my neighbours".

## How expressive is message passing?

Could two different graphs look identical to every message-passing GNN? Yes, and the boundary is known exactly. Recall the **Weisfeiler–Lehman (1-WL)** procedure: repeatedly relabel every node by hashing its label together with the multiset of its neighbours' labels. If the label histograms of two graphs ever differ, the graphs are certainly different. Two papers in 2019 proved that message-passing GNNs can tell apart **at most** the graphs that 1-WL tells apart.

Reaching that limit depends on the aggregation, which must not lose information about the multiset of messages:

- **Mean** can't count. Neighbours $\{a, b\}$ and $\{a, a, b, b\}$ have the same mean.
- **Max** can't count either. Neighbours $\{a, b\}$ and $\{a, a, b\}$ have the same maximum.
- **Sum**, followed by a flexible function, can keep multisets apart.

The **graph isomorphism network (GIN)** uses exactly this: $\mathbf{h}_v' = \text{MLP}\big((1+\epsilon)\,\mathbf{h}_v + \sum_{u \in \mathcal{N}(v)} \mathbf{h}_u\big)$. It is as expressive as 1-WL, and a strong choice for graph classification.

1-WL itself has blind spots. Two separate triangles and a single six-node ring look the same to it: every node has two neighbours, each of which has two neighbours, and so on forever. No message-passing GNN can tell them apart, even though only one of them contains triangles, which matters a lot for molecules, where rings are everything. Common fixes:

- add **structural features**, such as counts of the cycles each node belongs to;
- add **positional encodings**, such as Laplacian eigenvectors or random-walk statistics;
- give nodes random identifiers;
- use higher-order GNNs that pass messages between pairs or triples of nodes, at a much higher cost.

## From nodes to graphs and links

- **Graph-level tasks** need a **readout**: pool all the node vectors into one vector with a sum, mean or maximum (or a learned attention pooling), then apply an ordinary classifier or regressor. Sum pooling is common for molecules, because properties often add up over atoms.
- **Link prediction** scores a pair of nodes from their two vectors, for example with a dot product $\mathbf{h}_u^\top \mathbf{h}_v$ or a small network applied to the pair.

In practice, libraries such as PyTorch Geometric and DGL implement message passing with sparse matrix operations over the edge list. Small graphs train in full batches, with the whole graph in memory. Graphs with millions of nodes need the sampling tricks of the next lesson.

:::exercise
id: gnn-gcn-layer
title: A graph convolutional network from scratch
--- prompt
Write three functions with NumPy:

- `gcn_norm(A)`: add a self-loop to every node and return $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$, where $\tilde{D}$ holds the degrees after adding the self-loops. `A` is a symmetric 0/1 matrix with zeros on the diagonal.
- `gcn_forward(A, X, W1, W2)`: a two-layer GCN. Return `A_hat @ relu(A_hat @ X @ W1) @ W2`, the class scores before any softmax.
- `smooth(A, X, k)`: apply $\hat{A}$ to `X` `k` times, as SGC does.

The tests also check that renumbering the nodes renumbers the outputs, and that heavy smoothing ends in over-smoothing.
--- starter
import numpy as np


def gcn_norm(A):
    A = np.asarray(A, dtype=float)
    return A / A.sum(axis=1, keepdims=True)


def gcn_forward(A, X, W1, W2):
    A_hat = gcn_norm(A)
    return A_hat @ X @ W1 @ W2


def smooth(A, X, k):
    return X
--- solution
import numpy as np


def gcn_norm(A):
    A = np.asarray(A, dtype=float)
    A_tilde = A + np.eye(A.shape[0])
    inv_root = 1 / np.sqrt(A_tilde.sum(axis=1))
    return inv_root[:, None] * A_tilde * inv_root[None, :]


def gcn_forward(A, X, W1, W2):
    A_hat = gcn_norm(A)
    hidden = np.maximum(A_hat @ X @ W1, 0)
    return A_hat @ hidden @ W2


def smooth(A, X, k):
    A_hat = gcn_norm(A)
    H = np.asarray(X, dtype=float)
    for _ in range(k):
        H = A_hat @ H
    return H
--- tests
import numpy as np

path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
A_hat = np.asarray(gcn_norm(path), dtype=float)
expected = np.array([
    [1 / 2, 1 / np.sqrt(6), 0],
    [1 / np.sqrt(6), 1 / 3, 1 / np.sqrt(6)],
    [0, 1 / np.sqrt(6), 1 / 2],
])
assert np.allclose(A_hat, expected), f"For the path 0-1-2 expected\n{np.round(expected, 3)}\nbut got\n{np.round(A_hat, 3)}\nAdd self-loops, then divide entry (i, j) by sqrt(d_i * d_j)."

lonely = np.zeros((4, 4))
lonely[0, 1] = lonely[1, 0] = lonely[1, 2] = lonely[2, 1] = 1
L = np.asarray(gcn_norm(lonely), dtype=float)
assert np.all(np.isfinite(L)) and np.isclose(L[3, 3], 1) and np.allclose(L[3, :3], 0), "A node with no neighbours should keep exactly its own features: its only link is its self-loop"

rng = np.random.default_rng(0)
n = 8
A = np.triu((rng.random((n, n)) < 0.4).astype(float), 1)
A = A + A.T
X = rng.normal(size=(n, 5))
W1 = rng.normal(size=(5, 4))
W2 = rng.normal(size=(4, 3))
M = np.diag(1 / np.sqrt(A.sum(1) + 1)) @ (A + np.eye(n)) @ np.diag(1 / np.sqrt(A.sum(1) + 1))
Z = np.asarray(gcn_forward(A, X, W1, W2))
assert Z.shape == (n, 3), f"Expected one row of 3 class scores per node, got shape {Z.shape}"
assert np.allclose(Z, M @ np.maximum(M @ X @ W1, 0) @ W2), "gcn_forward should compute A_hat @ relu(A_hat @ X @ W1) @ W2"

perm = rng.permutation(n)
Zp = np.asarray(gcn_forward(A[perm][:, perm], X[perm], W1, W2))
assert np.allclose(Zp, Z[perm]), "Renumbering the nodes should renumber the outputs in the same way"

assert np.allclose(np.asarray(smooth(A, X, 2)), M @ M @ X), "smooth(A, X, 2) should equal A_hat @ A_hat @ X"

ring = np.zeros((10, 10))
for i in range(10):
    ring[i, (i + 1) % 10] = ring[(i + 1) % 10, i] = 1
ring[0, 5] = ring[5, 0] = 1
F = np.asarray(smooth(ring, rng.normal(size=(10, 3)), 300))
ratios = F / np.sqrt(ring.sum(axis=1) + 1)[:, None]
assert np.allclose(ratios, ratios[0]), "After many rounds every feature column should be proportional to sqrt(degree + 1): that's over-smoothing"
--- hint
Compute `A_tilde = A + I` and `r = 1 / sqrt(A_tilde.sum(axis=1))`. Then `r[:, None] * A_tilde * r[None, :]` divides entry `(i, j)` by `sqrt(d_i * d_j)` without building diagonal matrices.
:::

:::quiz
Q: Why must a GNN's aggregation (sum, mean or max) ignore the order of the incoming messages?
+ A node's neighbours have no natural order
- To make training faster on GPUs, which add numbers in any order
- Because messages arrive at random times
- So that every node has the same number of neighbours
E: Order-independent aggregation is what makes the whole network permutation equivariant.

Q: In a GCN with self-loops, node i has 3 neighbours and its neighbour j has 1 neighbour (node i). What weight does j's message get in i's update?
= 0.354 ~ 0.005
E: With self-loops, d̃ᵢ = 4 and d̃ⱼ = 2, so the weight is 1/√(4 × 2) = 1/√8 ≈ 0.354.

Q: A 2-layer GCN classifies a node. Which nodes can influence its prediction?
+ Those within 2 hops of it
- Only its direct neighbours
- Every node in the graph
- Only the labelled nodes
E: Each layer extends the receptive field by one hop.

Q: Why does stacking many GCN layers usually hurt accuracy?
+ Repeated averaging makes all the nodes look alike
- The weight matrices become too large to store in memory
- Self-loops stop working after the first few layers
- The graph's edges change between one layer and the next
E: This is called over-smoothing. Residual connections, jumping knowledge and APPNP's teleport back to the starting features all fight it.

Q: Which aggregation can tell the neighbour multisets {a, b} and {a, a, b, b} apart?
+ Sum
- Mean
- Max
- None of them
E: Both multisets have the same mean and the same maximum. Sum aggregation is why GIN reaches the power of the 1-WL test.

Q: Two separate triangles and a single ring of six nodes: can a message-passing GNN without extra features tell them apart?
+ No: every node sees two neighbours just like itself
- Yes, by counting the edges, because a ring of six has one more than two triangles do
- Yes, but only with mean aggregation
- Only with more than 6 layers
E: The 1-WL test can't tell them apart either. Structural features such as cycle counts, or positional encodings, are needed to break the tie.
:::
