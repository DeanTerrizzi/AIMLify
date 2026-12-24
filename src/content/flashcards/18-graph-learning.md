---
id: graph-learning
title: Graph Learning
description: Message passing, GNN limits, link prediction, PageRank and knowledge graphs.
icon: Waypoints
---

Q: Message passing
A: Each node's new representation combines its own state with an aggregate (sum, mean or max) of messages from its neighbours. $k$ layers let information travel $k$ hops.

Q: GCN layer
A: $H' = \sigma(\hat D^{-1/2} \hat A \hat D^{-1/2} H W)$, where $\hat A$ is the adjacency matrix with self-loops and $\hat D$ its degrees. The symmetric normalisation stops high-degree nodes from dominating.

Q: GraphSAGE
A: Sample a fixed number of neighbours per layer and aggregate them, so the cost per node is bounded and the model works inductively on nodes it never saw in training.

Q: Graph attention (GAT)
A: Learn attention weights over each node's neighbours, instead of fixed weights from degrees, so the important neighbours count more.

Q: The 1-WL test and GNN expressiveness
A: Message-passing GNNs can't tell apart graphs that 1-dimensional Weisfeiler–Leman colour refinement can't, such as some pairs of regular graphs. GIN (sum aggregation plus an MLP) is as powerful as 1-WL.

Q: Over-smoothing
A: With many layers, repeated averaging makes node representations converge until nodes are indistinguishable. Residual connections, normalisation and fewer layers help.

Q: Over-squashing
A: Information from an exponentially growing neighbourhood has to squeeze through a few edges into fixed-size vectors. Rewiring the graph, virtual nodes and graph transformers relieve it.

Q: Homophily and heterophily
A: In homophilous graphs, linked nodes tend to share labels (citations); in heterophilous ones they tend to differ (fraudsters and their victims). Plain averaging suits homophily; heterophily needs a node's own features kept separate from its neighbours'.

Q: Transductive versus inductive learning on graphs
A: Transductive: the whole graph, test nodes included, is visible during training, with only their labels hidden. Inductive: the model must handle new nodes or entirely new graphs.

Q: Link prediction pitfalls
A: Remove test edges (and their reverses) from the graph used for message passing, use harder negatives than random pairs, and split by time when the graph grows.

Q: PageRank
A: The long-run share of time a random surfer spends on each page, following a random outgoing link with probability $d$ (typically 0.85) and jumping to a random page otherwise. The jumps make the answer unique; from a page with no links, the surfer always jumps.

Q: TransE
A: Embed entities and relations so that $h + r \approx t$ for true triples. Simple and fast, but weak at one-to-many relations, since every tail would need the same position.

Q: Filtered ranking for knowledge graphs
A: When ranking the true answer of a test triple, first remove the other true triples from the candidates, so a model isn't penalised for ranking another correct answer higher.

Q: Graph-level readout
A: Pool node representations (sum, mean, max or attention) into one vector for graph classification. Sum keeps information about graph size that mean throws away.

Q: Laplacian positional encodings
A: Eigenvectors of the graph Laplacian give nodes coordinates, used as positional encodings in graph transformers. Each eigenvector's sign is arbitrary, so models randomise it during training or use sign-invariant designs.

Q: Batching many small graphs
A: Merge them into one large disconnected graph with a block-diagonal adjacency matrix, plus a vector recording which graph each node came from; readout pools per graph.

Q: The spectral view of graph convolution
A: Filtering a signal on the graph with a function of the Laplacian's eigenvalues. A GCN layer is a first-order polynomial filter that acts as a low-pass filter, smoothing signals along edges.

Q: Where GNNs are used
A: Molecules (property prediction), recommendations (user–item graphs), fraud (transaction networks), traffic forecasting and physics simulation.
