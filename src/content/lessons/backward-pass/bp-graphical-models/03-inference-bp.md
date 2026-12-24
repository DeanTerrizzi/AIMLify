---
id: inference-bp
title: Exact and Approximate Inference
summary: How to compute marginals and the most likely assignment without summing over everything. Variable elimination and treewidth, belief propagation on trees and the forward–backward algorithm, max-product and Viterbi, loopy belief propagation and its surprising success in decoding, and mean-field variational inference.
minutes: 28
xp: 130
tags: graphical models, belief propagation, variable elimination, viterbi, mean field, variational inference
added: 0.5.0
---

**Inference** means answering questions about a model: the marginal distribution of a variable given evidence, the single most probable joint assignment, or the partition function. Enumeration answers all of them at a cost exponential in the number of variables. This lesson shows how graph structure makes exact inference cheap on trees and chains, and what to do when the graph has loops.

## Variable elimination

The key move is to push sums inside products. On a chain with factors $\psi_{12}(x_1, x_2)\psi_{23}(x_2, x_3)\psi_{34}(x_3, x_4)$, the marginal of $x_4$ is

$$p(x_4) \propto \sum_{x_3}\psi_{34}\sum_{x_2}\psi_{23}\sum_{x_1}\psi_{12}$$

Summing out $x_1$ first leaves a small table over $x_2$, then over $x_3$, and so on. The cost is linear in the chain's length instead of exponential.

**Variable elimination** does this on any graph. Choose an order, and for each variable multiply the factors that mention it and sum it out, creating a new factor over its neighbours. The cost is governed by the largest factor created along the way. The best possible order keeps it to **treewidth + 1** variables. Trees have treewidth 1, so elimination on them is linear. An $n \times n$ grid has treewidth $n$, so even the best order costs time exponential in $n$. Finding the best order is itself NP-hard, so implementations use greedy heuristics such as min-fill.

## Belief propagation on trees

Variable elimination computes one marginal. To get every marginal at once, store the intermediate results as **messages** passed along edges. On a pairwise model with node potentials $\psi_i$ and edge potentials $\psi_{ij}$, the message from $i$ to its neighbour $j$ is

$$\begin{aligned} m_{i \to j}(x_j) = \sum_{x_i} \psi_i(x_i)\,&\psi_{ij}(x_i, x_j) \\ &\times \prod_{k \in N(i) \setminus j} m_{k \to i}(x_i) \end{aligned}$$

Node $i$ summarises everything on its side of the edge before sending it on. On a tree, one sweep from the leaves to a root and one sweep back computes every message, and each node's **belief** gives its exact marginal:

$$b_i(x_i) \propto \psi_i(x_i)\prod_{k \in N(i)} m_{k \to i}(x_i)$$

All $n$ marginals cost about twice as much as one. On a chain, this is the **forward–backward algorithm**: forward messages carry the evidence from the left, backward messages from the right. Normalising each message as you go avoids numerical underflow on long chains. The same **sum-product** algorithm runs on factor graphs, with messages between variables and factors.

## Max-product and the most likely assignment

Replace every sum by a maximum and the same message passing finds the **most probable assignment** instead of the marginals. Work with log-potentials so the products become sums, then keep backpointers recording which value achieved each maximum, and trace them back at the end. On a chain this is the **Viterbi algorithm**, which costs $O(TK^2)$ for $T$ positions with $K$ states each. The most probable joint assignment can differ from the sequence of individually most probable values, and for decoding a sequence it's usually the one you want.

## Loopy belief propagation

On a graph with cycles, the message updates are still well defined. Initialise every message to uniform and iterate until they stop changing. This **loopy belief propagation** has no general guarantees: it may oscillate, or converge to wrong marginals. Yet it often works remarkably well.

The most famous success is decoding. Turbo codes (1993) came within a fraction of a decibel of Shannon's limit, and McEliece and others (1998) showed that their decoder was loopy belief propagation all along. Low-density parity-check codes, decoded the same way, are now in Wi-Fi, 5G and satellite links.

The theory came later. Yedidia and others (2001) showed that the fixed points of loopy belief propagation are exactly the stationary points of the **Bethe free energy**, an approximation from statistical physics. That explained when it works and led to better variants. In practice, **damping**, mixing each new message with the old one, helps it converge.

## Mean-field variational inference

Variational inference turns inference into optimisation. Pick a tractable family of distributions $q$ and minimise $\mathrm{KL}(q \,\|\, p)$. The simplest family, **mean field**, makes every variable independent: $q(x) = \prod_i q_i(x_i)$. Optimising one factor while holding the others fixed gives

$$q_i(x_i) \propto \exp\big(\mathbb{E}_{q_{-i}}[\log p(x)]\big)$$

and you cycle through the variables until nothing changes. For the Ising model, each spin's mean $m_i$ satisfies the **mean-field equations**

$$m_i = \tanh\Big(\beta\big(J\sum_{j \sim i} m_j + h_i\big)\Big)$$

where each spin feels its neighbours' *average* values instead of their fluctuations.

Mean field is fast and scales to huge models, but it has characteristic biases:
- Because it minimises $\mathrm{KL}(q \,\|\, p)$, which heavily penalises putting mass where $p$ has little, it's **mode-seeking** and **overconfident**: it underestimates uncertainty.
- It ignores correlations entirely. On the 2-D Ising grid it predicts the phase transition at $\beta J = 0.25$, well before the true value of about 0.44.

Stochastic and amortised variants are the bridge to deep learning. A VAE's encoder is a network trained to output the variational distribution for each input directly, instead of optimising it from scratch every time.

| Method | Exact? | Best for |
|---|---|---|
| Variable elimination | Yes | Small treewidth, one query |
| Belief propagation | On trees | All marginals on trees and chains |
| Loopy belief propagation | No | Sparse loopy graphs, decoding |
| Mean field | No | Huge models, fast approximations |
| MCMC | Asymptotically | Accuracy when time allows |

:::exercise
id: belief-propagation
title: Forward–backward, Viterbi and mean field on a chain
--- prompt
A chain has $T$ positions, each taking one of $K$ states, with node potentials `unary` of shape `(T, K)` and one edge potential `pair` of shape `(K, K)` shared by every edge, where `pair[a, b]` links state `a` at position $t$ to state `b` at $t + 1$. Implement:

- `chain_marginals(unary, pair)` with normalised forward and backward messages. The forward message into position 0 is all ones, and into position $t$ it's `(fwd[t-1] * unary[t-1]) @ pair`. The backward message out of position $T - 1$ is all ones, and at $t$ it's `pair @ (bwd[t+1] * unary[t+1])`. Normalise each message to sum to 1. Return the `(T, K)` array of marginals, proportional to `fwd[t] * unary[t] * bwd[t]`.
- `brute_marginals(unary, pair)` computes the same thing by enumerating all $K^T$ assignments.
- `viterbi(unary, pair)` returns the most probable assignment as a list, using log-potentials and backpointers.
- `mean_field_chain(h, J, beta, iters=200)` solves the Ising mean-field equations on a chain with fields `h`, starting from all-zero means and updating positions in order, and returns the array of means.
--- starter
import itertools
import numpy as np

def chain_marginals(unary, pair):
    u = np.asarray(unary, float)
    return u / u.sum(axis=1, keepdims=True)

def brute_marginals(unary, pair):
    return chain_marginals(unary, pair)

def viterbi(unary, pair):
    return list(np.argmax(unary, axis=1))

def mean_field_chain(h, J, beta, iters=200):
    return np.tanh(beta * np.asarray(h, float))
--- solution
import itertools
import numpy as np

def chain_marginals(unary, pair):
    u, P = np.asarray(unary, float), np.asarray(pair, float)
    T, K = u.shape
    fwd, bwd = np.ones((T, K)), np.ones((T, K))
    for t in range(1, T):
        f = (fwd[t - 1] * u[t - 1]) @ P
        fwd[t] = f / f.sum()
    for t in range(T - 2, -1, -1):
        b = P @ (bwd[t + 1] * u[t + 1])
        bwd[t] = b / b.sum()
    m = fwd * u * bwd
    return m / m.sum(axis=1, keepdims=True)

def brute_marginals(unary, pair):
    u, P = np.asarray(unary, float), np.asarray(pair, float)
    T, K = u.shape
    m = np.zeros((T, K))
    for xs in itertools.product(range(K), repeat=T):
        w = np.prod([u[t, xs[t]] for t in range(T)]) * np.prod([P[xs[t], xs[t + 1]] for t in range(T - 1)])
        for t in range(T):
            m[t, xs[t]] += w
    return m / m.sum(axis=1, keepdims=True)

def viterbi(unary, pair):
    lu, lp = np.log(np.asarray(unary, float)), np.log(np.asarray(pair, float))
    T, K = lu.shape
    score = lu[0].copy()
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        cand = score[:, None] + lp
        back[t] = np.argmax(cand, axis=0)
        score = cand[back[t], np.arange(K)] + lu[t]
    path = [int(np.argmax(score))]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return path[::-1]

def mean_field_chain(h, J, beta, iters=200):
    h = np.asarray(h, float)
    m = np.zeros(len(h))
    for _ in range(iters):
        for i in range(len(h)):
            nb = (m[i - 1] if i > 0 else 0.0) + (m[i + 1] if i < len(h) - 1 else 0.0)
            m[i] = np.tanh(beta * (J * nb + h[i]))
    return m
--- tests
import itertools
import numpy as np
rng = np.random.default_rng(0)
for _ in range(5):
    unary, pair = rng.uniform(0.1, 2, size=(6, 3)), rng.uniform(0.1, 2, size=(3, 3))
    bp = chain_marginals(unary, pair)
    assert np.allclose(bp, brute_marginals(unary, pair), atol=1e-12), "Forward–backward gives the exact marginals"
    best = max(itertools.product(range(3), repeat=6), key=lambda xs: np.prod([unary[t, xs[t]] for t in range(6)]) * np.prod([pair[xs[t], xs[t + 1]] for t in range(5)]))
    assert viterbi(unary, pair) == list(best), "Viterbi finds the most probable assignment"
long_u, long_p = rng.uniform(0.1, 2, size=(500, 4)), rng.uniform(0.1, 2, size=(4, 4))
m = chain_marginals(long_u, long_p)
assert m.shape == (500, 4) and np.allclose(m.sum(axis=1), 1) and np.all(np.isfinite(m)), "500 positions: 4⁵⁰⁰ assignments, but message passing handles it, and normalising avoids underflow"
unary = np.array([[0.6, 0.4], [0.5, 0.5], [0.5, 0.5]])
pair = np.array([[1.0, 0.1], [0.1, 1.0]])
marg = chain_marginals(unary, pair)
assert np.argmax(marg[2]) == 0 and marg[2, 0] < marg[0, 0], "Evidence at the start propagates down the chain, weakening as it goes"
beta, J = 0.5, 1.0
h = np.full(10, 0.1)
states = np.array([-1.0, 1.0])
U = np.exp(beta * np.outer(h, states))
Pm = np.exp(beta * J * np.outer(states, states))
exact = chain_marginals(U, Pm) @ states
mf = mean_field_chain(h, J, beta)
assert np.allclose(exact, brute_marginals(U, Pm) @ states), "The Ising chain written as potentials"
assert np.all(mf > exact) and np.max(mf - exact) > 0.05, f"Mean field is overconfident: it predicts magnetisation {mf[5]:.3f} in the middle, the exact value is {exact[5]:.3f}"
stay = [[1.0, 1e-6], [1e-6, 1.0]]
assert viterbi([[0.9, 0.4], [0.1, 0.4]], stay) == [1, 1], "Staying in state 1 has weight 0.4 × 0.4 = 0.16, against 0.9 × 0.1 = 0.09 in state 0: add logarithms"
assert viterbi([[0.9, 0.1], [0.2, 0.8]], [[1.0, 0.001], [0.001, 1.0]]) == [0, 0], "Switching state multiplies the weight by 0.001: take the logarithm of the pair potentials too"
neighbours = np.r_[0.0, mf[:-1]] + np.r_[mf[1:], 0.0]
assert np.allclose(mf, np.tanh(beta * (J * neighbours + h))), "At the end, every mᵢ equals tanh(β(J × the sum of its neighbours + hᵢ))"
--- hint
In `viterbi`, `cand[a, b] = score[a] + log pair[a, b]` is the best score ending in state a then moving to b. Take the argmax over a for each b as the backpointer. The forward message at t is the previous message times the previous unary, pushed through `pair`.
:::

:::quiz
Q: What determines the cost of variable elimination with the best ordering?
+ The graph's treewidth
- The number of edges in the graph
- The number of variables that have been observed
E: The largest factor created has treewidth + 1 variables. Trees have treewidth 1, so elimination is linear; an n × n grid has treewidth n.

Q: On a tree with n nodes, how does computing all n marginals with belief propagation compare with computing one?
+ It costs about twice as much
- It costs n times as much, because each marginal needs its own sweep
- It can't be done at all
E: Two sweeps of messages, one in each direction, give every marginal. The messages computed for one marginal are reused for all the others.

Q: Which algorithm decodes turbo and LDPC codes?
+ Loopy belief propagation
- Exact variable elimination
- Gibbs sampling
E: McEliece and others (1998) showed turbo decoding is loopy BP. It has no general guarantees but works superbly on these sparse graphs.

Q: Mean-field inference on the 2-D Ising grid predicts the phase transition at βJ = 0.25. The true value is about 0.44. Why the discrepancy?
+ Mean field ignores the correlations between spins
- Mean field is exact on grids, so the quoted true value must be wrong
- The true value applies only to 1-D chains, not to two-dimensional grids
E: Each spin sees only its neighbours' averages, so it overstates how much alignment their influence produces. That makes it overconfident, and it predicts ordering too early.

Q: What does the Viterbi algorithm compute?
+ The most probable joint assignment of a chain
- The marginal distribution at each position, one at a time
- The partition function
E: It's max-product with backpointers: replace the sums of the forward pass by maxima, and trace the best choices back from the end.
:::
