---
id: mrfs-factor-graphs
title: Markov Random Fields and Factor Graphs
summary: Models for dependencies without a direction. Potentials, energies and the partition function, independence as graph separation and the Hammersley–Clifford theorem, the Ising model and its phase transition, factor graphs, conditional random fields, why learning needs inference, and the line from Boltzmann machines to score matching, contrastive learning and attention.
minutes: 28
xp: 130
tags: graphical models, markov random fields, ising model, factor graphs, crf, energy-based models
added: 0.5.0
---

Some dependencies have no natural direction. Neighbouring pixels in an image, adjacent labels in a sentence and neighbouring spins in a magnet all influence each other symmetrically. **Undirected graphical models**, or Markov random fields, describe them. Their ideas run through statistical physics, computer vision and modern machine learning, from conditional random fields to energy-based models and diffusion.

## Potentials, energies and the partition function

A **Markov random field** (MRF) assigns a non-negative **potential** $\psi_c$ to each clique $c$ of an undirected graph, and defines

$$p(x) = \frac{1}{Z}\prod_c \psi_c(x_c), \qquad Z = \sum_x \prod_c \psi_c(x_c)$$

Potentials aren't probabilities; they're compatibilities, and only their ratios matter. The normaliser $Z$ is the **partition function**. Writing $\psi_c = e^{-E_c}$ gives the **energy-based** form $p(x) = e^{-E(x)}/Z$, the Boltzmann distribution from physics. Low energy means high probability. A temperature $T$ appears as $p(x) \propto e^{-E(x)/T}$: high temperatures flatten the distribution and low ones concentrate it on the lowest-energy states.

Computing $Z$ is the central difficulty. It's a sum over every joint configuration, and for general graphs computing it exactly is #P-hard: at least as hard as any NP-complete problem, and believed to be much harder.

## Independence as graph separation

Undirected graphs encode independence more simply than directed ones. $X \perp Y \mid Z$ whenever every path from $X$ to $Y$ passes through $Z$: plain graph separation, with no colliders to worry about. A variable's Markov blanket is just its neighbours.

The **Hammersley–Clifford theorem** links the two views. A strictly positive distribution has all the independences of a graph exactly when it factorises over the graph's cliques.

Directed and undirected models capture different independence structures:
- A collider $A \to C \leftarrow B$ says $A \perp B$ but not given $C$. No undirected graph says exactly that. **Moralising**, connecting $A$ and $B$, turns a Bayesian network into an MRF but loses that marginal independence.
- A four-cycle MRF, $A - B - C - D - A$, says $A \perp C \mid \{B, D\}$ and $B \perp D \mid \{A, C\}$. No directed graph says exactly that.

## The Ising model

The **Ising model** puts a spin $s_i \in \{-1, +1\}$ at each site of a grid with energy

$$E(s) = -J\sum_{\langle i,j \rangle} s_i s_j - h\sum_i s_i$$

where the first sum is over neighbouring pairs. With $J > 0$ neighbours prefer to agree, and $h$ is an external field favouring one sign. At inverse temperature $\beta = 1/T$, each spin's conditional distribution depends only on its neighbours' sum:

$$P(s_i = +1 \mid \text{neighbours}) = \frac{1}{1 + e^{-2\beta(J\sum_{j \sim i} s_j + h)}}$$

At high temperature the spins are nearly independent and the average magnetisation is near zero. At low temperature they align into large domains. On an infinite 2-D grid with $h = 0$, the change is a sharp **phase transition** at $\beta J = \tfrac12\ln(1 + \sqrt2) \approx 0.44$, Onsager's celebrated exact result of 1944.

The Ising model was an early workhorse of image analysis. Use it as a prior that neighbouring pixels agree, combine it with a noisy image, and inference removes the noise while keeping edges. **Boltzmann machines** (Ackley and others, 1985) learn the couplings $J$ from data. The restricted version, with only visible-to-hidden connections, was the building block of the deep belief networks (Hinton and others, 2006) that helped start the deep-learning revival.

## Factor graphs

The same undirected graph can hide different factorisations. A triangle could carry one potential over all three variables, or three pairwise ones. A **factor graph** makes the factorisation explicit: a bipartite graph with variable nodes, factor nodes, and an edge whenever a factor involves a variable. Directed and undirected models both convert to factor graphs, and the message-passing algorithms in the next lesson run on them. Low-density parity-check codes, used in Wi-Fi and 5G, are factor graphs decoded by exactly those algorithms.

## Conditional random fields

When you always observe the inputs $x$ and only want to predict labels $y$, model $p(y \mid x)$ directly. A **conditional random field** (Lafferty and others, 2001) is an MRF over the labels whose potentials may depend on the whole input. The **linear-chain CRF** for tagging a sequence of length $T$ scores each label with features of the input and adds a transition score $A_{y_{t-1}, y_t}$ between consecutive labels:

$$p(y \mid x) \propto \exp\Big(\sum_t \mathrm{score}(y_t, x, t) + \sum_t A_{y_{t-1}, y_t}\Big)$$

The partition function sums over all $K^T$ label sequences, but a dynamic programme, the forward algorithm, computes it in $O(TK^2)$. BiLSTM-CRF and BERT-CRF taggers, from the Attention Heads track's classic NLP lesson, put this layer on top of a neural encoder.

## Learning needs inference

Take a log-linear model $p_\theta(x) = \exp(\theta^\top\phi(x))/Z(\theta)$. The gradient of the average log-likelihood is

$$\nabla_\theta = \mathbb{E}_{\text{data}}[\phi(x)] - \mathbb{E}_{p_\theta}[\phi(x)]$$

the data's feature averages minus the model's. At the optimum they match, so maximum likelihood is **moment matching**. The objective is concave in $\theta$, but the second term requires inference under the current model at every step. Several famous workarounds avoid computing $Z$:
- **Pseudo-likelihood** (Besag, 1975) maximises each variable's conditional given its neighbours instead of the joint.
- **Contrastive divergence** (Hinton, 2002) estimates the model term with a few MCMC steps started at the data.
- **Score matching** (Hyvärinen, 2005) fits $\nabla_x \log p(x)$, the score, which doesn't involve $Z$. Diffusion models are trained by a denoising version of it.
- **Noise-contrastive estimation** (Gutmann and Hyvärinen, 2010) trains a classifier to tell data from noise. It's the ancestor of the InfoNCE loss used in contrastive learning.

The energy view keeps resurfacing. Ramsauer and others (2020) showed that the update rule of modern Hopfield networks, an energy-based associative memory, is exactly transformer attention.

:::exercise
id: ising
title: An Ising model, exactly and by Gibbs sampling
--- prompt
Spins live on an $L \times L$ grid with free boundaries, so each interior site has four neighbours and edge sites fewer. Implement:

- `energy(s, J, h)` for a 2-D array of ±1 spins, counting each neighbouring pair once.
- `exact_stats(L, J, h, beta)` enumerates all $2^{L^2}$ configurations and returns `(log_Z, mean_abs_m)`: the log partition function $\log\sum_s e^{-\beta E(s)}$ and the expected absolute magnetisation $\mathbb{E}|m|$, where $m$ is the average spin.
- `flip_probability(s, i, j, J, h, beta)` returns $P(s_{ij} = +1 \mid \text{neighbours})$.
- `gibbs(L, J, h, beta, sweeps, seed=0)` starts from random spins (`rng.choice([-1, 1], size=(L, L))` with `rng = np.random.default_rng(seed)`). Each sweep visits every site in row-major order and resamples it using `rng.random() < flip_probability(...)`. Return the list of $|m|$ after each sweep.
--- starter
import itertools
import math
import numpy as np

def energy(s, J, h):
    return -J * float(np.sum(s)) - h * float(np.sum(s))

def exact_stats(L, J, h, beta):
    return 0.0, 0.0

def flip_probability(s, i, j, J, h, beta):
    return 0.5

def gibbs(L, J, h, beta, sweeps, seed=0):
    return [0.0] * sweeps
--- solution
import itertools
import math
import numpy as np

def energy(s, J, h):
    s = np.asarray(s, float)
    pairs = np.sum(s[:, :-1] * s[:, 1:]) + np.sum(s[:-1, :] * s[1:, :])
    return float(-J * pairs - h * np.sum(s))

def exact_stats(L, J, h, beta):
    weights, mags = [], []
    for spins in itertools.product([-1, 1], repeat=L * L):
        s = np.array(spins).reshape(L, L)
        weights.append(-beta * energy(s, J, h))
        mags.append(abs(s.mean()))
    w = np.array(weights)
    top = w.max()
    log_z = top + math.log(np.sum(np.exp(w - top)))
    p = np.exp(w - log_z)
    return float(log_z), float(p @ np.array(mags))

def flip_probability(s, i, j, J, h, beta):
    L = s.shape[0]
    field = h
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        a, b = i + di, j + dj
        if 0 <= a < L and 0 <= b < L:
            field += J * s[a, b]
    return 1 / (1 + math.exp(-2 * beta * field))

def gibbs(L, J, h, beta, sweeps, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.choice([-1, 1], size=(L, L))
    out = []
    for _ in range(sweeps):
        for i in range(L):
            for j in range(L):
                s[i, j] = 1 if rng.random() < flip_probability(s, i, j, J, h, beta) else -1
        out.append(abs(s.mean()))
    return out
--- tests
import math
import numpy as np
up = np.ones((3, 3))
assert energy(up, 1.0, 0.5) == -12 - 4.5, "A 3×3 grid has 12 neighbouring pairs: E = −12J − 9h"
chk = np.array([[1, -1, 1], [-1, 1, -1], [1, -1, 1]])
assert energy(chk, 1.0, 0.0) == 12, "A checkerboard disagrees across every pair"
log_z0, m0 = exact_stats(3, 1.0, 0.0, 0.0)
assert abs(log_z0 - 9 * math.log(2)) < 1e-9, "At infinite temperature every one of the 512 states has weight 1"
_, m_hot = exact_stats(3, 1.0, 0.0, 0.1)
_, m_cold = exact_stats(3, 1.0, 0.0, 1.0)
assert m_hot < 0.45 and m_cold > 0.95, f"Hot: nearly random spins (E|m| = {m_hot:.3f}); cold: aligned ({m_cold:.3f})"
s = np.array([[1, 1, 1], [1, -1, 1], [1, 1, 1]])
assert abs(flip_probability(s, 1, 1, 1.0, 0.0, 0.5) - 1 / (1 + math.exp(-4))) < 1e-12, "Centre site: four +1 neighbours, field 4, probability σ(2β·4)"
assert abs(flip_probability(s, 0, 0, 1.0, 0.0, 0.5) - 1 / (1 + math.exp(-2))) < 1e-12, "A corner has only two neighbours"
for beta in (0.3, 0.6):
    trace = gibbs(3, 1.0, 0.0, beta, 4000)
    est = np.mean(trace[200:])
    exact = exact_stats(3, 1.0, 0.0, beta)[1]
    assert abs(est - exact) < 0.03, f"At β = {beta}, Gibbs sampling estimates E|m| = {est:.3f}; the exact value is {exact:.3f}"
--- hint
For the energy, `s[:, :-1] * s[:, 1:]` multiplies each spin by its right-hand neighbour and `s[:-1, :] * s[1:, :]` by the one below. In `exact_stats`, subtract the largest log-weight before exponentiating, then add it back to the log of the sum.
:::

:::quiz
Q: In an undirected graphical model, when are X and Y independent given Z?
+ When every path from X to Y passes through Z
- When X and Y have no common parent
- When Z is a collider
E: Graph separation is all there is in undirected models. Colliders are a feature of directed graphs.

Q: How many neighbouring pairs does a 4 × 4 grid with free boundaries have?
= 24
E: Each of the 4 rows has 3 horizontal pairs and each of the 4 columns has 3 vertical pairs: 12 + 12.

Q: Why is maximum-likelihood learning in a Markov random field expensive?
+ The gradient needs inference under the current model
- The log-likelihood is not concave in the parameters, so it has many local maxima
- The potentials must be probabilities, so each step has to renormalise them
E: The gradient is the data's feature averages minus the model's, and the model's need sampling or another inference method.

Q: Which method trains an unnormalised model without ever computing the partition function, by fitting the gradient of the log-density?
+ Score matching
- Maximum likelihood with exact inference
- Variable elimination
E: The score ∇ₓ log p(x) doesn't depend on Z. Diffusion models use a denoising form of score matching.

Q: What does moralising a Bayesian network lose?
+ Marginal independences between parents of a common child
- Every conditional independence, as the graph becomes fully connected
- Nothing
E: Connecting the parents of a collider means the undirected graph can no longer express that they are marginally independent.
:::
