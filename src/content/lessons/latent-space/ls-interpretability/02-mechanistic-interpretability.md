---
id: mechanistic-interpretability
title: Mechanistic Interpretability
summary: Reverse-engineering what networks compute. Features as directions, superposition, sparse autoencoders, circuits such as induction heads, and the toolkit of probes, activation patching, the logit lens and steering.
minutes: 26
xp: 120
tags: interpretability, mechanistic interpretability, sparse autoencoders, circuits, steering
---

Feature attribution asks which inputs mattered. **Mechanistic interpretability** asks a deeper question: what algorithm is the network actually running? The aim is to reverse-engineer trained weights the way you'd reverse-engineer a compiled program: find the variables (features) and the operations on them (circuits). It's one of the most active research areas in AI safety, and research labs actively hire for it.

## Features as directions

The working hypothesis is that networks represent concepts as **directions** in activation space: a "this text is in French" feature is a direction, and how strongly the activation points along it measures how strongly the feature is present. This is the **linear representation hypothesis**, and early evidence came from word-embedding arithmetic (king − man + woman ≈ queen).

In a transformer, the natural place to look is the **residual stream**: every attention head and MLP reads from it and adds its output back, so it acts as a shared communication channel. MLP layers behave partly like key–value memories that write facts into the stream (Geva et al., 2021).

## Superposition

If each neuron represented one concept, interpretability would be easy. Instead many neurons are **polysemantic**: one neuron fires for academic citations, Korean text and HTTP requests. Elhage et al. (2022) explained why with **superposition**: when features are **sparse** (rarely active at the same time), a network can store many more features than it has dimensions, using nearly-orthogonal directions and tolerating a little interference. Neurons are then the wrong unit of analysis.

## Sparse autoencoders

**Sparse autoencoders** (SAEs), a form of dictionary learning, attack superposition directly. Train a wide autoencoder on a model's activations with a sparsity penalty, so each activation is rebuilt from a few of many learned directions:

$$\min\; \lVert a - D\,f(a)\rVert^2 + \lambda\lVert f(a)\rVert_1$$

Here $f(a) = \text{ReLU}(W_e a + b_e)$ is the encoder, the columns of $D$ are the learned feature directions, and a larger $\lambda$ means fewer features active at once. The learned features are often far more interpretable than neurons. Anthropic scaled this to a production model in 2024 (Templeton et al.), extracting millions of features, from specific landmarks to abstract ones like "code with a security vulnerability" or "sycophantic praise". Clamping a Golden Gate Bridge feature high made the model bring the bridge into almost every answer, a vivid demonstration that the features are causally used, not just correlated.

## Circuits

A **circuit** is a set of features and the weights connecting them that implement a behaviour. A famous example is the **induction head** (Olsson et al., 2022), a two-head mechanism for continuing repeated patterns, "[A][B] … [A] → [B]":

1. A **previous-token head** writes "the token before me was [A]" into each position.
2. An **induction head** at the current [A] searches for earlier positions whose previous token was [A], attends to the [B] there, and copies it forward.

Induction heads appear suddenly during training, at the same point as a jump in in-context learning ability, and are thought to contribute substantially to it. Wang et al. (2022) mapped a larger circuit in GPT-2 small that identifies indirect objects ("When Mary and John went to the store, John gave a drink to → Mary").

## The toolkit

- **Linear probes**: train a simple classifier on activations to test whether information is present. A probe shows the information is *decodable*, not that the model *uses* it.
- **Activation patching** (causal tracing): run the model on a clean and a corrupted input, copy one component's activation from the clean run into the corrupted one, and see whether the correct behaviour returns. This localises *where* a computation happens; Meng et al. (2022) used it to find factual recall concentrated in middle-layer MLPs.
- **The logit lens**: decode intermediate residual-stream states with the output unembedding to watch the prediction form layer by layer.
- **Steering**: add a feature direction to the residual stream during generation to push behaviour, or project it out to remove a behaviour. Arditi et al. (2024) found that refusal in many chat models is mediated by a single direction: ablate it and the model stops refusing.

## Why it matters, and the limits

Interpretability could let us check what a model is doing internally rather than relying on its outputs alone: detecting deception, auditing for hidden objectives, debugging failures. The challenges are real: methods that work on small models don't always scale, SAE features don't capture everything, and compelling-looking explanations can be illusions that fail careful causal tests.

:::exercise
id: interp-probe-steer
title: Find, steer and erase a concept direction
--- prompt
Activations are rows of a matrix. Write `concept_direction(pos, neg)`, returning the unit-length difference of the two classes' mean activations; `probe(acts, direction, threshold)`, returning 1 where the projection onto the direction exceeds the threshold and 0 otherwise; `steer(acts, direction, alpha)`, adding `alpha` times the direction to every row; and `erase(acts, direction)`, removing each row's component along the (unit) direction.
--- starter
import numpy as np

def concept_direction(pos, neg):
    return np.zeros(np.asarray(pos).shape[1])

def probe(acts, direction, threshold):
    return np.zeros(len(acts), dtype=int)

def steer(acts, direction, alpha):
    return np.asarray(acts, dtype=float)

def erase(acts, direction):
    return np.asarray(acts, dtype=float)
--- solution
import numpy as np

def concept_direction(pos, neg):
    d = np.asarray(pos, dtype=float).mean(axis=0) - np.asarray(neg, dtype=float).mean(axis=0)
    return d / np.linalg.norm(d)

def probe(acts, direction, threshold):
    return (np.asarray(acts, dtype=float) @ direction > threshold).astype(int)

def steer(acts, direction, alpha):
    return np.asarray(acts, dtype=float) + alpha * direction

def erase(acts, direction):
    a = np.asarray(acts, dtype=float)
    return a - np.outer(a @ direction, direction)
--- tests
import numpy as np
rng = np.random.default_rng(0)
u = rng.normal(size=64)
u /= np.linalg.norm(u)
make = lambda sign, n: rng.normal(size=(n, 64)) + sign * 2.0 * u
pos, neg = make(1, 200), make(-1, 200)
d = concept_direction(pos, neg)
assert abs(np.linalg.norm(d) - 1) < 1e-9 and d @ u > 0.9, "The difference of means should recover the hidden concept direction"
thr = ((pos @ d).mean() + (neg @ d).mean()) / 2
tp, tn = make(1, 300), make(-1, 300)
acc = (probe(tp, d, thr).sum() + (1 - probe(tn, d, thr)).sum()) / 600
assert acc > 0.93, "A linear probe along the direction should classify held-out activations well"
assert probe(steer(tn, d, 4.0), d, thr).mean() > 0.9, "Steering negative examples along the direction should flip the probe"
both = np.vstack([erase(tp, d), erase(tn, d)])
assert np.allclose(both @ d, 0), "After erasure, nothing remains along the direction"
er_acc = (probe(erase(tp, d), d, thr).sum() + (1 - probe(erase(tn, d), d, thr)).sum()) / 600
assert 0.35 < er_acc < 0.65, "With the direction erased, the probe should drop to chance"
assert np.allclose(concept_direction([[1.0, 0.0]] * 3, [[0.0, 1.0]]), [np.sqrt(0.5), -np.sqrt(0.5)]), "Subtract the mean activations, so that a class with more examples doesn't count for more"
assert np.allclose(steer([[1.0, 2.0]], np.array([0.6, 0.8]), 2.0), [[2.2, 3.6]]), "Add alpha times the direction to each row"
--- hint
Difference of means, then divide by its norm. Projections are `acts @ direction`. To erase, subtract `np.outer(acts @ direction, direction)`.
:::

:::quiz
Q: What is superposition?
+ Packing in more features than dimensions
- Adding two models' weights together, layer by layer
- Running two forward passes at once on one GPU
E: Sparse features share the space by using nearly orthogonal directions. It explains why individual neurons are often polysemantic.

Q: What do sparse autoencoders try to recover from a model's activations?
+ A large dictionary of directions, used a few at a time
- The training data, from the activations that it left behind in the final layer
- A smaller copy of the model
E: These directions are easier to interpret than neurons. Sparsity encourages each learned feature to mean one thing.

Q: A linear probe decodes sentiment from layer 10 with 95% accuracy. What does this show?
+ Sentiment information is linearly decodable there, but not that the model uses it
- The model definitely uses sentiment for its predictions
- Layer 10 computes sentiment and nothing else
E: Causal tests such as activation patching or steering are needed to show use.

Q: What pattern does an induction head implement?
+ After [A][B], it predicts [B] when [A] returns
- Always attend to the first token of the sequence
- Count the tokens in the context, one after another
E: It works together with a previous-token head and is linked to in-context learning.
:::
