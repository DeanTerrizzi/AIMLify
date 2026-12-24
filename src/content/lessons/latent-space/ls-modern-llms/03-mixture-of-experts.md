---
id: mixture-of-experts
title: Mixture-of-Experts in Depth
summary: How sparse models with hundreds of billions of parameters run each token through only a few billion. Gates and routers; why routers collapse; auxiliary losses, capacity limits and DeepSeek's bias balancing; expert-choice routing; fine-grained and shared experts; the systems side; and what experts actually learn.
minutes: 30
xp: 130
tags: mixture of experts, moe, routing, load balancing, sparse models, llm
added: 0.5.0
---

The efficient architectures lesson introduced mixture-of-experts (MoE): a router sends each token to $k$ of $E$ expert MLPs, so the model holds many parameters but uses few per token. Many leading open models are now built this way:
- **Mixtral 8x7B:** 47 billion parameters, 13 billion active per token.
- **DeepSeek-V3:** 671 billion parameters, 37 billion active.
- **Llama 4 Maverick:** about 400 billion parameters, 17 billion active, across 128 experts.

This lesson covers the details that make MoE work, and the ways it fails.

## Gates and routers

For a token $x$, the router computes a score for each expert from $xW_r$, where $W_r$ is a $d \times E$ matrix. It picks the top $k$ experts, and the layer outputs:

$$y = \sum_{i \in \text{top-}k} g_i\, E_i(x)$$

The gate values $g_i$ come in several flavours:
- **Switch Transformer** (top-1): $g_i$ is the expert's probability under a softmax over *all* experts.
- **Mixtral** (top-2): a softmax over just the chosen experts' scores, so the gates sum to 1.
- **DeepSeek-V3** (top-8 of 256): a sigmoid score for each expert, divided by the sum over the chosen ones.

The choice matters more than it looks. The router only learns through the gates of the experts it picked. With top-1 routing and gates renormalised over the chosen expert, the gate is always exactly 1, so the router receives no gradient from the main loss at all. That's why Switch uses the unnormalised probability.

## Why routers collapse

Routing has a rich-get-richer dynamic. An expert that happens to receive more tokens early gets more training, becomes better at them, and so earns a higher score and still more tokens. Left alone, the router often ends up sending almost everything to a few experts:
- **Idle experts** receive no tokens and learn nothing, so their parameters are wasted.
- **Overloaded experts** become a bottleneck, because in a parallel system each expert's GPU can process only so many tokens per batch.

The lab trains a small mixture on 2-D points. Watch what happens without balancing, then try each remedy.

:::widget moe
:::

## Balancing the load

**An auxiliary loss.** The Switch Transformer adds a term to the loss:

$$L_{\text{aux}} = \alpha\,E \sum_{i=1}^{E} f_i\,P_i$$

Here $f_i$ is the fraction of tokens actually sent to expert $i$, and $P_i$ is the router's mean probability for it. Perfectly balanced routing gives $L_{\text{aux}} = \alpha$, and concentrating tokens on fewer experts raises it, up to $\alpha E$ when one expert takes everything. $f_i$ counts discrete choices and has no gradient, but $P_i$ does: the loss pushes down the router's probabilities for exactly the experts that are receiving too many tokens. Switch used $\alpha = 0.01$. Too large a weight trades away model quality for balance.

**A capacity limit.** Each expert accepts at most

$$C = \text{CF} \times \frac{T\,k}{E}$$

tokens per batch of $T$ tokens, where CF is the **capacity factor**. Tokens beyond that are *dropped*: they skip the layer and pass on through the residual connection. A capacity factor of 1.0 to 1.25 is typical in training. Larger values drop less but waste more padding and memory.

**Router z-loss.** Large router logits make training unstable, particularly in 16-bit arithmetic. ST-MoE (2022) added a small penalty on the squared log-sum-exp of the router's logits. Switch also kept its router computations in 32-bit precision.

**Bias balancing without a loss.** DeepSeek-V3 adds a bias $b_i$ to each expert's score, used *only* to choose the top $k$. The gate values still come from the unbiased scores. After each step, an overloaded expert's bias goes down by a small amount $\gamma$, and an underloaded one's goes up. This balances the load without adding a loss term that competes with the language modelling objective. DeepSeek-V3 kept only a very small extra balance loss within each sequence, and dropped no tokens at all.

**Expert-choice routing.** Zhou and colleagues (2022) turned routing around: each expert picks its top $C$ tokens, rather than each token picking experts. The balance is perfect by construction, and important tokens can get several experts. But some tokens get none, and a token's routing depends on the other tokens in the batch. In a model that generates text, that means information from later tokens can leak into earlier ones, so expert choice is rarely used for decoder-only language models.

## Fine-grained and shared experts

**Fine-grained experts.** DeepSeekMoE split each expert into several smaller ones and routed each token to proportionally more of them. The compute per token stays the same, but the number of possible combinations explodes. Choosing 2 of 16 experts allows 120 combinations, while choosing 8 of 64 allows about 4.4 billion. Each small expert can then specialise more narrowly.

**Shared experts.** One or more experts run for every token, holding knowledge that all tokens need, so the routed experts don't each have to learn it again. DeepSeek-V3 has one shared expert and 256 routed ones, of which each token uses 8.

## The systems side

**Memory.** Every expert must be held in memory, even though each token uses a few. DeepSeek-V3's 671 billion parameters need about 671 GB at 8 bits per parameter, before any KV cache.

**Communication.** With expert parallelism (see the sharded training lesson), each MoE layer sends every token's hidden vector to the GPUs holding its experts with an all-to-all, then gathers the results with another. To limit network traffic, DeepSeek-V3 sends each token to experts on at most 4 nodes.

**Inference.** When generating one token for one user, only the $k$ chosen experts' weights are read, so a sparse model is fast. A large batch of users, though, touches nearly every expert at each step. MoE models are therefore served with large batches spread over many GPUs, so that each GPU's experts get enough tokens to keep busy.

**Upcycling.** Training a mixture from scratch is not the only option. *Sparse upcycling* copies a trained dense model's MLP into every expert, adds a fresh router, and continues training, which reuses the dense model's compute.

## What do experts learn?

It is tempting to imagine a biology expert and a law expert. Analyses tell a different story. Mixtral's authors found no clear assignment of experts to topics: research papers, biology abstracts and philosophy were spread across the experts in much the same way. Routing followed syntax more than subject. For example, the word `self` and the indentation in Python code tended to go to particular experts, and consecutive tokens often went to the same expert. Experts are a way of adding capacity cheaply, not a set of human-readable specialists.

:::exercise
id: moe-balance
title: Routing, capacity and balance
--- prompt
Implement these in Python with NumPy.

- `switch_aux_loss(probs, choice, n_experts)`: the Switch auxiliary loss without the α factor. `probs` has shape `(T, E)`, and `choice` holds each token's chosen expert.
- `keep_within_capacity(choice, n_experts, capacity_factor, k=1)`: `choice` has shape `(T,)` or `(T, k)`. The capacity is `int(capacity_factor * T * k / n_experts)`. Go through tokens in order, and each token's choices in order, letting each expert accept tokens until it is full. Return a boolean array of shape `(T, k)` marking what was kept.
- `biased_top_k(scores, bias, k)`: choose each token's top `k` experts by `scores + bias`, highest first. The gates are the *unbiased* scores of the chosen experts, divided by their sum. Return `(idx, gates)`.
- `update_bias(bias, idx, n_experts, speed)`: count each expert's load in `idx`, and move each bias by `speed` towards balance: down if the load is above the mean load, up if below, unchanged if equal.
- `simulate_balancing(n_tokens, n_experts, k, steps, speed, seed=0)`: experts have a built-in skew, `np.linspace(1.5, -1.5, n_experts)`. At each step, draw scores as the sigmoid of `rng.normal(size=(n_tokens, n_experts)) + skew` with `rng = np.random.default_rng(seed)`, route with `biased_top_k`, and update the bias. Return each expert's share of the last step's assignments.
- `expert_choice(scores, capacity)`: each expert picks its `capacity` highest-scoring tokens. Return an array of shape `(E, capacity)` of token indices, best first.
--- starter
import math

import numpy as np


def switch_aux_loss(probs, choice, n_experts):
    return float(np.mean(probs))


def keep_within_capacity(choice, n_experts, capacity_factor, k=1):
    choice = np.asarray(choice).reshape(len(choice), -1)
    return np.ones(choice.shape, dtype=bool)


def biased_top_k(scores, bias, k):
    scores = np.asarray(scores, dtype=float) + bias
    idx = np.argsort(-scores, axis=1)[:, :k]
    gates = np.take_along_axis(scores, idx, axis=1)
    return idx, gates / gates.sum(axis=1, keepdims=True)


def update_bias(bias, idx, n_experts, speed):
    return bias


def simulate_balancing(n_tokens, n_experts, k, steps, speed, seed=0):
    return np.full(n_experts, 1 / n_experts)


def expert_choice(scores, capacity):
    scores = np.asarray(scores, dtype=float)
    return np.argsort(-scores, axis=1)[:, :capacity]
--- solution
import math

import numpy as np


def switch_aux_loss(probs, choice, n_experts):
    probs = np.asarray(probs, dtype=float)
    f = np.bincount(np.asarray(choice), minlength=n_experts) / len(choice)
    return n_experts * float(np.sum(f * probs.mean(axis=0)))


def keep_within_capacity(choice, n_experts, capacity_factor, k=1):
    choice = np.asarray(choice).reshape(len(choice), -1)
    capacity = int(capacity_factor * choice.shape[0] * k / n_experts)
    used = np.zeros(n_experts, dtype=int)
    kept = np.zeros(choice.shape, dtype=bool)
    for t in range(choice.shape[0]):
        for j in range(choice.shape[1]):
            e = choice[t, j]
            if used[e] < capacity:
                used[e] += 1
                kept[t, j] = True
    return kept


def biased_top_k(scores, bias, k):
    scores = np.asarray(scores, dtype=float)
    idx = np.argsort(-(scores + bias), axis=1, kind="stable")[:, :k]
    gates = np.take_along_axis(scores, idx, axis=1)
    return idx, gates / gates.sum(axis=1, keepdims=True)


def update_bias(bias, idx, n_experts, speed):
    load = np.bincount(np.ravel(idx), minlength=n_experts)
    return bias + speed * np.sign(load.mean() - load)


def simulate_balancing(n_tokens, n_experts, k, steps, speed, seed=0):
    rng = np.random.default_rng(seed)
    skew = np.linspace(1.5, -1.5, n_experts)
    bias = np.zeros(n_experts)
    for _ in range(steps):
        scores = 1 / (1 + np.exp(-(rng.normal(size=(n_tokens, n_experts)) + skew)))
        idx, _ = biased_top_k(scores, bias, k)
        bias = update_bias(bias, idx, n_experts, speed)
    return np.bincount(np.ravel(idx), minlength=n_experts) / idx.size


def expert_choice(scores, capacity):
    scores = np.asarray(scores, dtype=float)
    return np.argsort(-scores, axis=0, kind="stable")[:capacity].T
--- tests
import math

import numpy as np

assert abs(switch_aux_loss(np.full((4, 4), 0.25), [0, 1, 2, 3], 4) - 1.0) < 1e-12, "Perfect balance gives 1"
assert abs(switch_aux_loss(np.tile([1.0, 0, 0, 0], (4, 1)), [0, 0, 0, 0], 4) - 4.0) < 1e-12, "Total collapse gives E"
assert abs(switch_aux_loss([[0.7, 0.3], [0.4, 0.6]], [0, 0], 2) - 1.1) < 1e-12, f"f = [1, 0] and P = [0.55, 0.45]. Got {switch_aux_loss([[0.7, 0.3], [0.4, 0.6]], [0, 0], 2)}"

kept = keep_within_capacity([0, 0, 0, 1], 2, 1.0)
assert kept.shape == (4, 1) and kept.ravel().tolist() == [True, True, False, True], f"Capacity 2: expert 0's third token is dropped. Got {kept.ravel().tolist()}"
assert keep_within_capacity([0, 0, 0, 1], 2, 1.5).all(), "Capacity 3 keeps everything"
two = keep_within_capacity([[0, 1], [0, 1], [0, 2], [0, 3]], 4, 1.0, k=2)
assert two.tolist() == [[True, True], [True, True], [False, True], [False, True]], f"Got {two.tolist()}"

idx, gates = biased_top_k([[0.9, 0.8, 0.1], [0.2, 0.9, 0.85]], np.array([0.0, 0.0, 0.5]), 2)
assert np.asarray(idx).tolist() == [[0, 1], [2, 1]], f"The bias changes the choice. Got {np.asarray(idx).tolist()}"
assert np.allclose(gates, [[0.9 / 1.7, 0.8 / 1.7], [0.85 / 1.75, 0.9 / 1.75]]), "Gates use the scores without the bias"

assert np.allclose(update_bias(np.zeros(3), np.array([[0, 1], [0, 1], [0, 2]]), 3, 0.1), [-0.1, 0.0, 0.1]), "Loads 3, 2, 1 around a mean of 2"

skewed = simulate_balancing(512, 8, 2, 300, 0.0)
balanced = simulate_balancing(512, 8, 2, 300, 0.001)
assert abs(skewed.sum() - 1) < 1e-9 and abs(balanced.sum() - 1) < 1e-9, "Return shares that sum to 1"
assert skewed.max() * 8 > 2.5, f"Without bias updates, the favoured experts take far more than their share. Got {skewed.max() * 8:.2f}× the even share"
assert balanced.max() * 8 < 1.25, f"With bias updates, every expert ends close to its even share. Got {balanced.max() * 8:.2f}×"

chosen = expert_choice([[0.9, 0.1], [0.8, 0.2], [0.1, 0.7], [0.3, 0.6]], 2)
assert np.asarray(chosen).tolist() == [[0, 1], [2, 3]], f"Each expert takes its 2 best tokens. Got {np.asarray(chosen).tolist()}"
both = expert_choice([[0.9, 0.8], [0.85, 0.7], [0.1, 0.2], [0.2, 0.1]], 2)
assert 4 - len(np.unique(both)) == 2, "Here both experts pick the same tokens, so two tokens get no expert at all"
assert len(simulate_balancing(4, 8, 1, 1, 0.0)) == 8, "Return a share for every expert, even one that got no tokens"
--- hint
For the auxiliary loss, `np.bincount(choice, minlength=E) / T` gives `f`, and `probs.mean(axis=0)` gives `P`. For biased routing, sort by `scores + bias` but take the gates from `scores` with `np.take_along_axis`. `np.sign(load.mean() - load)` gives the direction of each bias update. For expert choice, sort each *column* of the scores.
:::

:::quiz
Q: A batch has 1,024 tokens, 8 experts and top-2 routing, with a capacity factor of 1.25. How many tokens can each expert accept?
= 320 ~ 0
E: 1.25 × 1,024 × 2 / 8 = 320.

Q: What is the Switch auxiliary loss, without its α factor, when tokens and router probabilities are spread perfectly evenly?
= 1 ~ 0
E: E × Σ (1/E)(1/E) = 1. Total collapse onto one expert gives E.

Q: Why does Switch weight its single chosen expert by the full softmax probability, rather than renormalising over the chosen expert?
+ Otherwise the router would get no gradient from the loss
- It makes the experts smaller, so that more of them fit on each of the GPUs
- It prevents tokens from being dropped
- Renormalising is too expensive to compute
E: Renormalised over one expert, the gate is always 1. The router learns only through the gates of the experts it chose, so the gate must depend on the router's scores.

Q: In DeepSeek-V3's bias balancing, what does an expert's bias affect?
+ Only which experts are chosen; the gate values use the unbiased scores
- Only the gate values, not the choice
- The expert's own weights
- The learning rate of the expert
E: The bias steers tokens towards underused experts without distorting how much each chosen expert's output counts.

Q: How many ways can a token choose 2 of 16 experts?
= 120 ~ 0
E: 16 × 15 / 2 = 120. Choosing 8 of 64 allows about 4.4 billion, the motivation for fine-grained experts.

Q: Why is expert-choice routing rarely used in decoder-only language models?
+ Information can leak from later tokens to earlier ones
- It always leaves some of the experts idle, which wastes memory
- It cannot use more than one expert per token
- It requires a separate router for every layer and token
E: Experts choose among all the tokens in a batch, including future ones in the same sequence.

Q: What percentage of DeepSeek-V3's 671 billion parameters is active for each token?
= 5.5 ~ 0.2
E: 37 / 671 ≈ 5.5%. The rest must still sit in memory.
:::
