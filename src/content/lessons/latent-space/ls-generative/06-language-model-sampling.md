---
id: language-model-sampling
title: Decoding and Sampling from Language Models
summary: Turning next-token probabilities into text. Greedy and beam search, temperature, top-k, top-p and min-p, repetition penalties, constrained decoding, best-of-n and self-consistency.
minutes: 22
xp: 100
tags: sampling, decoding, temperature, top-p, llm
---

A language model only outputs a probability distribution over the next token. **How** you pick from that distribution, the decoding strategy, changes the output as much as many model improvements do. The same model can be repetitive, creative, incoherent or reliable depending on a few numbers.

## Deterministic decoding

- **Greedy** decoding always takes the most likely token. It's fast and reproducible, but in open-ended generation it often falls into **repetition loops**, because once a phrase repeats, repeating it again becomes even more likely.
- **Beam search** keeps the $b$ most likely partial sequences at each step. It suits tasks with one right answer and short outputs, such as translation and speech recognition, but in open-ended generation it produces bland, generic, repetitive text: the most likely sequence is not the most human-like one (Holtzman et al., 2019).

## Temperature

Divide the logits by a temperature $T$ before the softmax:

$$p_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}.$$

$T < 1$ sharpens the distribution towards the top token ($T \to 0$ is greedy); $T > 1$ flattens it, raising the chance of rare tokens. Temperature alone has a weakness: the long tail of thousands of individually unlikely tokens adds up, so at high temperatures you eventually sample nonsense.

## Truncation: cutting off the tail

- **Top-k** (Fan et al., 2018) keeps only the $k$ most likely tokens. A fixed $k$ is too many when the model is confident and too few when many continuations are reasonable.
- **Top-p**, or nucleus sampling (Holtzman et al., 2019), keeps the smallest set of top tokens whose probabilities add up to at least $p$, so the candidate set grows and shrinks with the model's uncertainty.
- **Min-p** keeps tokens whose probability is at least a fraction of the top token's probability, which scales the cut-off with the model's confidence.

The kept probabilities are renormalised before sampling. A typical pipeline applies temperature, then top-k, then top-p.

:::widget sampling
{"temperature": 1}
:::

## Other controls

- **Repetition, frequency and presence penalties** lower the logits of tokens that have already appeared.
- **Stop sequences and length limits** end generation cleanly.
- **Constrained decoding** masks out tokens that would break a grammar (valid JSON, a regex, a function signature), which guarantees well-formed structured output (see the structured-output lesson).
- **Logit bias** pushes specific tokens up or down, which is useful for classification-by-generation.

## Spending more samples

- **Best-of-n**: sample $n$ candidates and pick the best by a reward model, a verifier, or unit tests for code.
- **Self-consistency** (Wang et al., 2022): sample several reasoning chains at moderate temperature and take the majority answer. It reliably improves maths and logic accuracy.
- These are forms of **test-time compute**: more inference spending buys better answers, a theme the Reasoning & Test-Time Compute module develops.

:::callout tip Practical defaults
Low temperature (0 to 0.3) for extraction, classification, code and anything graded; moderate (0.7 to 1.0) with top-p around 0.9 to 0.95 for open-ended writing; several samples plus voting or verification when correctness matters and you can afford it. Reasoning models are an exception: check their documentation first, because some reject any temperature but the default, and Google advises leaving Gemini 3 at its default of 1.0. Note that temperature 0 isn't always perfectly reproducible on GPUs, because floating-point results can depend on how requests are batched.
:::

:::exercise
id: sampling-filters
title: Temperature, top-k and top-p
--- prompt
Write `shape_probs(logits, temperature=1.0, top_k=None, top_p=None)` returning the final sampling distribution as a NumPy array: apply temperature to the logits and take a (stable) softmax; if `top_k` is set, keep only the `k` largest probabilities; if `top_p` is set, sort the remaining probabilities in descending order and keep the smallest prefix whose sum is at least `top_p`; finally renormalise so the result sums to 1. Removed tokens get probability exactly 0.
--- starter
import numpy as np

def shape_probs(logits, temperature=1.0, top_k=None, top_p=None):
    z = np.asarray(logits, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()
--- solution
import numpy as np

def shape_probs(logits, temperature=1.0, top_k=None, top_p=None):
    z = np.asarray(logits, dtype=float) / temperature
    p = np.exp(z - z.max())
    p = p / p.sum()
    if top_k is not None:
        cut = np.argsort(-p, kind='stable')[top_k:]
        p[cut] = 0.0
        p = p / p.sum()
    if top_p is not None:
        order = np.argsort(-p, kind='stable')
        cum = np.cumsum(p[order])
        keep = int(np.searchsorted(cum, top_p) + 1)
        p[order[keep:]] = 0.0
        p = p / p.sum()
    return p
--- tests
import numpy as np
logits = np.log([0.5, 0.3, 0.15, 0.05])
assert np.allclose(shape_probs(logits), [0.5, 0.3, 0.15, 0.05]), "Temperature 1 with no truncation returns the model's distribution"
cold = shape_probs(logits, temperature=0.05)
assert cold[0] > 0.999, "A very low temperature approaches greedy decoding"
hot = shape_probs(logits, temperature=100.0)
assert np.allclose(hot, 0.25, atol=0.01), "A very high temperature approaches uniform"
assert np.allclose(shape_probs(logits, top_k=2), [0.625, 0.375, 0, 0]), "Top-k = 2 keeps and renormalises the two most likely tokens"
assert np.allclose(shape_probs(logits, top_p=0.7), [0.625, 0.375, 0, 0]), "Top-p = 0.7 keeps 0.5 + 0.3 = 0.8, the smallest prefix reaching 0.7"
assert np.allclose(shape_probs(logits, top_p=0.4), [1, 0, 0, 0]), "Top-p = 0.4: the top token alone already reaches it"
assert np.allclose(shape_probs(logits, top_p=0.9), [0.5 / 0.95, 0.3 / 0.95, 0.15 / 0.95, 0]), "Top-p = 0.9 needs the first three tokens"
p = shape_probs([1.0, 3.0, 2.0], top_k=1)
assert np.allclose(p, [0, 1, 0]), "Work with token positions: the largest logit isn't always first"
--- hint
Sort indices by descending probability with `np.argsort(-p)`. For top-p, `np.cumsum` over the sorted probabilities, then find the first position where the running sum reaches `top_p` (`np.searchsorted` does this) and zero everything after it.
:::

:::quiz
Q: What does setting the temperature below 1 do?
+ Sharpens the distribution towards the most likely tokens
- Flattens the distribution
- Removes low-probability tokens entirely
E: Dividing logits by T < 1 magnifies the differences between them.

Q: Token probabilities are 0.6, 0.25, 0.1 and 0.05. How many tokens does top-p = 0.8 keep?
= 2
E: 0.6 alone is below 0.8; 0.6 + 0.25 = 0.85 reaches it.

Q: Why does beam search tend to produce bland text in open-ended generation?
+ The likeliest sequences are generic and repetitive
- It samples too randomly, so that one odd word throws off the rest of the sentence
- It can only produce one token
E: Human writing is rarely the single most probable continuation.

Q: What is self-consistency?
+ Sampling several reasoning chains and taking the majority answer
- Using temperature 0
- Fine-tuning a model on its own outputs
E: Different chains make different mistakes, and voting cancels many of them.
:::
