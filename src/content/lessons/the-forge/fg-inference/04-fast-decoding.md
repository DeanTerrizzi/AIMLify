---
id: fast-decoding
title: Speculative Decoding and Serving Systems
summary: Generating several tokens per expensive step without changing the output distribution, plus the architecture of a production LLM serving stack.
minutes: 22
xp: 100
tags: speculative decoding, inference, serving, llm
---

Decoding is slow because each token needs a full pass through a big, memory-bound model. But that pass could check several tokens for nearly the same cost. **Speculative decoding** exploits this: a cheap model guesses ahead, and the big model verifies the guesses in parallel.

## Speculative decoding

1. A small **draft model** (or a cheap mechanism) proposes the next $k$ tokens, one at a time. It's fast.
2. The large **target model** processes all $k$ proposals in **one** forward pass, which costs about the same as generating one token, because decoding is memory-bound.
3. Each drafted token is accepted or rejected with a rule that guarantees the final output follows **exactly** the target model's distribution.

For a drafted token $x$ with target probability $p(x)$ and draft probability $q(x)$:

- **accept** it with probability $\min\!\left(1, \frac{p(x)}{q(x)}\right)$;
- on rejection, sample a replacement from the **residual** distribution $\frac{\max(0,\, p - q)}{\sum \max(0,\, p - q)}$, and discard the rest of the draft.

The result is mathematically identical to sampling from the target model. It isn't an approximation. When the draft agrees with the target most of the time (easy, predictable text), you get several tokens per target pass, and typical speed-ups are 2–3×.

Variants include draft heads attached to the main model (Medusa, EAGLE), lookahead decoding, and n-gram drafts copied from the prompt, which work well for editing and code.

How much does it help? If each drafted token is accepted with probability $\alpha$, a round that drafts $k$ tokens yields on average

$$\frac{1 - \alpha^{k+1}}{1 - \alpha}$$

tokens per pass of the target model (Leviathan and others, 2023). Each round also pays for $k$ draft steps. If one draft step costs a fraction $c$ of a target pass, the speed-up is that number divided by $kc + 1$. A good, cheap draft gives two to three times; a poor or expensive one can make decoding *slower*. Longer drafts help less and less, because each extra token is only reached if all the earlier ones were accepted. Try it in the lab:

:::widget speculative
:::

## Anatomy of a serving stack

A production LLM service is a system, not a model:

- **API gateway**: authentication, rate limits, quotas, request validation.
- **Router and load balancer**: send requests to replicas, with prefix-cache-aware routing where possible.
- **Inference engine** (vLLM, SGLang, TensorRT-LLM and others): continuous batching, paged KV cache, quantised kernels and speculative decoding.
- **Autoscaling** on queue depth and token throughput, with warm pools, since loading a large model takes minutes.
- **Observability**: TTFT, inter-token latency, throughput, GPU memory, errors, cost per million tokens.
- **Safety and policy** filters on inputs and outputs, plus logging for evaluation.

## Choosing what to optimise

Different products need different trade-offs:

- **Chat**: low TTFT and smooth streaming.
- **Batch jobs** (summarising a million documents overnight): pure throughput per dollar, so use big batches, and latency doesn't matter.
- **Agents**: many sequential calls, so per-call latency compounds; caching and smaller models for the easy steps pay off.

:::callout interview Interview insight
"How would you cut our LLM serving cost in half?" Measure first (where does time go: prefill, decode, queueing?), then walk the levers in order of effort: right-size the model (does a smaller or distilled model meet the quality bar?), quantise, enable continuous batching and prefix caching, add speculative decoding, and route easy requests to cheaper models. Re-check quality on your evals after every step.
:::

:::exercise
id: spec-decoding-dist
title: Speculative sampling preserves the distribution
--- prompt
For one token position with target distribution `p` and draft distribution `q` (NumPy arrays over the vocabulary, each summing to 1, with `q > 0` everywhere), the output of speculative sampling is: draw $x \sim q$; accept it with probability $\min(1, p(x)/q(x))$; otherwise draw from the residual $\max(0, p - q)$ normalised. Write `output_distribution(p, q)` that computes, **exactly** (no sampling), the probability of each output token: $q(x)\min(1, p(x)/q(x)) + P(\text{reject})\cdot\text{residual}(x)$. Also return the acceptance probability. Return `(dist, accept_prob)`.
--- starter
import numpy as np

def output_distribution(p, q):
    return np.asarray(q, dtype=float), 1.0
--- solution
import numpy as np

def output_distribution(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    accepted = q * np.minimum(1.0, p / q)
    accept_prob = accepted.sum()
    residual = np.maximum(0.0, p - q)
    if residual.sum() > 0:
        residual = residual / residual.sum()
    return accepted + (1 - accept_prob) * residual, float(accept_prob)
--- tests
import numpy as np
rng = np.random.default_rng(0)
for _ in range(20):
    p = rng.dirichlet(np.ones(10))
    q = rng.dirichlet(np.ones(10))
    dist, acc = output_distribution(p, q)
    assert np.allclose(dist, p), "The output must follow the target distribution p exactly"
    assert 0 <= acc <= 1, "The acceptance probability is a probability"
same, acc_same = output_distribution(np.array([0.5, 0.3, 0.2]), np.array([0.5, 0.3, 0.2]))
assert abs(acc_same - 1.0) < 1e-12, "If the draft equals the target, every token is accepted"
_, acc_far = output_distribution(np.array([0.9, 0.05, 0.05]), np.array([0.05, 0.05, 0.9]))
assert abs(acc_far - 0.15) < 1e-12, "Acceptance probability = Σ min(p, q) = 0.05 + 0.05 + 0.05 = 0.15"
--- hint
The accepted mass for token x is `q(x) * min(1, p(x)/q(x))`, which equals `min(p(x), q(x))`. The rejection probability is one minus its sum.
:::

:::quiz
Q: Does speculative decoding change the distribution of the generated text?
- Yes, slightly; it trades a little quality for speed
+ No; it matches the target model's exactly
- Only at high temperature, when drafts are often wrong
E: Rejection sampling with the residual distribution makes the output exact.

Q: Why can the target model verify k drafted tokens for about the cost of generating one?
+ One pass over k positions reads the weights only once
- Verification skips the attention layers, which take up most of the computing time
- The target model is smaller than the draft model
E: Reading the weights dominates the cost; a few extra positions add little compute.

Q: For a drafted token with q(x) = 0.4 and p(x) = 0.1, what is the probability it is accepted?
= 0.25
E: min(1, p/q) = min(1, 0.25) = 0.25.

Q: For an overnight job summarising millions of documents, what should the serving setup optimise?
+ Throughput per dollar
- Time to first token, for each document
- The smoothness of streaming
E: Nobody is waiting on an individual request, so latency barely matters. Large batches give the most throughput.
:::
