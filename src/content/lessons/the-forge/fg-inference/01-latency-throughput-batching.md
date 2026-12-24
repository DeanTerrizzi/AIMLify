---
id: latency-throughput-batching
title: Latency, Throughput and Batching
summary: The metrics of serving (time to first token, inter-token latency, throughput, tail latency), why decoding is memory-bound, and how static, dynamic and continuous batching trade latency for throughput.
minutes: 22
xp: 90
tags: inference, serving, batching, latency
---

Training happens once; inference happens every time a user asks something, potentially billions of times. For most AI products, serving cost and speed matter more than training cost. This module is about making inference fast and cheap without breaking quality.

## The metrics

- **Latency**: how long one request takes. For generative models, split it into **time to first token (TTFT)**, which users feel as responsiveness, and **inter-token latency** (how fast text streams).
- **Throughput**: tokens or requests served per second, per GPU. Throughput per dollar is what the business pays for.
- **Tail latency**: the 95th or 99th percentile (p95, p99). Averages hide the slow requests that users remember and that time out.

Latency and throughput pull against each other. Batching more requests together raises throughput but can make each request wait longer.

## Prefill and decode

Serving an LLM request has two phases:

1. **Prefill**: process the whole prompt in one parallel pass. It's compute-bound, like training, and its time grows with the prompt length; it determines most of TTFT.
2. **Decode**: generate the output one token at a time. Each step needs every weight but does only a little maths per weight, so at small batch sizes it's **memory-bandwidth-bound**.

At batch size 1, a model with $W$ bytes of weights on a GPU with bandwidth $B$ generates at most about $B / W$ tokens per second. A 7B model in bf16 (14 GB) on a GPU with 3.35 TB/s manages roughly 240 tokens/s, however fast the compute units are.

## Batching

Because decode steps are memory-bound, serving several sequences at once is nearly free: the weights are read once per step whatever the batch size, until the batch gets large enough to become compute-bound. Throughput rises almost linearly with batch size for a long way. (Each sequence still has to read its own KV cache, so the gain is smaller when contexts are long.)

- **Static batching**: wait for a batch, run it to completion. Short requests finish early and their slots sit idle until the longest one is done.
- **Dynamic batching**: collect requests for a few milliseconds, then run whatever arrived. Good for fixed-size models like classifiers.
- **Continuous (in-flight) batching**: for generation, add new requests to the running batch at every decode step and remove finished ones immediately. It's used by modern LLM servers such as vLLM, SGLang and TensorRT-LLM.

:::widget batching
:::

## Other levers

- **Smaller or quantised models** (next lessons) reduce the bytes read per step.
- **Caching**: reuse the KV cache of shared prompt prefixes (system prompts, few-shot examples), or cache whole responses to repeated questions.
- **Streaming** output improves perceived latency even when total time is unchanged.
- **Autoscaling** on queue length rather than CPU usage; LLM servers are rarely CPU-bound.

:::exercise
id: serve-decode-model
title: A roofline model of LLM decoding
--- prompt
Write `decode_step(params, bytes_per, batch, peak_tflops, bw_tbs)` that estimates one decode step for `batch` sequences: memory time = `params × bytes_per / (bw_tbs × 1e12)` (the weights are read once per step), compute time = `2 × params × batch / (peak_tflops × 1e12)`, and step time = the larger. Return `(step_seconds, tokens_per_second)`, where tokens per second is `batch / step_seconds`.
--- starter
def decode_step(params, bytes_per, batch, peak_tflops, bw_tbs):
    return 1.0, float(batch)
--- solution
def decode_step(params, bytes_per, batch, peak_tflops, bw_tbs):
    t_mem = params * bytes_per / (bw_tbs * 1e12)
    t_compute = 2 * params * batch / (peak_tflops * 1e12)
    t = max(t_mem, t_compute)
    return t, batch / t
--- tests
t1, tps1 = decode_step(7e9, 2, 1, 989, 3.35)
assert abs(tps1 - 3.35e12 / 14e9) < 1e-6, "At batch 1, tokens/s ≈ bandwidth / weight bytes ≈ 239"
t32, tps32 = decode_step(7e9, 2, 32, 989, 3.35)
assert t32 == t1 and abs(tps32 / tps1 - 32) < 1e-9, "Up to the ridge point, 32 sequences take the same time per step: 32× the throughput"
t1024, tps1024 = decode_step(7e9, 2, 1024, 989, 3.35)
assert t1024 > t1, "At very large batches the step becomes compute-bound and gets slower"
assert tps1024 < 1024 * tps1, "…so throughput stops scaling linearly"
_, tps_int4 = decode_step(7e9, 0.5, 1, 989, 3.35)
assert abs(tps_int4 / tps1 - 4) < 1e-9, "4-bit weights quadruple batch-1 decode speed"
assert abs(t1024 - 2 * 7e9 * 1024 / 989e12) < 1e-12, "Compute-bound: 2 FLOPs per parameter for each sequence, at the peak rate"
--- hint
Compute both times and take the maximum; throughput is batch divided by the step time.
:::

:::quiz
Q: Which part of an LLM request mostly determines the time to first token?
+ Prefill, processing the prompt
- Decode
- Tokenising the output
E: The first output token can't be produced until the whole prompt has been processed.

Q: Roughly how many tokens per second can a 14 GB model decode at batch size 1 on a GPU with 2.8 TB/s of memory bandwidth?
= 200
E: Bandwidth / weight bytes = 2.8 × 10¹² / 1.4 × 10¹⁰ = 200 tokens/s.

Q: Why does continuous batching beat static batching for LLM serving?
+ New requests fill slots as soon as others finish
- It uses less memory per token than a fixed batch would
- It makes each token's computation faster than before
E: That keeps the GPU busy. Static batching wastes slots while waiting for the longest request.

Q: Why do teams track p99 latency instead of only the average?
+ Averages hide the slowest requests
- p99 is easier to compute, because it needs only one request in a hundred
- The average is always zero
E: Tail latency is what breaks user experience and downstream services.
:::
