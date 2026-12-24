---
id: serving-at-scale
title: Serving at Scale
summary: Running a model for millions of users on a fleet of GPUs. Queueing theory for capacity planning and why one shared queue beats many; routing with two random choices and with cached prefixes; separate pools for prefill and decode; many fine-tuned models on one fleet; autoscaling and cold starts; surviving overload; burn-rate alerts; and the cost of a million tokens.
minutes: 30
xp: 130
tags: serving, queueing, load balancing, autoscaling, disaggregated inference, slo, inference cost
added: 0.5.0
---

The inference module showed how one server turns requests into tokens quickly, and the reliability lesson introduced percentiles, the M/M/1 queue, Little's law and SLOs. This lesson scales up to a fleet: hundreds of replicas, many models, traffic that doubles in minutes, and a budget.

## One queue beats many

A replica that is busy 90% of the time makes an M/M/1 request wait, on average, 9 service times before it starts. Now take 10 such replicas. If each has its own queue, nothing changes: 9 service times. If they share **one queue**, so that any free replica takes the next request, the wait falls to 0.67 service times, 13 times less, at the same utilisation and the same cost.

This is the **M/M/c** queue, worked out by Agner Erlang in 1917 for telephone exchanges. With arrival rate $\lambda$, service rate $\mu$ per server, $c$ servers and offered load $a = \lambda/\mu$, the mean wait in the queue is:

$$W_q = \frac{C(c, a)}{c\mu - \lambda}$$

Here $C(c, a)$, the **Erlang C** formula, is the probability that an arriving request finds every server busy. The bigger the pool, the higher the utilisation it can run at with the same wait: 100 replicas at 90% wait only 2% of a service time. Large fleets are efficient partly for this reason, and the load balancer's job is to make many replicas behave like one shared queue.

**Variability matters as much as utilisation.** For a single server with any distribution of service times, the Pollaczek–Khinchine formula gives the mean wait:

$$W_q = \frac{1 + C_s^2}{2}\cdot\frac{\rho\,\mathbb{E}[S]}{1-\rho}$$

where $C_s$ is the service time's standard deviation divided by its mean. Constant service times ($C_s = 0$) halve the M/M/1 wait, and exponential ones ($C_s = 1$) give exactly M/M/1. LLM requests are far more variable: one asks for a word and the next for an essay, so $C_s$ of 2 or 3 is plausible. With $C_s = 3$, a first-come, first-served server makes everyone wait 5 times as long as M/M/1, because short requests queue behind long ones.

Continuous batching is the cure. Every running request gets a share of each step, so the server behaves much like a **processor-sharing** queue. For processor sharing, the mean time in the system is $\mathbb{E}[S]/(1-\rho)$ *whatever* the distribution of service times, so long requests no longer hold up short ones. When the batch is full, though, new requests still wait in an ordinary queue.

## Routing requests

A load balancer sends each request to a replica. The options:
- **Random or round robin.** These ignore load, so busy replicas keep getting work. Throw 10,000 requests at 10,000 servers at random and the busiest gets about 7.
- **Least loaded.** This needs fresh load information from every replica. With many balancers and slightly stale information, they all pick the same idle replica at once and swamp it, which is called **herding**.
- **Power of two choices.** Pick two replicas at random and send the request to the less loaded one. This needs almost no information, yet the busiest of the 10,000 servers now gets about 3. In general the maximum falls from about $\ln n / \ln \ln n$ to about $\ln \ln n / \ln 2$. In a queueing system at 99% load, the mean time in the system falls from 100 service times to about 5.4.

For an LLM server, "load" isn't the number of requests. Use the tokens waiting to be processed, the share of the KV cache in use, or the running batch size.

**Prefix-aware routing.** Many requests share a long prefix: the same system prompt, the same documents, or the earlier turns of a conversation. A replica that already holds that prefix's KV cache can skip most of the prefill. Routers such as SGLang's and NVIDIA Dynamo's send each request to the replica with the longest matching cached prefix, unless that replica is overloaded. Without the load limit, one popular prefix would swamp one replica. Consistent hashing with bounded loads does the same job with a guarantee: each prefix has a preferred replica, but no replica takes more than a set multiple of the average load.

## Separating prefill from decode

Users notice two latencies: the **time to first token** (TTFT), which is mostly prefill, and the **time per output token** (TPOT), which is decode. Prefill is compute-bound, decode is memory-bound, and running both on one GPU makes them interfere. A long prompt's prefill stalls every ongoing decode, and a GPU tuned for big decode batches is the wrong shape for prefill.

Two fixes:
- **Chunked prefill.** Split long prompts into chunks of a few hundred tokens and mix each chunk into a decode step. Decodes are delayed by at most one chunk's work instead of a whole prompt's.
- **Disaggregation.** Run prefill and decode on separate pools of GPUs, as DistServe, Splitwise, Moonshot's Mooncake and DeepSeek's deployments do. Each pool gets its own parallelism and batch sizes, tuned to its own target.

Disaggregation's cost is moving the KV cache from the prefill GPU to the decode GPU. A 70-billion-parameter model with grouped-query attention (80 layers, 8 key-value heads of 128 dimensions, 16-bit values) stores 320 KiB per token. A 4,096-token prompt therefore produces 1.34 GB, which takes about 27 ms over a 50 GB/s network link. Sending each layer's cache as soon as it is computed hides most of that.

The pools are sized separately. With $\lambda$ requests per second of $L_{\text{in}}$ prompt tokens, and each prefill GPU processing $T_{\text{prefill}}$ tokens per second within the TTFT target:

$$G_{\text{prefill}} = \left\lceil \frac{\lambda\,L_{\text{in}}}{T_{\text{prefill}}} \right\rceil$$

The decode pool is the same calculation with output tokens and each decode GPU's throughput at the largest batch that still meets the TPOT target. The measure of success is **goodput**: the number of requests per second that meet *both* targets.

## Many models on one fleet

Fine-tuning with LoRA produces many small adapters for one base model, perhaps one per customer. Giving each its own GPUs would waste almost all of them. Systems such as S-LoRA and Punica instead load the base model once and keep thousands of adapters in CPU memory, copying them to the GPU as needed. A single batch can mix requests for different adapters: the base model's large matrix multiplications are shared by the whole batch, and a custom kernel adds each request's small low-rank term. A rank-16 adapter on the four attention matrices of a 7-billion-parameter model takes 34 MB, a quarter of a percent of the base model, so thousands fit.

## Autoscaling and cold starts

Traffic follows the day, and spikes arrive without warning. Adding a replica is slow, though. A node must be found, the container started, the weights loaded (140 GB at 2 GB/s takes 70 seconds) and the kernels warmed up, so it can take minutes. Some practical consequences:
- **Scale on leading signals.** The request rate, queue length and KV cache use rise before latency does. CPU usage says little about a GPU server.
- **Keep headroom.** If a new replica takes 3 minutes and traffic can grow by a fraction $g$ in 3 minutes, today's utilisation must leave room for that growth.
- **Predict the routine.** Scale up ahead of the daily peak, rather than reacting to it.
- **Start faster.** Cache weights on local disks or in host memory, load them from peers rather than remote storage, and restore an already-initialised process from a snapshot.
- **Scaling to zero saves money,** but the first user then waits for a cold start.

To keep utilisation below $\rho_{\max}$ even after growth $g$:

$$\rho_{\text{now}} \le \frac{\rho_{\max}}{1 + g}$$

## Surviving overload

When requests arrive faster than they can be served, the queue grows without limit. Every request then waits so long that it times out, so the servers spend all their time on answers nobody receives, and goodput collapses. Worse, clients retry, which adds yet more load. A system can get stuck in this overloaded state even after the original spike has passed, a situation known as a **metastable failure**. Some defences:
- **Bounded queues and early rejection.** It's better to refuse some requests at once (HTTP 429 or 503) than to time all of them out. Reject a request that can't possibly meet its deadline before spending any GPU time on it.
- **Priorities.** Serve interactive users before batch jobs, and shed the batch jobs first.
- **Rate limits per tenant.** A *token bucket* refills at a set rate up to a maximum, and each request spends from it. This allows short bursts but caps the long-run rate. For LLMs, count tokens rather than requests.
- **Fairness.** Track how many tokens each tenant has been served recently and favour those that have had the least, so one heavy user can't starve the rest.
- **Careful retries.** Back off exponentially with random jitter, and cap retries as a share of all traffic.
- **Memory-aware admission.** An LLM server must also leave room in the KV cache for requests to grow. When the cache fills, it pauses a running request and later recomputes its cache or swaps it to CPU memory.

## Fan-out inside a request

One user request often fans out. A RAG answer may search 20 index shards, call a reranker and two tools before the model writes a word. As the reliability lesson showed, waiting for the slowest of many calls makes a rare hiccup common. Hedged requests are cheap for small calls such as index lookups. For a model generation, a backup doubles expensive work. If you hedge one at all, cancel the slower copy as soon as the other starts streaming, so the waste is at most some prefill.

:::widget tail-latency
:::

## Running the service

**Alert on burn rate, not on single errors.** An SLO of 99.9% over 30 days allows an error rate of 0.1%. The **burn rate** compares the error rate now with that allowance:

$$\text{burn rate} = \frac{\text{error rate}}{1 - \text{SLO}}$$

A burn rate of 1 uses the budget exactly by the end of the month. Google's SRE guidance pages a person when the burn rate over the last hour exceeds 14.4, which means 2% of the month's budget has gone in that hour. To make the alert stop quickly once the problem is fixed, it also requires a high burn rate over the last 5 minutes. A rate of 6 over 6 hours pages someone too. A slow burn, such as a rate of 1 over 3 days, opens a ticket instead. Define SLOs for TTFT and TPOT as well as for errors.

**Know the cost per token.** With hourly price $P$ for a replica, throughput $T$ tokens per second at full load and average utilisation $u$:

$$\text{cost per } 10^6 \text{ tokens} = \frac{10^6\,P}{3600\,T\,u}$$

An 8-GPU node at \$2.50 per GPU-hour costs \$20 an hour. If it produces 10,000 tokens per second at full load but averages 60% utilisation, a million tokens cost about \$0.93. Raising utilisation, batching harder within the latency targets, and quantising are usually the biggest levers.

**Release carefully.** Send a new model or server version a small share of traffic first, as a canary. Compare latency and errors, and also quality: refusal rates, judge scores and user feedback. Roll back automatically if any of them gets worse.

:::exercise
id: serving-capacity
title: Plan a serving fleet
--- prompt
Implement these in Python with NumPy.

- `erlang_c(c, a)`: the probability that a request must wait in an M/M/c queue with offered load `a`. Use the stable *Erlang B* recursion: start with `B = 1`; for `k` from 1 to `c`, set `B = a·B / (k + a·B)`. Then return `c·B / (c − a·(1 − B))`.
- `mmc_wait(lam, mu, c)`: the mean wait in the queue, `W_q`, or `math.inf` if `lam / mu >= c`.
- `replicas_needed(lam, mu, max_wait)`: the smallest number of servers whose mean wait is at most `max_wait`.
- `mg1_wait(lam, mean_s, sd_s)`: the Pollaczek–Khinchine mean wait for one server, or `math.inf` if it is overloaded.
- `max_load(n_servers, n_requests, choices, seed=0)`: place requests one at a time. For each, pick `choices` servers at random with `rng.integers` (`rng = np.random.default_rng(seed)`) and send it to the least loaded of them. Return the largest number of requests on any server.
- `pool_sizes(rate, prompt_tokens, output_tokens, prefill_tps, decode_tps)`: the numbers of prefill GPUs and decode GPUs, as a tuple.
- `cost_per_million_tokens(dollars_per_hour, tokens_per_second, utilisation)`.
- `burn_rate(errors, requests, slo)`.
--- starter
import math

import numpy as np


def erlang_c(c, a):
    return a / c


def mmc_wait(lam, mu, c):
    rho = lam / (c * mu)
    return rho / (c * mu - lam)


def replicas_needed(lam, mu, max_wait):
    return math.ceil(lam / mu)


def mg1_wait(lam, mean_s, sd_s):
    rho = lam * mean_s
    return rho * mean_s / (1 - rho)


def max_load(n_servers, n_requests, choices, seed=0):
    return math.ceil(n_requests / n_servers)


def pool_sizes(rate, prompt_tokens, output_tokens, prefill_tps, decode_tps):
    return math.ceil(rate * (prompt_tokens + output_tokens) / prefill_tps), 0


def cost_per_million_tokens(dollars_per_hour, tokens_per_second, utilisation):
    return dollars_per_hour / tokens_per_second


def burn_rate(errors, requests, slo):
    return errors / requests
--- solution
import math

import numpy as np


def erlang_c(c, a):
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return c * b / (c - a * (1 - b))


def mmc_wait(lam, mu, c):
    a = lam / mu
    if a >= c:
        return math.inf
    return erlang_c(c, a) / (c * mu - lam)


def replicas_needed(lam, mu, max_wait):
    c = math.floor(lam / mu) + 1
    while mmc_wait(lam, mu, c) > max_wait:
        c += 1
    return c


def mg1_wait(lam, mean_s, sd_s):
    rho = lam * mean_s
    if rho >= 1:
        return math.inf
    return lam * (sd_s ** 2 + mean_s ** 2) / (2 * (1 - rho))


def max_load(n_servers, n_requests, choices, seed=0):
    rng = np.random.default_rng(seed)
    loads = np.zeros(n_servers, dtype=int)
    for _ in range(n_requests):
        options = rng.integers(0, n_servers, size=choices)
        loads[options[np.argmin(loads[options])]] += 1
    return int(loads.max())


def pool_sizes(rate, prompt_tokens, output_tokens, prefill_tps, decode_tps):
    prefill = math.ceil(rate * prompt_tokens / prefill_tps)
    decode = math.ceil(rate * output_tokens / decode_tps)
    return prefill, decode


def cost_per_million_tokens(dollars_per_hour, tokens_per_second, utilisation):
    return dollars_per_hour * 1e6 / (3600 * tokens_per_second * utilisation)


def burn_rate(errors, requests, slo):
    return (errors / requests) / (1 - slo)
--- tests
import math

import numpy as np

assert abs(erlang_c(1, 0.9) - 0.9) < 1e-12, "With one server, the chance of waiting is the utilisation"
assert abs(erlang_c(10, 9) - 0.668732) < 1e-5, f"Got {erlang_c(10, 9):.6f}"
big = erlang_c(500, 480)
assert 0 < big < 1, f"The recursion must stay stable for large pools. Got {big}"

assert abs(mmc_wait(0.9, 1, 1) - 9) < 1e-9, "One server at 90% busy waits 9 service times"
assert abs(mmc_wait(9, 1, 10) - 0.668732) < 1e-5, f"Ten replicas sharing one queue wait far less. Got {mmc_wait(9, 1, 10):.4f}"
assert mmc_wait(10, 1, 10) == math.inf, "With no spare capacity the queue never empties"

assert replicas_needed(40, 1, 0.1) == 45, f"Got {replicas_needed(40, 1, 0.1)}"
assert replicas_needed(40, 1, 0.01) == 50, f"Got {replicas_needed(40, 1, 0.01)}"

assert abs(mg1_wait(0.9, 1, 1) - 9) < 1e-9, "Exponential service times give the M/M/1 answer"
assert abs(mg1_wait(0.9, 1, 0) - 4.5) < 1e-9, "Constant service times halve the wait"
assert abs(mg1_wait(0.9, 1, 3) / mg1_wait(0.9, 1, 1) - 5) < 1e-9, "A coefficient of variation of 3 makes the wait 5 times as long"
assert mg1_wait(1.0, 1, 1) == math.inf

one = max_load(10_000, 10_000, 1, seed=0)
two = max_load(10_000, 10_000, 2, seed=0)
assert 5 <= one <= 9, f"At random, the busiest of 10,000 servers gets about 7. Got {one}"
assert two <= 4, f"With two choices, the busiest gets about 3. Got {two}"
assert max_load(1_000, 1_000, 2, seed=3) == max_load(1_000, 1_000, 2, seed=3), "Use the seed"

assert pool_sizes(20, 2_000, 400, 25_000, 1_500) == (2, 6), f"Got {pool_sizes(20, 2_000, 400, 25_000, 1_500)}"
assert pool_sizes(10, 2_500, 250, 25_000, 2_500) == (1, 1), "Round up only when needed"

assert abs(cost_per_million_tokens(20, 10_000, 0.6) - 0.9259) < 1e-4, f"Got {cost_per_million_tokens(20, 10_000, 0.6):.4f}"
assert abs(cost_per_million_tokens(20, 10_000, 1.0) - 0.5556) < 1e-4

assert abs(burn_rate(144, 10_000, 0.999) - 14.4) < 1e-9, f"Got {burn_rate(144, 10_000, 0.999)}"
assert abs(burn_rate(10, 10_000, 0.999) - 1.0) < 1e-9, "Errors at exactly the allowed rate burn at 1"
assert abs(mmc_wait(18, 2, 10) - 0.334366) < 1e-6, "Twice the arrivals at twice the speed: the same load of 9, and half the wait"
assert replicas_needed(40, 2, 0.05) == 24 and replicas_needed(0.5, 1, 100) == 1, "The load is lam / mu, and one replica is enough when waiting is acceptable"
assert abs(mg1_wait(0.2, 3, 2) - 3.25) < 1e-9, "ρ = 0.6 and E[S²] = 2² + 3² = 13, so the wait is 0.2 × 13 / (2 × 0.4)"
assert max_load(1, 5, 1) == 5, "A single server takes every request"
--- hint
Erlang C: run the recursion for `B`, then `c * B / (c - a * (1 - B))`; the wait divides that by `c * mu - lam`. For `replicas_needed`, start just above `lam / mu` and count up. Pollaczek–Khinchine: `lam * (sd_s**2 + mean_s**2) / (2 * (1 - rho))`, with `rho = lam * mean_s`. In `max_load`, `loads[options].argmin()` picks the less loaded of the chosen servers. A million tokens cost `dollars_per_hour * 1e6 / (3600 * tokens_per_second * utilisation)`.
:::

:::quiz
Q: Ten replicas are each busy 90% of the time. Which arrangement makes requests wait less on average?
+ One shared queue that any free replica takes the next request from
- A separate queue for each replica, with requests split evenly
- They are the same, because the utilisation is the same
- Separate queues, because each replica knows its own queue
E: With a shared queue, no request waits while another replica sits idle. The M/M/10 wait is about 0.67 service times, against 9 for separate queues.

Q: Service times have the same mean but their coefficient of variation rises from 1 to 3. By what factor does a single first-come, first-served server's mean wait grow?
= 5 ~ 0
E: The wait is proportional to (1 + C²)/2, which goes from 1 to 5.

Q: What does the power of two choices do?
+ Picks two replicas at random and sends the request to the less loaded one
- Sends every request to two replicas and keeps the faster answer
- Keeps two copies of the model on every GPU
- Alternates between the two least loaded replicas
E: Comparing just two random replicas cuts the busiest server's load from about ln n / ln ln n to about ln ln n / ln 2, with almost no information needed.

Q: Why do some fleets run prefill and decode on separate GPUs?
+ Long prefills would otherwise stall the decoding
- Decode needs no KV cache, so it can use cheaper GPUs
- Prefill can only run on CPUs, which have more memory
- It removes the need to transfer anything between GPUs
E: Prefill is compute-bound and decode memory-bound, so separate pools can each be tuned for their own latency target. The price is copying each request's KV cache from the prefill GPU to the decode GPU.

Q: A new replica takes 3 minutes to start, traffic can grow by 25% in 3 minutes, and utilisation must never exceed 80%. What is the highest utilisation, in percent, to run at now?
= 64 ~ 0.5
E: 80% / 1.25 = 64%.

Q: An SLO allows 0.1% errors. Over the last hour, 1.44% of requests failed. What is the burn rate?
= 14.4 ~ 0.1
E: 1.44% / 0.1% = 14.4, enough to use 2% of a 30-day budget in an hour, which is Google's suggested threshold for paging someone.

Q: A node costs \$20 an hour and produces 10,000 tokens per second at full load, but averages 60% utilisation. What is the cost of a million tokens, in dollars?
= 0.93 ~ 0.01
E: 20 × 10⁶ / (3600 × 10,000 × 0.6) ≈ \$0.93.
:::
