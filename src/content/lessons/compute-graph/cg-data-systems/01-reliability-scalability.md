---
id: reliability-scalability
title: Reliable, Scalable and Maintainable Systems
summary: The vocabulary of data systems. Describing load, measuring response times with percentiles instead of averages, why fanning out to many servers makes the tail everyone's problem, queues and utilisation, scaling up versus out, faults versus failures, and what keeps a system maintainable.
minutes: 26
xp: 100
tags: systems, latency, percentiles, reliability, scalability, slo
added: 0.5.0
---

A trained model is a small part of a machine learning system. Around it sit the databases that hold features and labels, the logs that become tomorrow's training data, queues, caches, batch jobs, and the services that must answer in a few milliseconds. When those parts break, the model breaks with them: many of the worst ML incidents are really data incidents.

This module goes down a level, to the data systems every ML system is built on. Later lessons cover how data is modelled, stored, encoded, copied, split across machines and kept consistent. This first lesson sets out the vocabulary: what it means for a system to be **reliable**, **scalable** and **maintainable**, and how to describe each with numbers instead of adjectives.

## Describing load

"Will it scale?" is a meaningless question until you say what is growing. The numbers that describe the demand on a system are its **load parameters**:

- requests per second, and how they vary across the day;
- the ratio of reads to writes;
- the amount of data stored, and how much of it is touched by each request;
- the hit rate of a cache;
- how much work one request fans out into downstream.

The right load parameter depends on the design. Take a fraud model that needs the feature "number of transactions on this card in the last hour" at prediction time. There are two ways to provide it:

- **Compute on read.** At prediction time, query the transactions table for the card's last hour and count them. Writes are cheap, but every prediction pays for a query, and a card with heavy activity makes for a slow one.
- **Precompute on write.** Keep a running count per card and update it on every transaction. Predictions become a single key lookup, but every transaction now does extra work, whether or not the card is ever scored.

Which is better depends on the ratio of transactions to predictions, and on the *distribution* of activity rather than its average. A few huge merchants or busy cards can dominate either design. Many real systems end up hybrid: precompute for the common case, and handle the giants separately. The same trade-off appears in social feeds (assemble the feed when someone opens the app, or push each new post into every follower's feed when it is written) and in feature stores generally, which keep an offline store computed in batch and an online store for low-latency lookups.

## Describing performance

Two numbers describe how a system performs under load:

- **Throughput:** how much work gets done per second, such as records processed by a batch job, or requests served.
- **Response time:** what a client experiences, from sending a request to receiving the answer. Strictly, *latency* is the part spent waiting to be handled, and response time adds the processing and the network on top, but people use the words loosely.

Response time is not one number. Send the same request a thousand times and you get a distribution: a context switch, a garbage-collection pause, a lost network packet and its retransmission, a page fault or a cache miss on disk can each add milliseconds to a request that is otherwise identical.

The **mean** of that distribution hides the part that matters. Report **percentiles** instead: the median (p50) is the typical experience, and the 95th, 99th and 99.9th percentiles (p95, p99, p999) describe the tail. A service with a p50 of 20 ms and a p99 of 1.5 s makes one request in a hundred wait 75 times longer than usual.

The tail deserves attention for three reasons:

- **It is common.** A user who loads a page that makes 30 requests sees a "1 in 100" event on about a quarter of page loads.
- **It often hits the most valuable users.** The slowest requests tend to come from the customers with the most data, the longest histories and the biggest baskets.
- **It costs money.** Experiments at large web companies have repeatedly found that a tenth of a second of extra delay measurably reduces engagement and revenue.

Three habits keep the measurements honest:

- **Measure at the client.** A server's own timer starts when it picks the request off its queue, so it misses the time spent waiting in the queue. A slow request also holds up those queued behind it (**head-of-line blocking**), so a few slow requests make many fast ones look slow from outside.
- **Load-test without coordinating.** A load generator that waits for each response before sending the next request slows down whenever the system does, and quietly stops measuring the worst moments. This flaw, called **coordinated omission**, makes tails look far better than they are. Send requests on a fixed schedule instead.
- **Never average percentiles.** The average of each server's p99, or of each minute's p99, is not the p99 of anything. Keep a histogram per server or per minute (with fixed buckets) or a mergeable sketch such as t-digest or DDSketch, combine them, and read the percentile from the combined distribution.

## When the tail becomes the common case

Large systems answer a request by asking many machines at once. A search query goes to every shard of the index, a recommendation request gathers features from a dozen stores and candidates from several retrievers, and a vector search over a billion items asks every partition for its nearest neighbours. The request finishes only when the slowest answer arrives.

Suppose each backend is slow with probability $p$, independently, and a request waits for $N$ of them. The request is slow unless every backend is fast:

$$P(\text{request is slow}) = 1 - (1 - p)^N$$

With $p = 1\%$ and $N = 100$, that is $1 - 0.99^{100} \approx 63\%$. A hiccup that hits one call in a hundred becomes the *typical* experience of a user. This is **tail latency amplification**, and it means that at scale, every server's p99 matters.

Two rules of thumb help when composing services. Calls made **one after another** add their latencies, so a pipeline of retrieval, reranking and generation is as slow as the sum of its stages, tails included. Calls made **in parallel** cost the maximum of their latencies, which is dominated by the tails.

Try it below. Raise the fan-out and watch the user requests slide towards the hiccups, then switch on hedged requests.

:::widget tail-latency
:::

## Taming the tail

You can't remove every source of variability: shared machines, garbage collectors, background compactions and network queues will always cause some. Large-scale systems therefore *tolerate* it, with techniques described by Jeff Dean and Luiz Barroso in "The Tail at Scale" (2013):

- **Hedged requests.** Send the request to one replica, and if it hasn't answered by roughly the p95 latency, send the same request to a second replica and use whichever answer arrives first. Only about 5% of calls need a backup, but the slowest calls are rescued. In one Google benchmark that read 1,000 values spread over 100 servers, hedging after 10 ms cut the 99.9th-percentile latency from 1,800 ms to 74 ms while sending just 2% more requests.
- **Tied requests.** Send the request to two replicas at once, each told about the other. Whichever starts working on it first tells the other to cancel. This avoids waiting for the hedge delay, at the cost of a little coordination.
- **Good-enough results.** For search or recommendations, return the answer once 98% of the shards have replied. Slightly incomplete results are usually better than a slow page.
- **Micro-partitioning and selective replication.** Split the data into many more pieces than there are machines, so load can be moved in small steps, and keep extra copies of the hottest pieces.
- **Probation and canaries.** Temporarily stop sending traffic to a server that has become slow. Send a new kind of request to a few servers before all of them, so that a "query of death" which crashes its server takes down a few machines instead of the whole fleet.

Hedging rests on an assumption worth checking: that slowness belongs to the *server at that moment*, not to the request. An expensive query is slow on every replica, and a backup just doubles its cost. And because backups are extra load, hedging only works when the servers have spare capacity, which brings us to queues.

## Queues and utilisation

Under load, most of a request's response time is spent waiting in a queue. The simplest model, the **M/M/1 queue**, has requests arriving at random at an average rate $\lambda$ and one server that completes them at an average rate $\mu$, taking $S = 1/\mu$ per request. The server's **utilisation** is $\rho = \lambda / \mu$, and the mean response time is

$$W = \frac{1}{\mu - \lambda} = \frac{S}{1 - \rho}$$

At 50% utilisation, requests take twice the service time on average. At 90% they take ten times as long, and at 99% a hundred times. The curve is flat for a long way and then rises like a wall, which is why services are run well below full utilisation, and why a modest surge in traffic can turn a healthy service into a slow one. Real servers differ in the details, but the wall is always there.

A second rule holds for any stable system, whatever the distributions. **Little's law** says that the average number of requests in the system equals the arrival rate times the average time each one spends there:

$$L = \lambda W$$

It makes for quick capacity estimates. A model server that receives 2,000 requests per second with an average response time of 50 ms has $2000 \times 0.05 = 100$ requests in flight on average, so it needs at least 100 concurrent slots (threads, connections or batch positions), plus headroom for bursts.

## Scaling up and scaling out

When load grows, there are two broad options:

- **Scale up** (vertical scaling): buy a bigger machine. It's simple, and a single large machine with terabytes of memory goes a long way, but the cost grows faster than the capacity, there's a ceiling, and one machine is still one point of failure.
- **Scale out** (horizontal scaling): spread the work over many ordinary machines that share nothing and coordinate over the network. Capacity can keep growing and the loss of one machine is survivable, but the system inherits every hard problem in the rest of this module: copying data, splitting it, keeping it consistent and agreeing on who is in charge.

Between the two sits **shared storage**: many compute machines reading from the same storage service. Modern data platforms lean on it heavily. Training data lives as files in cloud object storage, and compute clusters are started on demand to read it, so storage and compute scale independently.

A few principles apply whichever route you take:

- **Stateless services scale out easily.** Put copies behind a load balancer. Stateful ones, such as databases, are hard to spread out, which is why so much of this module is about them.
- **An architecture rarely survives two orders of magnitude.** The design that handles 10 times today's load is usually not the one that handles 1,000 times. Expect to rethink at each order of magnitude, and don't build for load you don't have.
- **Elasticity is a choice.** Automatic scaling handles unpredictable load but adds moving parts. Scaling by hand is simpler and fewer surprises happen.

## Reliability: faults and failures

A **fault** is one component deviating from its specification: a disk dies, a process crashes, a network link drops packets. A **failure** is the system as a whole no longer providing the service its users need. A **fault-tolerant** system keeps faults from becoming failures, and since faults can't be prevented entirely, that is the realistic goal.

**Hardware faults are routine at scale.** Meta reported that while pre-training Llama 3 on 16,384 GPUs, 419 unexpected interruptions hit the job in 54 days, roughly one every three hours, and about three quarters of them were hardware problems such as failing GPUs and their memory. At that scale, a training job must checkpoint often and resume automatically, a topic the distributed-training lessons return to.

**Software faults are worse, because they are correlated.** A hardware fault hits one machine at a time, but a bug, a bad configuration or an unexpected input can hit every machine at once. Two patterns cause many large outages:

- **Cascading failures.** An overloaded server slows down or crashes, its load shifts to its neighbours, they overload in turn, and the failure spreads.
- **Retry storms.** Clients retry failed requests, multiplying the load on a struggling service exactly when it can least afford it.

The defences are well known: retries with exponential backoff and random jitter, circuit breakers that stop calling a failing dependency for a while, load shedding that rejects some requests early rather than serving all of them slowly, and timeouts on everything.

**People cause many outages too,** most often through configuration changes. Good systems make the right thing easy and the wrong thing hard: changes roll out gradually (to a small **canary** group first), can be rolled back in one step, and are watched with good monitoring. **Chaos engineering**, pioneered by Netflix, deliberately injects faults such as killed machines into production, to prove that the fault tolerance actually works before a real fault tests it. And **blameless post-mortems** treat each outage as a lesson about the system rather than a hunt for a culprit, so that people report problems instead of hiding them.

### Service levels and error budgets

Reliability targets need numbers too. A **service-level indicator (SLI)** is a measurement, such as the share of requests answered successfully within 200 ms. A **service-level objective (SLO)** is the target for it, such as 99.9% over 28 days. A **service-level agreement (SLA)** is a contract with a customer, with penalties if it is missed, and is usually looser than the internal SLO.

The gap between perfection and the SLO is the **error budget**. Over a 30-day month, a 99.9% availability target allows about 43 minutes of failure:

| Availability | Downtime per 30 days |
|---|---|
| 99% | 7.2 hours |
| 99.9% | 43 minutes |
| 99.99% | 4.3 minutes |
| 99.999% | 26 seconds |

Teams spend the budget on risky launches and experiments, and when it runs out, they freeze changes and work on reliability. This turns an argument about caution into arithmetic.

Two calculations come up constantly. Components **in series** multiply their availabilities: a request that needs three services, each available 99.9% of the time, succeeds $0.999^3 \approx 99.7\%$ of the time. Redundant copies **in parallel** multiply their *unavailabilities*: two independent replicas that are each up 99% of the time give $1 - 0.01^2 = 99.99\%$, if their failures really are independent. They rarely are completely, which is why replicas go in different racks, buildings and regions.

## Maintainability

Most of the cost of software comes after it is first built: keeping it running, fixing it and changing it. Three properties keep that cost down:

- **Operability:** the system is easy to run. It has good monitoring, sensible defaults, predictable behaviour, and automation for routine tasks.
- **Simplicity:** new engineers can understand it. Good abstractions hide *accidental* complexity, the kind that comes from the implementation rather than the problem.
- **Evolvability:** it is easy to change when requirements change, which they always do.

ML systems are especially prone to becoming hard to maintain. A well-known 2015 paper from Google, "Hidden Technical Debt in Machine Learning Systems", catalogued why: glue code around general-purpose packages, tangled "pipeline jungles" of data preparation, consumers that silently depend on a model's output, and the fact that in a model, *changing anything changes everything*. The rest of this module gives you the vocabulary to design the data side of these systems deliberately.

:::exercise
id: tail-latency
title: Percentiles, fan-out and hedged requests
--- prompt
Write four functions:

- `p_any_slow(p, n)`: the probability that at least one of `n` independent backend calls is slow, when each is slow with probability `p`.
- `fanout_latency(calls)`: `calls` is a 2D array with one row per user request and one column per backend call, holding each call's latency. A request waits for all of its calls. Return the latency of each request.
- `hedged(first, backup, delay)`: element-wise, the latency of a call that is hedged after `delay` ms. If the first replica answers within `delay`, that's the latency. Otherwise a backup is sent at time `delay`, and the call finishes with whichever replica answers first. `backup` holds the backup replica's own response times.
- `fleet_p99(per_server)`: `per_server` is a list of arrays, each holding the response times recorded by one server. Return the 99th percentile over every request in the fleet.
--- starter
import numpy as np


def p_any_slow(p, n):
    return p * n


def fanout_latency(calls):
    return np.asarray(calls, dtype=float).mean(axis=1)


def hedged(first, backup, delay):
    return np.minimum(first, backup)


def fleet_p99(per_server):
    return float(np.mean([np.percentile(x, 99) for x in per_server]))
--- solution
import numpy as np


def p_any_slow(p, n):
    return 1 - (1 - p) ** n


def fanout_latency(calls):
    return np.asarray(calls, dtype=float).max(axis=1)


def hedged(first, backup, delay):
    first = np.asarray(first, dtype=float)
    backup = np.asarray(backup, dtype=float)
    return np.where(first <= delay, first, np.minimum(first, delay + backup))


def fleet_p99(per_server):
    pooled = np.concatenate([np.asarray(x, dtype=float) for x in per_server])
    return float(np.percentile(pooled, 99))
--- tests
import numpy as np

assert abs(p_any_slow(0.01, 100) - 0.634) < 1e-3, f"With 100 backends that are each slow 1% of the time, expected about 0.634, got {p_any_slow(0.01, 100)}"
assert abs(p_any_slow(0.5, 1) - 0.5) < 1e-12, "With one backend, the request is slow exactly when its one call is"
assert p_any_slow(0.0, 50) == 0, "If no call is ever slow, no request is slow"
assert p_any_slow(0.05, 100) <= 1, "A probability can't exceed 1. p × n only approximates the answer when p × n is small"

rng = np.random.default_rng(0)
calls = rng.lognormal(np.log(10), 0.35, size=(500, 20))
user = np.asarray(fanout_latency(calls), dtype=float)
assert user.shape == (500,), f"Expected one latency per user request, shape (500,), got {user.shape}"
assert np.allclose(user, calls.max(axis=1)), "A request that waits for all of its calls finishes when the slowest one does"

got = np.asarray(hedged(np.array([5.0, 50.0, 200.0, 19.0]), np.array([10.0, 10.0, 500.0, 1.0]), 20.0), dtype=float)
assert np.allclose(got, [5.0, 30.0, 200.0, 19.0]), f"Expected [5, 30, 200, 19]: a backup is sent only if the first call is still running at 20 ms, and it starts then. Got {got}"


def draw(size):
    body = rng.lognormal(np.log(10), 0.35, size)
    hiccup = rng.random(size) < 0.01
    return body + hiccup * rng.lognormal(np.log(250), 0.6, size)


plain = np.asarray(fanout_latency(draw((4000, 100))), dtype=float)
assert 0.55 < (plain > 50).mean() < 0.72, f"With 1% hiccups and 100 backends, about 63% of requests should miss 50 ms; got {(plain > 50).mean():.2f}"
rescued = np.asarray(fanout_latency(np.asarray(hedged(draw((4000, 100)), draw((4000, 100)), 20.0))), dtype=float)
assert (rescued > 50).mean() < 0.05, f"Hedging after 20 ms should rescue almost every request; {(rescued > 50).mean():.2f} still missed 50 ms"

busy = rng.lognormal(np.log(20), 0.2, 99000)
stuck = rng.lognormal(np.log(1000), 0.2, 500)
expected = float(np.percentile(np.concatenate([busy, stuck]), 99))
averaged = float(np.mean([np.percentile(busy, 99), np.percentile(stuck, 99)]))
got = fleet_p99([busy, stuck])
assert abs(got - expected) < 1e-6, f"Pool every request before taking the percentile: expected {expected:.1f} ms, got {got:.1f} ms. Averaging the two servers' p99s gives {averaged:.0f} ms, nothing like what users saw"
--- hint
At least one slow call is the complement of all calls being fast, which has probability `(1 - p) ** n`. For hedging, `np.where(first <= delay, ..., ...)` picks between the two cases, and the backup's answer arrives at `delay + backup`. For the fleet, `np.concatenate` the arrays before calling `np.percentile`.
:::

:::quiz
Q: Each of 50 backends is slow 2% of the time, independently. What percentage of requests that wait for all 50 are slow?
= 63.6 ~ 0.5
E: 1 − 0.98⁵⁰ = 1 − 0.364 ≈ 0.636.

Q: Server A handled 90% of the traffic with a p99 of 40 ms. Server B handled 10% with a p99 of 400 ms. What is the fleet's p99?
+ It can't be worked out from these numbers: you need the two distributions, merged
- 220 ms, the average of the two
- 76 ms, the traffic-weighted average
- 400 ms, the worse of the two
E: Percentiles don't average. Keep a histogram or mergeable sketch per server, combine them, and read the percentile from the result.

Q: A service behaves like an M/M/1 queue with an average service time of 10 ms. At 80% utilisation, what is its mean response time, in milliseconds?
= 50 ~ 0.5
E: W = S / (1 − ρ) = 10 / 0.2 = 50 ms. At 90% utilisation it would be 100 ms.

Q: A service receives 400 requests per second, and each spends 250 ms in it on average. How many requests are in flight at a time, on average?
= 100 ~ 0.5
E: Little's law: L = λW = 400 × 0.25 = 100.

Q: An SLO promises 99.9% availability over 30 days. How many minutes of downtime does its error budget allow?
= 43.2 ~ 0.5
E: 0.1% of the 43,200 minutes in 30 days is 43.2 minutes.

Q: When do hedged requests help most?
+ When slowness comes from short-lived hiccups on individual replicas, so a second replica is probably fast
- When requests are slow because the query itself is expensive
- When the servers are already close to full utilisation
- When the backup is sent after the latency target has already passed
E: A backup helps only if another replica is likely to be fast, the extra load doesn't push the servers into queueing, and it is sent early enough to beat the target.

Q: What is the difference between a fault and a failure?
+ A fault is one component going wrong; a failure is the whole system no longer providing its service
- They mean the same thing
- Faults are caused by people and failures by hardware
- A failure is a fault that has been fixed
E: Fault-tolerant systems keep faults from turning into failures.
:::
