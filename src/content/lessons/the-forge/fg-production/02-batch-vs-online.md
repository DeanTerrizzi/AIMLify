---
id: batch-vs-online
title: Batch, Online and Streaming Prediction
summary: When to compute predictions, and with how fresh features. The costs of batch and online prediction, streaming features, hybrids and prediction caches, keeping one feature definition for training and serving, and the cloud-or-edge choice.
minutes: 22
xp: 85
tags: production, serving, streaming, caching, edge
added: 0.5.0
---

*When* you compute a prediction shapes its cost, its freshness, and what can go wrong. The Deploying Models lesson introduced the patterns; this one looks at the trade-offs behind choosing between them.

## Batch prediction

Compute predictions for everyone on a schedule, store them, and serve them by lookup.

- **Good**: cheap, high-throughput computation; a serving path that's a fast key–value read; easy to inspect and roll back.
- **Stale**: a nightly job can't react to what the user did a minute ago.
- **Wasteful**: you pay for predictions nobody asks for. If 3% of users visit on a given day, 97% of the nightly work is thrown away.
- **Blind to new inputs**: new users, new items and free-text queries have no precomputed answer, so you need a fallback.

## Online prediction

Compute each prediction when the request arrives.

- **Good**: fresh, computes only what's needed, handles any input.
- **Costly**: every prediction must fit a latency budget, the service must scale to peak traffic, and every feature must be available within milliseconds.

## How fresh are the features?

Online prediction is only as fresh as its features. Features computed by a nightly batch job are up to a day old even if the model runs in real time. **Streaming features** are computed continuously from event streams, such as "transactions on this card in the last 10 minutes".

| Setup | Freshness | Complexity |
|---|---|---|
| Batch prediction | Hours to days | Low |
| Online prediction, batch features | Prediction fresh, features hours old | Medium |
| Online prediction, streaming features | Seconds | High |

Fraud detection is the classic case for streaming features: "this card was used in three countries in the last hour" is useless a day later.

## Hybrids and caches

Real systems mix the patterns:

- **Precompute for the head, compute online for the tail**: batch-score the most active users or the most common queries, and compute the rest on demand.
- **Cache online predictions** with a time to live (TTL). A longer TTL means fewer computations and staler answers; you choose it by measuring both.
- **Invalidate on events**: drop a user's cached recommendations when they buy something, rather than waiting for the TTL.

## One definition, two engines

The biggest danger with streaming features is **training–serving skew**. Training data is often built with SQL over the warehouse, while serving computes the same feature from a stream with different code. Small differences, such as a window that includes or excludes the current event, a time zone, or how nulls are handled, give the model inputs at serving time that it never saw in training.

Two defences:

- **Define each feature once** and run that one definition on both the batch and the streaming engine. Feature platforms are built around this.
- **Log what you serve**: store the exact features used for each prediction, and train later models on those logs.

## Cloud or edge?

Running the model on the user's device removes network latency, works offline, keeps data on the device and costs nothing to serve. In exchange you get limited memory, compute and battery, slow and uneven updates (users don't always install them), and a model that can be copied and inspected. Compression, such as quantisation and distillation from the Inference module, is what makes on-device models possible.

:::exercise
id: prod-prediction-cache
title: Choosing a cache TTL
--- prompt
`requests` is a list of `(t, key)` pairs in time order, with `t` in seconds. Write:

- `simulate_cache(requests, ttl)`: a prediction cache. For each request, if the key has a cached prediction computed less than `ttl` seconds earlier (`t − computed_at < ttl`), it's a **hit** with staleness `t − computed_at`. Otherwise compute a fresh prediction (staleness 0) and cache it with `computed_at = t`. Return a dict with `"hit_rate"`, `"computations"` and `"mean_staleness"` (averaged over all requests).
- `choose_ttl(requests, ttls, max_staleness)`: among the candidate TTLs whose mean staleness is at most `max_staleness`, return the one that needs the fewest computations (the smallest TTL if several tie). Return `None` if none qualifies.
--- starter
def simulate_cache(requests, ttl):
    keys = set(k for _, k in requests)
    return {"hit_rate": 1 - len(keys) / len(requests), "computations": len(keys), "mean_staleness": 0.0}


def choose_ttl(requests, ttls, max_staleness):
    return max(ttls)
--- solution
def simulate_cache(requests, ttl):
    computed_at = {}
    hits = 0
    computations = 0
    staleness = 0.0
    for t, key in requests:
        if key in computed_at and t - computed_at[key] < ttl:
            hits += 1
            staleness += t - computed_at[key]
        else:
            computations += 1
            computed_at[key] = t
    n = len(requests)
    return {"hit_rate": hits / n, "computations": computations, "mean_staleness": staleness / n}


def choose_ttl(requests, ttls, max_staleness):
    best = None
    for ttl in sorted(ttls):
        r = simulate_cache(requests, ttl)
        if r["mean_staleness"] <= max_staleness and (best is None or r["computations"] < best[1]):
            best = (ttl, r["computations"])
    return None if best is None else best[0]
--- tests
reqs = [(0, "a"), (10, "a"), (30, "a"), (35, "b"), (70, "a"), (71, "b")]
r = simulate_cache(reqs, 60)
assert r["computations"] == 3, f"Expected 3 computations (a at 0, b at 35, a again at 70), got {r['computations']}"
assert abs(r["hit_rate"] - 0.5) < 1e-12
assert abs(r["mean_staleness"] - 76 / 6) < 1e-9, "Average the staleness over every request, counting fresh ones as 0"
r0 = simulate_cache(reqs, 0)
assert r0["computations"] == 6 and r0["mean_staleness"] == 0, "With a TTL of 0 nothing is ever reused"
assert simulate_cache([(0, "x"), (60, "x")], 60)["computations"] == 2, "A prediction exactly ttl seconds old has expired"
import random
rng = random.Random(1)
big = sorted((rng.uniform(0, 3600), rng.choice("abcdefghij")) for _ in range(2000))
ttls = [0, 30, 60, 120, 300, 600]
stats = {t: simulate_cache(big, t) for t in ttls}
ok = [t for t in ttls if stats[t]["mean_staleness"] <= 20]
assert choose_ttl(big, ttls, 20) == min(ok, key=lambda t: (stats[t]["computations"], t)), "Pick the qualifying TTL with the fewest computations"
assert choose_ttl(big, [600], 1) is None, "Return None when no TTL is fresh enough"
--- hint
Keep a dict from key to the time its cached prediction was computed. For `choose_ttl`, run `simulate_cache` for each TTL and keep the best one that passes the staleness limit.
:::

:::quiz
Q: You precompute recommendations nightly for 10 million users, and 3% of them open the app on a typical day. What fraction of the nightly predictions go unused? Give a number between 0 and 1.
= 0.97 ~ 1%
E: Only the 3% who visit use theirs, so 97% of the work is wasted. Hybrids precompute only for active users.

Q: Which feature needs streaming computation to be useful for fraud detection?
+ The number of transactions on the card in the last 10 minutes
- The card holder's account age
- The average basket size over the last year
- The country where the card was issued
E: The others change slowly, so a daily batch job keeps them fresh enough.

Q: Training features are built with SQL over the warehouse, and serving features with separate stream-processing code. What's the main risk?
+ The two versions disagree in production
- Streaming is always slower than SQL on the same data
- The model can't be retrained without stopping the stream
- The warehouse runs out of space
E: This is called training–serving skew. Define features once and run that definition on both engines, or train on logged serving features.

Q: What happens when you lengthen a prediction cache's TTL?
+ Fewer computations, but staler predictions
- More computations and fresher predictions
- No change unless traffic grows
- Predictions become more accurate
E: The TTL trades compute cost against freshness.
:::
