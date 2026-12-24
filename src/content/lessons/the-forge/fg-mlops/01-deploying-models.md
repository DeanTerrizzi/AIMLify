---
id: deploying-models
title: Deploying Models
summary: Batch versus online serving, model APIs, containers, shadow mode, canaries and blue-green releases, and rolling back safely.
minutes: 22
xp: 90
tags: mlops, deployment, serving, canary
---

A model creates no value until it runs where decisions are made. Deployment is where ML engineering becomes software engineering, with the extra twist that a model can be "working" (no errors, fast responses) while being badly wrong.

## Batch or online?

| Pattern | How it works | Good for |
|---|---|---|
| **Batch scoring** | Score everything on a schedule; write results to a table | Daily churn scores, weekly recommendations, risk reports |
| **Online (real-time)** | An API scores each request as it arrives | Fraud checks at checkout, search ranking, chat |
| **Streaming** | Score events from a stream within seconds | Monitoring, near-real-time alerts |
| **On-device** | The model runs on the phone or edge device | Privacy, offline use, zero network latency |

Batch is simpler, cheaper and easier to debug. Choose online only when the decision really needs fresh inputs or must happen within a request.

## The online serving path

A typical online model service:

1. receives a request and **validates** it;
2. fetches extra features (from a feature store or cache);
3. runs **preprocessing identical to training**;
4. calls the model;
5. applies business rules and thresholds;
6. **logs** inputs, features, outputs and the model version, for monitoring, debugging and future training data.

Models are usually packaged in **containers** with pinned dependencies and served behind a REST or gRPC API, often with a model server (Triton, KServe or BentoML, or a specialised one such as vLLM for LLMs). A **model registry** stores versioned artefacts with their metrics and lineage, so you always know exactly what's running.

## Releasing safely

Offline metrics don't guarantee online success, so release new models gradually:

- **Shadow mode**: the new model receives a copy of real traffic and its predictions are logged but not used. It catches crashes, latency problems and skew with zero user risk.
- **Canary release**: send a small slice of traffic (1–5%) to the new model and compare error rates, latency and business metrics with the current one before widening.
- **A/B test**: randomised comparison on the metrics that matter, run long enough to be trusted (see the A/B testing lesson).
- **Blue-green**: run the old and new versions side by side and switch traffic instantly. Switching back is just as instant.

Always keep **rollback** one command (or one automatic trigger) away, and make sure the old model's features still exist.

## Latency budgets and SLOs

Set **service-level objectives** (for example, "p99 latency under 80 ms, 99.9% availability") and design within them: a smaller model, cached features, batching, or a fast fallback model (or a rule) when the main one is slow or down. A model that times out is worse than a slightly less accurate one that always answers.

:::exercise
id: mlops-canary
title: A canary verdict
--- prompt
Write `canary_verdict(base_err, base_n, can_err, can_n, min_n=1000, z_crit=2.0)` comparing the error **rates** of the current model (base) and the canary. If `can_n < min_n`, return `"wait"`. Otherwise compute the pooled two-proportion z-statistic $z = (\hat p_c - \hat p_b) / \sqrt{\hat p(1 - \hat p)(1/n_b + 1/n_c)}$: return `"rollback"` if $z > z_{crit}$ (the canary is significantly worse), and `"promote"` otherwise. If the pooled rate is 0 or 1, return `"promote"`.
--- starter
def canary_verdict(base_err, base_n, can_err, can_n, min_n=1000, z_crit=2.0):
    return "promote"
--- solution
from math import sqrt

def canary_verdict(base_err, base_n, can_err, can_n, min_n=1000, z_crit=2.0):
    if can_n < min_n:
        return "wait"
    pb, pc = base_err / base_n, can_err / can_n
    pool = (base_err + can_err) / (base_n + can_n)
    if pool in (0.0, 1.0):
        return "promote"
    z = (pc - pb) / sqrt(pool * (1 - pool) * (1 / base_n + 1 / can_n))
    return "rollback" if z > z_crit else "promote"
--- tests
assert canary_verdict(200, 100_000, 3, 500) == "wait", "Too few canary requests to judge"
assert canary_verdict(200, 100_000, 21, 10_000) == "promote", "0.21% vs 0.20% is within noise"
assert canary_verdict(200, 100_000, 60, 10_000) == "rollback", "0.6% vs 0.2% is clearly worse"
assert canary_verdict(0, 50_000, 0, 5_000) == "promote", "No errors anywhere"
assert canary_verdict(500, 100_000, 30, 10_000) == "promote", "A canary that is better is never rolled back"
assert canary_verdict(1000, 100_000, 121, 10_000) == "promote" and canary_verdict(1000, 100_000, 122, 10_000) == "rollback", "1.21% against 1.00% gives z = 1.99, and 1.22% gives 2.09"
assert canary_verdict(100, 10_000, 1220, 100_000) == "promote" and canary_verdict(100, 10_000, 1240, 100_000) == "rollback", "With the group sizes swapped, z is 1.93 and then 2.09: both groups' sizes matter"
--- hint
Return "wait" first; then compute both rates, the pooled rate and z, and compare z with the critical value.
:::

:::quiz
Q: A churn model's scores are used once a week by the marketing team. Which serving pattern fits?
+ Batch scoring on a schedule
- A real-time API with a 10 ms latency budget
- On-device inference
E: Weekly decisions don't need real-time predictions, and batch is far simpler.

Q: What is the purpose of shadow mode?
+ Testing a model on real traffic without using its output
- Hiding the model from competitors, who could copy it by sending many requests
- Training the model on production data
E: It reveals crashes, latency issues and training–serving skew before anyone is affected.

Q: Why should an online model service log the features it actually used for each prediction?
+ To find drift, errors and skew later
- Logging is required for the model to run
- To make the next prediction for that user faster
E: Without logs you can't explain or improve what happened in production. The logs also become future training data.

Q: Which practices make model releases safer? (Select all that apply.)
+ Canary releases to a small share of traffic
+ Keeping a one-step rollback
+ A fallback model or rule when the main model is slow or down
- Replacing the old model everywhere at once
E: Gradual, reversible releases limit the damage of a bad model.
:::
