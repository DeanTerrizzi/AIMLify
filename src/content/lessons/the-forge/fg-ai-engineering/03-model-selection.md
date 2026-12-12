---
id: model-selection
title: Choosing a Model
summary: Pick the right model for the job. Quality on your task, cost, latency and control; open weights versus APIs; what public benchmarks can and can't tell you; the cost–quality frontier; and routing and cascades.
minutes: 20
xp: 80
tags: ai engineering, model selection, benchmarks, routing, cascades
added: 0.5.0
---

There are hundreds of models, new ones every month, and leaderboards that disagree. Choosing well is a skill: get it wrong and you pay too much, wait too long or ship something that fails on your users' questions.

## What actually matters

Rank candidates on the criteria your product needs, roughly in this order:

1. **Quality on your task**, measured on your own data, not on a leaderboard.
2. **Cost** per request at your expected volume.
3. **Latency**: time to first token and total time, at your typical input and output lengths.
4. **Context length and modalities**: can it read your 80-page contracts, or images?
5. **Control and compliance**: where your data goes, whether you can fine-tune, licence terms, data residency.
6. **Operational risk**: rate limits, uptime, deprecation schedules, and depending on a single vendor.

## Open weights or an API?

| | API model | Open-weight model you host |
|---|---|---|
| Best available quality | Usually the frontier | Often close behind |
| Getting started | Minutes | Days: serving, scaling, monitoring |
| Cost at low volume | Cheap: pay per token | Expensive: idle GPUs |
| Cost at high volume | Can get expensive | Can be much cheaper |
| Data control | Leaves your network | Stays with you |
| Customisation | Limited fine-tuning options | Full: fine-tune, quantise, change the decoding |
| Change risk | The provider can update or retire it | Frozen until you change it |

Many teams prototype on an API, then move high-volume, well-understood tasks to smaller hosted models once they have evaluation data to prove the switch is safe.

## What benchmarks can't tell you

Public benchmarks measure broad abilities: knowledge, maths, coding, instruction following. They're useful for shortlisting, but treat them with care:

- **Contamination.** Benchmark questions leak onto the web and into training data, so scores can reflect memorisation.
- **Saturation.** When the top models all score above 90%, the differences are mostly noise.
- **Prompt sensitivity.** Small changes in prompt format can move scores by several points, and labs don't always evaluate the same way.
- **Mismatch.** A benchmark is someone else's task. Your support tickets, your codebase and your documents are different.

The answer is a **private evaluation set**: a few hundred real, representative examples from your product, with expected answers or a rubric, kept out of anything public. Run every candidate through the same prompts and pipeline. It's the single most valuable asset in model selection, and it's reused for every future model swap.

## The cost–quality frontier

Plot candidates by quality on your eval against cost. A model is **dominated** if another is at least as good and at most as expensive, and strictly better on one of the two. The models left over form the **Pareto frontier**: the only sensible choices. Which point on the frontier you pick depends on what an extra point of quality is worth to you.

## Routing and cascades

You don't have to pick a single model.

- **Routing**: a cheap classifier sends each request to the model best suited to it: simple FAQs to a small model, hard reasoning to a large one.
- **Cascades**: try the cheap model first and escalate to the expensive one only when a check fails, such as low confidence, an invalid format or a failed test. If a fraction $p$ escalates, the expected cost per request is

$$c_{\text{small}} + p \cdot c_{\text{large}}.$$

You pay for the small model on every request, and for the large one only on escalations. If the small model handles most traffic well, and the check reliably catches its failures, you get near-large quality at a fraction of the cost.

:::callout interview "Which model would you use?"
Don't name a model. Describe the process: define success with a private eval set from real traffic, shortlist three or four candidates across the price range, measure quality, cost and latency on the same pipeline, pick from the Pareto frontier given the product's constraints, and keep the eval so the next model swap takes a day, not a quarter.
:::

:::exercise
id: aie-pareto-cascade
title: The Pareto frontier and cascade costs
--- prompt
Write two functions:

- `pareto_front(models)` takes a list of dicts with keys `"name"`, `"quality"` (higher is better) and `"cost"` (lower is better), and returns the names of the models that aren't dominated, in their original order. A model is dominated if another has quality ≥ and cost ≤, with at least one strictly better.
- `cascade(cost_small, cost_large, p_escalate, acc_kept, acc_large)` returns `(expected_cost, expected_accuracy)` for a cascade where every request goes to the small model and a fraction `p_escalate` is passed on to the large one. `acc_kept` is the small model's accuracy on the requests it keeps, and `acc_large` the large model's accuracy on the ones it receives.
--- starter
def pareto_front(models):
    best = max(models, key=lambda m: m["quality"])
    return [best["name"]]


def cascade(cost_small, cost_large, p_escalate, acc_kept, acc_large):
    cost = (1 - p_escalate) * cost_small + p_escalate * cost_large
    accuracy = (acc_kept + acc_large) / 2
    return cost, accuracy
--- solution
def pareto_front(models):
    front = []
    for m in models:
        dominated = any(
            o["quality"] >= m["quality"] and o["cost"] <= m["cost"]
            and (o["quality"] > m["quality"] or o["cost"] < m["cost"])
            for o in models
        )
        if not dominated:
            front.append(m["name"])
    return front


def cascade(cost_small, cost_large, p_escalate, acc_kept, acc_large):
    cost = cost_small + p_escalate * cost_large
    accuracy = (1 - p_escalate) * acc_kept + p_escalate * acc_large
    return cost, accuracy
--- tests
models = [
    {"name": "tiny", "quality": 0.62, "cost": 0.1},
    {"name": "small", "quality": 0.74, "cost": 0.5},
    {"name": "old-large", "quality": 0.73, "cost": 4.0},
    {"name": "medium", "quality": 0.81, "cost": 1.5},
    {"name": "pricey", "quality": 0.81, "cost": 3.0},
    {"name": "frontier", "quality": 0.88, "cost": 10.0},
]
assert pareto_front(models) == ["tiny", "small", "medium", "frontier"], f"Got {pareto_front(models)}: drop models that another beats or matches on both quality and cost"
cost, acc = cascade(1.0, 20.0, 0.15, 0.95, 0.9)
assert abs(cost - 4.0) < 1e-9, "Every request pays for the small model; escalations also pay for the large one"
assert abs(acc - (0.85 * 0.95 + 0.15 * 0.9)) < 1e-9, "Weight each model's accuracy by the share of requests it answers"
--- hint
For the front, loop over the models and keep one only if no other model is at least as good on both criteria and strictly better on one. For the cascade, the small model's cost is paid on every request.
:::

:::quiz
Q: A model scores 92% on a popular public benchmark but 61% on your private evaluation set. Which explanations are plausible?
+ The benchmark is unlike your task
+ The benchmark's questions leaked into the model's training data
- Private evaluation sets are always wrong
- The model must have been updated between the two runs
E: Benchmarks measure someone else's task, and contamination inflates scores. Your private eval is the number that matters for your product.

Q: In a cascade, the small model costs 1 unit per request and the large model 20. If 15% of requests escalate, what is the expected cost per request?
= 4
E: 1 + 0.15 × 20 = 4 units, against 20 for always using the large model.

Q: Which is NOT a usual reason to host an open-weight model yourself?
+ It always gives the best quality available
- Your data must stay inside your network
- Your traffic is high enough that per-token API prices dominate costs
- You need to fine-tune or change how decoding works
E: The very best quality is usually found in frontier API models; hosting your own is about control, cost at scale and customisation.

Q: Two models have the same quality on your evaluation; one costs three times as much. Where is the expensive one?
+ Off the Pareto frontier: it is dominated
- On the frontier, because it is more expensive
- It depends on its benchmark scores
- It is the safer choice
E: Same quality at a higher cost is dominated, unless it wins on something else you measure, such as latency.
:::
