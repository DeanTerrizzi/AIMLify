---
id: ml-design-framework
title: The ML System Design Framework
summary: A repeatable structure for designing an ML system end to end, in interviews and in real life, from requirements and framing to data, models, evaluation, serving and monitoring.
minutes: 22
xp: 90
tags: system design, interviews, ml engineering
---

"Design a system that recommends videos." "Design a spam filter for a messaging app." ML system design questions are open-ended on purpose: there's no single right answer. Interviewers look for a structured approach, sensible trade-offs and awareness of what breaks in production. The same structure works for real projects.

## The framework

Spend roughly the first 15% of the time on steps 1–2: designing the wrong system well is still failing.

**1. Clarify the requirements**
- What's the **business goal**, and how is success measured? (Engagement? Revenue? Safety?)
- Who are the users; what's the **scale** (users, items, requests per second)?
- **Latency** budget, freshness needs, platforms (server, mobile)?
- Constraints: privacy, regulation, fairness, budget, explainability.

**2. Frame it as an ML problem**
- What exactly is predicted? (The probability that a user watches more than 30 seconds of this video?)
- Where do the **labels** come from, and how delayed or noisy are they?
- Is ML even needed, or would a rule or a heuristic do?
- **Offline metrics** (AUC, NDCG, recall@k) and **online metrics** (watch time, retention) and how they connect.

**3. Data and features**
- Sources, logging, labelling, sampling, class balance.
- Feature groups: user, item, context, interactions, embeddings.
- **Point-in-time correctness**, freshness (batch or streaming), training–serving consistency.

**4. Model**
- Start with a **baseline** (popularity, logistic regression) and explain why.
- Then the main design; for large-scale ranking problems that's usually a **multi-stage funnel**: cheap **candidate generation** over millions of items → a richer **ranking** model over hundreds → **re-ranking** for diversity, freshness and business rules.
- The loss and any multi-task objectives (click, like, share, watch time).

**5. Evaluation**
- Offline: time-based splits, the metrics from step 2, slice analysis.
- Online: A/B test design, guardrails, run length.

**6. Serving**
- Batch or online; the latency budget split across the stages; caching; precomputed embeddings with ANN retrieval; fallbacks.

**7. Monitoring and iteration**
- Drift, quality and business metrics; retraining cadence; feedback loops and exploration; how you'd debug a sudden drop.

## Napkin numbers to bring

- **QPS**: 100 million daily active users × 20 requests a day ÷ 86,400 seconds ≈ 23,000 requests per second on average, and peak traffic is often 2–3× the average.
- **Ranking cost**: scoring 500 candidates per request at 23,000 QPS means about 11.5 million model evaluations per second, which is why the ranking model has to be cheap per item and candidates are cut down early.
- **Storage**: 10 million items × 256-dimensional float32 embeddings ≈ 10 GB, which fits in memory on one machine.

:::callout interview Interview insight
Interviewers reward **trade-offs stated out loud**: "A two-tower model makes candidate retrieval cheap because item embeddings can be precomputed, but it can't model fine-grained user–item interactions; that's what the ranking stage is for." Name the trade-off, pick a side, justify it with the requirements.
:::

## Common mistakes

- Jumping straight to "use a transformer" before defining the label and the metric.
- An offline metric that doesn't connect to the business goal.
- Ignoring the latency budget and the cost of scoring millions of items.
- Forgetting cold start, feedback loops, data freshness and monitoring.
- No baseline, so no way to know whether the complex model earns its keep.

:::quiz
Q: What should you do first in an ML system design interview?
+ Clarify the goal, users, scale and constraints
- Choose the model architecture, so that the other parts can be built around it
- Write the training code
E: Requirements decide everything else; a great design for the wrong goal fails.

Q: 50 million daily active users each make 40 requests a day. Roughly what is the average QPS?
= 23148 ~ 3%
E: 50 × 10⁶ × 40 / 86,400 ≈ 23,000 requests per second.

Q: Why do large recommenders use a multi-stage funnel (candidate generation → ranking → re-ranking)?
+ An expensive model is too slow for every item
- Each stage uses a different programming language
- Funnels improve training speed, as each stage is small
E: Cheap stages first narrow millions of items to hundreds. The funnel matches model cost to the number of items each stage must score.

Q: Which are signs of a strong ML system design answer? (Select all that apply.)
+ A simple baseline before the complex model
+ Offline metrics tied to an online business metric
+ A plan for monitoring, drift and feedback loops
- Choosing the largest model available
E: Size is never the point; justified trade-offs are.
:::
