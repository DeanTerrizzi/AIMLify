---
id: system-design-rounds
title: Acing ML and LLM System Design Rounds
summary: How the design round is run and scored, a minute-by-minute plan for 45 minutes, common prompts for ML, LLM and infrastructure roles, napkin maths for scale, and the mistakes that sink candidates.
minutes: 18
xp: 55
tags: interviews, system design, llm, careers
---

The system design round is where interviewers judge seniority. There's no single right answer: they're watching how you turn a vague goal into a working, measurable system, and how you reason about trade-offs. The Forge's ML System Design module teaches the content; this lesson is about **performing** in the room.

## What's being scored

- **Requirements**: did you clarify the goal, users, scale and constraints before designing?
- **ML framing**: what exactly is predicted, from what inputs, with which labels?
- **Data**: sources, labelling, quality, freshness and leakage.
- **Modelling**: a sensible baseline first, then justified improvements.
- **Evaluation**: offline metrics tied to the goal, then online experiments.
- **Serving and scale**: latency, throughput, cost, caching, fallbacks.
- **Operations**: monitoring, drift, retraining, failure handling.
- **Communication**: driving the conversation, checking in, adapting to hints.

## A 45-minute plan

| Minutes | Do this |
|---|---|
| 0 to 5 | Clarify the goal, users, scale and constraints. State assumptions out loud. |
| 5 to 10 | Frame it as ML: the prediction target, labels, the metric that matters and a baseline. |
| 10 to 20 | Data and features; sketch the high-level architecture (candidate retrieval, ranking, serving). |
| 20 to 30 | Model choices and training; offline evaluation. |
| 30 to 40 | Serving, latency and cost; monitoring and online A/B tests. |
| 40 to 45 | Bottlenecks, failure modes, next steps; invite questions. |

Draw as you talk: boxes for components, arrows for data flow. Pause every few minutes to ask whether the interviewer wants more depth somewhere.

## Common prompts

- **Classic ML**: a news feed or video recommender, search ranking, ads click-through prediction, fraud detection, content moderation, estimated delivery time, notification ranking, "people you may know".
- **LLM era**: a customer-support assistant using company documents, a coding assistant, document question answering over millions of files, an evaluation platform for LLM features, an agent that takes actions with tools.
- **Infrastructure**: a feature store, a training platform shared by many teams, a model-serving system with autoscaling, a GPU cluster scheduler, an LLM inference service.

## LLM system design specifics

LLM designs add their own questions: hosted API or open-weights model (cost, latency, privacy, control); cost per request in tokens; time to first token and streaming; context management and retrieval; guardrails against prompt injection and unsafe output; an evaluation set and judge calibrated against human labels; caching repeated prompts; and fallbacks when the model or provider fails.

## Napkin maths

Quantify early, because numbers drive the design. For example, 100 million daily users each loading a feed 20 times a day is 2 billion requests a day, about 23,000 per second on average and perhaps two to three times that at peak. If ranking must finish in 100 ms, you can't score a million candidates per request with a large model, which is why retrieval and ranking are separate stages. The Napkin Math Sprint drills exactly this kind of estimate.

## Mistakes that sink candidates

- Jumping to a model architecture before clarifying the problem.
- No baseline, and no honest evaluation plan.
- Ignoring labels: where do they come from, how delayed and how noisy are they?
- Forgetting latency, cost and monitoring.
- Going silent or letting the interviewer drive. You should lead, and check in.
- Name-dropping technologies without explaining why they fit.

:::quiz
Q: 100 million daily users each load a feed 20 times per day. Roughly how many requests per second is that on average?
= 100e6*20/86400 ~ 3%
E: 2 billion a day ÷ 86,400 seconds ≈ 23,000 requests per second, with peaks perhaps two to three times higher.

Q: What should you do in the first five minutes of a design round?
+ Clarify the goal, users, scale and constraints
- Draw the neural network architecture, because the rest of the design depends on it
- List every technology you know
E: Designing the wrong system well still fails. State your assumptions too.

Q: Why are recommendation and search systems split into retrieval and ranking stages?
+ Scoring every item with a big model takes too long
- Ranking models can't handle more than ten items at a time
- It's a legal requirement in most of the countries they serve
E: Cheap retrieval, then expensive ranking on a few hundred candidates.

Q: Which considerations are specific to LLM system design? (Select all that apply.)
+ Cost per request in tokens and time to first token
+ Guardrails against prompt injection and an evaluation set with a calibrated judge
- Whether to use a decision tree for the user interface
E: LLM systems add cost, latency, safety and evaluation concerns to the classic design checklist.
:::
