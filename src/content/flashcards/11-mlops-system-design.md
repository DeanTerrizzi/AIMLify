---
id: mlops-system-design
title: MLOps & System Design
description: Production patterns, monitoring and the building blocks of ML system design.
icon: Workflow
---

Q: Training–serving skew
A: Features computed differently in training and in serving, so the model sees different inputs in production. Fix with shared feature code, a feature store, or by logging serving features for training.

Q: Data drift versus concept drift
A: Data (covariate) drift: $P(x)$ changes. Concept drift: $P(y \mid x)$ changes. Input monitoring catches the first; the second needs labels or proxy outcomes.

Q: Population stability index rules of thumb
A: Below 0.1: stable. 0.1 to 0.25: moderate shift, investigate. Above 0.25: major shift.

Q: Shadow, canary and A/B deployments
A: Shadow: the new model sees real traffic, but users don't see its outputs. Canary: a small slice of users gets it, ramping up if healthy. A/B: randomised comparison to measure impact.

Q: What a feature store provides
A: One definition per feature, an offline store with point-in-time-correct history for training and an online store with low-latency fresh values for serving.

Q: What to monitor for a deployed model
A: System health (latency, errors, throughput), data quality and drift, prediction distributions, model quality when labels arrive, and the business metric it's meant to move.

Q: What a model registry records
A: Each version's artefact, code commit, data version, configuration, evaluation results, lineage, stage and approvals, so models are reproducible and rollbacks are instant.

Q: The ML system design interview structure
A: Clarify requirements and scale; frame the ML problem and metric; data and labels; features; baseline then model; offline evaluation; serving and latency; online testing; monitoring and iteration.

Q: Retrieval and ranking funnel
A: Cheap candidate generation (two-tower embeddings, approximate nearest neighbours, heuristics) narrows millions of items to hundreds; a heavier ranker orders them; re-ranking adds diversity and business rules.

Q: Two-tower model
A: Separate networks embed users (or queries) and items into one space; the score is a dot product, so item embeddings can be precomputed and searched with nearest-neighbour indexes.

Q: Position bias in click data
A: Higher positions get more clicks regardless of relevance. Correct with position features, inverse-propensity weighting, randomisation or human labels.

Q: Delayed labels
A: Outcomes such as chargebacks or churn arrive weeks later. Train on matured data, use early proxy signals carefully, and evaluate on fully matured labels.

Q: Sample ratio mismatch
A: The observed split between experiment groups differs significantly from the design (a chi-squared test flags it). It signals broken assignment or logging, so the results can't be trusted.

Q: CUPED
A: Variance reduction for experiments using each user's pre-experiment metric as a covariate. The variance shrinks by a factor of $1 - \rho^2$.

Q: Graceful degradation for ML services
A: Timeouts with fallbacks (cached predictions, a simpler model or a rule), circuit breakers and safe defaults, so model failures don't take the product down.
