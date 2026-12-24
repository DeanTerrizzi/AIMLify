---
id: portfolio-projects
title: Portfolio Projects That Get Interviews
summary: What makes an ML project impressive, project ideas for each role, open-source contributions, competitions and writing, and how to present your work so a busy reviewer sees its value in two minutes.
minutes: 16
xp: 50
tags: careers, portfolio, projects, open source
---

For anyone without years of ML experience on their resume, projects are the strongest evidence you can create. A great project answers the questions interviewers care about: can you take a real problem from data to a working, evaluated system, and can you explain your decisions? Two or three excellent projects beat ten tutorial copies.

## What makes a project impressive

- **A real problem**: something a person or business would care about, not a dataset chosen only because it's famous.
- **End to end**: data collection and cleaning, a baseline, modelling, evaluation, and a way to use it (an API, an app, a demo).
- **Honest evaluation**: a held-out test set, a strong baseline, the right metric, error analysis and uncertainty. This is what separates engineers from tutorial followers.
- **Engineering quality**: readable code, tests for the core logic, reproducible runs, pinned dependencies.
- **A write-up**: the problem, what you tried, what failed, what you learned. Explaining a failure well is impressive.

## Ideas by role

**ML engineer**

- A churn, demand or fraud model with a feature pipeline, a served prediction API, a monitoring dashboard and drift detection.
- A recommender on a public dataset such as MovieLens, with candidate retrieval, a ranking model, offline metrics (NDCG, recall at k) and a simulated A/B test.

**AI engineer**

- A RAG assistant over a real document collection, with an evaluation set of at least 50 questions, retrieval metrics, an LLM judge checked against your own labels, and cost and latency tracking.
- A tool-using agent for a real workflow, with guardrails, a log of failure cases and an analysis of how you fixed them.

**ML infrastructure**

- Data-parallel training across several processes, with measurements of how throughput scales.
- A small inference server with dynamic batching and a benchmark of latency against throughput.
- Quantise a model and chart the accuracy, memory and speed trade-offs.

**Research**

- Reproduce a recent paper's key result, add an ablation the authors didn't run, and write it up.
- Train a small GPT from scratch (start from the tiny-GPT Colab notebook linked in The Forge) and study one question carefully, such as how a learning-rate schedule or tokeniser choice changes the loss.
- An interpretability study on a small open model: find an induction head or a feature direction, and test it causally.

**Data scientist**

- An analysis of a public dataset that ends in a decision memo: a causal question, a careful method, and a recommendation with uncertainty.

## Open source

Contributing to well-known libraries (PyTorch, Hugging Face Transformers, scikit-learn, vLLM and many others) shows you can work in a large codebase, take code review and communicate with maintainers. Start with documentation fixes, tests and issues labelled "good first issue", then grow to bug fixes and small features. A merged pull request in a respected project is a strong, verifiable signal.

## Competitions

Kaggle competitions teach rigorous validation, feature engineering and ensembling under pressure, and top finishes are respected. Two caveats: competitions skip problem framing, data collection and deployment, which jobs require, and leaderboard tricks don't transfer. Treat them as practice in evaluation discipline.

## Present it so it gets noticed

A reviewer may spend two minutes on your project. Make those minutes count:

- **README first screen**: one-sentence problem, a results table or chart, a demo link or GIF, and how to run it in three commands.
- **Pin** your best two or three repositories on GitHub.
- **Write a post** explaining one interesting finding. Writing is a multiplier: it shows communication and gets shared.
- **Put it on your resume** with an impact bullet: what you built, how you measured it and the result.

:::quiz
Q: Which project is most impressive to an ML hiring manager?
+ An end-to-end system on a real problem with a baseline, honest evaluation and a clear write-up
- A copy of a popular tutorial with a different dataset
- Ten small notebooks with no evaluation
E: Depth, evaluation and communication are what they're screening for.

Q: What's a good first contribution to a large open-source ML library?
+ Documentation fixes, tests or issues labelled "good first issue"
- Rewriting the core architecture
- Opening a pull request without reading the contribution guide
E: Small, useful contributions build trust with maintainers.

Q: What do Kaggle competitions not exercise well?
+ Framing the problem and deploying
- Validation discipline, since scores are hidden
- Feature engineering, as the data is fixed
E: The problem and data are handed to you, unlike in most jobs.

Q: What should a project README show on its first screen?
+ The problem, key results, a demo and how to run it
- The full commit history, which proves that you wrote every line of the code yourself
- Your entire resume
E: Busy reviewers decide within a couple of minutes.
:::
