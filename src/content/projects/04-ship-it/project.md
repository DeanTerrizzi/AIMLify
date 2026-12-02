---
id: ship-it
title: Ship It
tagline: Take a model all the way to production: validated inputs, one feature pipeline, a web API in Docker, and monitoring that catches drift before your users do.
icon: Rocket
gradient: from-emerald-400 to-teal-500
hours: 6
roles: ml-engineer, infra, data-scientist
repo: churn-service
added: 0.2.0
---
Most models never deliver value, not because they're inaccurate, but because they never make it safely into production, or quietly rot once they're there. This project is about everything *around* the model. It's the work ML engineers spend most of their time on, and the work interviewers probe when they ask "how would you deploy this?"

You'll build a churn-prediction service for a subscription app:

- **input validation** that rejects bad requests with messages a caller can act on;
- **one feature pipeline** fitted at training time and reused unchanged at serving time, the standard cure for training–serving skew;
- **training with a business-driven threshold** (catch at least 70% of churners) and a **versioned JSON artifact** (no pickles);
- a **framework-free request handler** with proper 400/422/200 responses, wrapped for you in a **FastAPI** app and a **Dockerfile** in the export;
- **monitoring**: data drift with the population stability index, and p95/p99 latency over a rolling window;
- a **six-week production simulation** with a price rise, a new market, an upstream bug and a usage dip. Your monitoring has to catch each one.

**Why it impresses.** Lots of candidates can train a model in a notebook. Far fewer can show a tested service with validation, a reproducible artifact, a containerised API, CI and monitoring, plus a written incident review of what the alerts meant. That's what an ML engineering hiring manager wants to see.

:::writeup
id: overview
title: What I built
words: 40
--- prompt
A few sentences for the top of your README: what does the service do, how is it deployed, and what does it watch for?
:::

:::writeup
id: design
title: Design decisions
words: 80
--- prompt
Explain the choices you'd defend in a design review: why validation is strict about some things and lenient about others (an unseen country is valid), why one pipeline serves both training and serving, how you chose the decision threshold, and why the artifact is JSON with a content-hash version.
:::

:::writeup
id: incidents
title: What the six weeks showed
words: 70
--- prompt
Write a short incident review from `results/monitoring.md`. For each alert, say what caused it and what you'd do (retrain, fix the upstream bug, update the schema, or nothing). Which drift actually hurt the model, and which only looked alarming? What did the 8 failed requests in week 5 tell you?
:::

:::writeup
id: next
title: What I'd do next
words: 25
--- prompt
What would you add before trusting this with real customers? For example: automatic retraining, shadow deployment, delayed-label tracking, alerting to a pager, load testing, or a gradient-boosted model.
:::
