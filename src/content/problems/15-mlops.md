---
topic: mlops
---

:::problem
id: mlops-psi
title: Population Stability Index
difficulty: 2
tags: monitoring, drift, psi
answer: (0.6 - 0.5)*ln(0.6/0.5) + (0.4 - 0.5)*ln(0.4/0.5)
tolerance: 2%
source: AIMLify
--- prompt
A feature had 50% of its values in bin A and 50% in bin B in training. In production this week it's 60% and 40%. What is the population stability index, $\sum_i (a_i - e_i)\ln(a_i/e_i)$?
--- hint
Compute each bin's term and add them.
--- solution
$0.1\ln 1.2 + (-0.1)\ln 0.8 = 0.0182 + 0.0223 \approx 0.041$. A common rule of thumb reads PSI below 0.1 as stable, 0.1 to 0.25 as a moderate shift and above 0.25 as a major shift, so this is worth watching but not alarming.
:::

:::problem
id: mlops-training-serving-skew
title: Great Offline, Poor in Production
difficulty: 1
tags: deployment, skew
source: AIMLify
--- prompt
A model performs well on held-out data, but its production predictions are poor. You discover that the training pipeline computes "average basket value" in SQL while the serving code reimplements it in Java, slightly differently. What is this called, and what's the robust fix?
--- choices
+ Training–serving skew: compute the feature once, with shared code
- Concept drift: retrain more often, so that the model keeps up with customers
- Overfitting: add regularisation, so that small differences matter less
- Label noise: relabel the data
--- hint
The model sees different feature definitions in the two environments.
--- solution
When the same feature is computed by two code paths, small differences in definitions, time windows or missing-value handling corrupt predictions silently. Share one implementation, or log the exact features used at serving time and train on those. Compare feature distributions between training and serving as a monitor.
:::

:::problem
id: mlops-canary
title: Rolling Out a New Model
difficulty: 1
tags: deployment, canary
source: AIMLify
--- prompt
What is a canary release of a new model version?
--- choices
+ Sending it a small share of live traffic first
- Testing the model only on synthetic data before any user sees it
- Replacing the old model for all users at once, late at night
- Running it beside the old one without showing users its outputs
--- hint
Think of limiting the blast radius.
--- solution
You watch its metrics, and gradually increase the share if it's healthy. Canaries limit how many users a bad model can hurt, and they catch problems offline tests miss, such as latency spikes, error rates or feature skew. Define automatic rollback criteria before the rollout starts.
:::

:::problem
id: mlops-shadow
title: Shadow Deployment
difficulty: 2
tags: deployment, shadow mode, testing
source: AIMLify
--- prompt
In a shadow deployment, what happens to the new model's predictions?
--- choices
+ They're logged for comparison, but users only see the old model's outputs
- Users see both models' outputs side by side, and their choices decide which of the two is kept
- The new model replaces the old one for half the users
- The predictions are discarded without logging
--- hint
"Shadow" means it runs alongside without affecting anyone.
--- solution
Shadow mode tests a model on real traffic with zero user risk: you can compare its predictions with the current model's, measure latency and catch crashes. What it can't measure is user response to the new predictions; that needs an A/B test or canary.
:::

:::problem
id: mlops-registry
title: What to Record for Each Model
difficulty: 1
tags: reproducibility, model registry
source: AIMLify
--- prompt
Six months from now, an auditor asks exactly how the model serving today was produced. What should your model registry have recorded?
--- choices
+ The code, data, settings, test results and who approved it
- Only the model file
- Only the final accuracy number, because the rest can be worked out from it
- The name and job title of every engineer who worked on the project
--- hint
Could someone rebuild and re-evaluate the model from what's recorded?
--- solution
Reproducibility and accountability need the full lineage: code commit, data snapshot, configuration, dependency versions, metrics on fixed evaluation sets, and approvals. Registries such as MLflow's keep most of this next to the model artefact and mark which version is live; approvals often need a process around them.
:::

:::problem
id: mlops-fanout-tail
title: Tail Latency in a Fan-Out
difficulty: 2
tags: latency, reliability, tail latency
answer: 1 - 0.99^10
tolerance: 0.5%
source: Classic
--- prompt
Each request to your ranking service calls 10 feature services in parallel and must wait for all of them. Each feature service is slow on 1% of calls, independently. What fraction of ranking requests are slow?
--- hint
A request is fast only if all 10 calls are fast.
--- solution
$1 - 0.99^{10} \approx 0.096$: nearly 10% of requests, from components that are each slow only 1% of the time. Fan-out amplifies tail latency, which is why systems use timeouts with fallback values, hedged requests and caching for feature lookups.
:::

:::problem
id: mlops-availability
title: Availability in Series
difficulty: 1
tags: reliability, availability
answer: 0.999^3
tolerance: 0.01%
source: Classic
--- prompt
A prediction depends on three services in series, each available 99.9% of the time, independently. What is the availability of the whole path?
--- hint
All three must be up at once.
--- solution
$0.999^3 \approx 0.997$, so about 0.3% downtime, roughly 26 hours a year. Each dependency in series lowers availability; fallbacks such as a cached prediction or a simple rule-based default keep the product working when the model path fails.
:::

:::problem
id: mlops-retrain-trigger
title: When to Retrain
difficulty: 2
tags: monitoring, retraining
source: AIMLify
--- prompt
Your demand-forecasting model is retrained on a fixed monthly schedule. Which policy is usually better?
--- choices
+ Keep the schedule, and also retrain when drift is detected
- Never retrain once deployed, so that results stay easy to compare
- Retrain every minute, whether or not any new data has arrived
- Retrain only when a customer complains about a wrong forecast
--- hint
Some changes are gradual; others, like a holiday or a pricing change, are sudden.
--- solution
Schedules handle gradual change; triggers catch sudden shifts. Every retrained model should pass the same evaluation gates as the original (comparison with the current model on fixed and recent data), so automation can't ship a worse model.
:::

:::problem
id: mlops-drift-type
title: Which Drift Is This?
difficulty: 1
tags: monitoring, concept drift, data drift
source: AIMLify
--- prompt
After a competitor launches a cheaper product, customers with exactly the same profiles as before churn at a much higher rate. The input feature distributions look unchanged. What kind of drift is this?
--- choices
+ Concept drift: the relationship between the features and the target has changed
- Data (covariate) drift: the input distribution has changed
- No drift
- Label noise
--- hint
The inputs look the same; what they mean for the outcome changed.
--- solution
Covariate drift changes $P(x)$; concept drift changes $P(y \mid x)$. Input monitoring alone can't detect concept drift, so you also need delayed ground-truth labels or proxies such as complaint rates, plus regular retraining.
:::

:::problem
id: mlops-replicas
title: How Many Replicas?
difficulty: 2
tags: capacity planning, serving
answer: 30
tolerance: 0
source: AIMLify
--- prompt
Each model-serving replica handles 40 requests per second within your latency target. Peak traffic is 900 requests per second, and you want 30% headroom above the peak. What is the minimum number of replicas?
--- hint
Capacity needed $= 900 \times 1.3$; round up.
--- solution
$900 \times 1.3 = 1{,}170$ requests per second, and $1{,}170 / 40 = 29.25$, so 30 replicas. Spread them across zones so losing one zone doesn't remove the headroom, and autoscale on queue depth or latency rather than CPU alone.
:::

:::problem
id: mlops-fast-rollback
title: A Bad Model Is Live
difficulty: 1
tags: deployment, rollback, incident response
source: AIMLify
--- prompt
A newly deployed model starts making obviously wrong recommendations. What should your system make possible within minutes?
--- choices
+ Switching back to the previous version, which is kept ready to serve
- Retraining a new model from scratch on the data that the faulty one got wrong
- Debugging the model in production before taking any action
- Waiting for the next scheduled release
--- hint
Stop the damage first, then investigate.
--- solution
Keep the previous version ready to serve and make switching a configuration change, not a code deployment. Roll back first, then investigate with logged inputs and predictions, and add the failure as a regression test to the release gates.
:::

:::problem
id: ops-case-platform
title: Design a Retraining and Deployment Platform
difficulty: 3
tags: pipelines, model registry, deployment, validation
source: Design case
added: 0.5.0
--- prompt
A company runs 150 models (fraud, pricing, recommendations, forecasting), and each team retrains its models by hand in its own way. Design a shared platform that retrains models, validates them and gets them into production safely and automatically.
--- hint
What should be impossible on this platform? Start from the failures you most want to prevent.
--- hint
A new model should pass gates before training, after training and after deployment. What does each gate check?
--- solution
**1. Goals.** Every model can be reproduced; no bad model reaches production unnoticed; shipping is fast; everyone can see what is running where; costs are visible per team.

**2. Building blocks.**
- *Data snapshots and versioning*, so each training run can be repeated exactly.
- *A feature store* with point-in-time-correct joins for training and the same feature code for serving, which removes training/serving skew.
- *An orchestrator* that runs pipelines on a schedule or on triggers (new data, detected drift).
- *Experiment tracking and a model registry*: every model version records its data, code, parameters, metrics and owner.
- *Deployment tooling* for shadow, canary and A/B releases, with one-click rollback.
- *Monitoring* with alerts routed to the owning team.

**3. Validation gates.**
- *Before training:* schema, row counts, missing-value rates and distribution shift compared with the last run. Training on half a day's data is a classic silent failure.
- *After training:* compare with the production model on the same holdout; require no regression beyond a set margin on any important slice; check calibration, fairness metrics, latency and size budgets, and behavioural tests (for example, "a higher income never lowers the credit score").
- *High-risk models* also need a human sign-off.

**4. Deployment.** Package the model *with* its preprocessing in one container. Run it in shadow (scored on live traffic, not used), then canary at 1%, 10% and 100%, with automatic rollback if guardrail metrics break.

**5. When to retrain.** On a schedule (simple and predictable), on performance drops (needs labels, which may be late), or on input drift (early, but noisy). Most teams combine a schedule with drift alerts.

**6. Organisation.** A platform team owns the paved road: templates, shared pipelines and documentation. Model teams own their models and their alerts. Track compute cost per team.

**Pitfalls to mention:** pipelines that fail silently, feedback loops (a model's decisions shape its future training data), and comparing a challenger with the champion on data the champion itself selected.
:::

:::problem
id: ops-case-llm-serving
title: Design Serving for an Open-Weights LLM
difficulty: 4
tags: llm serving, napkin math, kv cache, gpus
source: Design case
added: 0.5.0
--- prompt
Your company will self-host a 70-billion-parameter open-weights chat model for its internal products. Peak load is 200 requests per second, with prompts of about 1,000 tokens and answers of about 250 tokens.

Design the serving system and estimate how many GPUs you need. Assume each GPU has 80 GB of memory, about 3 TB/s of memory bandwidth and roughly $10^{15}$ FLOP/s of 16-bit compute.
--- hint
Split the work into *prefill* (reading the prompt, compute-heavy) and *decode* (generating tokens one at a time, limited by memory bandwidth). A forward pass costs about $2N$ FLOPs per token for a model with $N$ parameters.
--- hint
For one decode step, every GPU has to read its share of the weights once, however many sequences are in the batch. That's why batching helps so much.
--- solution
**1. Will it fit?** In 16-bit, 70 billion parameters take $70 \times 10^9 \times 2 = 140$ GB, so one 80 GB GPU can't hold them. Split each model copy across 4 GPUs with tensor parallelism: 35 GB of weights per GPU, leaving room for the KV cache.

**2. KV cache.** With grouped-query attention (say 80 layers, 8 key–value heads of size 128), each token stores $2 \times 80 \times 8 \times 128 \times 2 \approx 330$ KB. A 1,250-token conversation needs about 0.4 GB, and a batch of 64 needs about 26 GB per model copy. That fits comfortably.

**3. Prefill estimate.** $200 \times 1{,}000 = 2 \times 10^5$ prompt tokens per second, at $2N = 1.4 \times 10^{11}$ FLOPs each, is $2.8 \times 10^{16}$ FLOP/s. At a realistic 50% of peak (0.5 PFLOP/s per GPU), that's about **56 GPUs**.

**4. Decode estimate.** $200 \times 250 = 50{,}000$ output tokens per second. Each step, each GPU reads its 35 GB of weights plus some KV cache, about 12–15 ms at 3 TB/s. So a 4-GPU copy does about 65 steps a second. With 64 sequences per batch, that's roughly 4,000 tokens per second per copy, so you need about 13 copies, or **52 GPUs**.

**5. Total.** Roughly 100 GPUs at peak in 16-bit. The big levers:
- *Prefix caching:* if most prompts share a long system prompt, its prefill is computed once and reused.
- *8-bit (FP8) weights:* about half the memory traffic and twice the compute throughput, if quality holds on your evaluations.
- *Larger decode batches:* more throughput, but slower per-token speed for each user.
- *Speculative decoding:* a small draft model proposes tokens and the big model verifies several at once.
- *Separate prefill and decode pools*, so long prompts don't stall token generation.

**6. The serving system.** An inference engine with continuous batching (requests join and leave the batch at every step) and paged KV-cache memory. In front of it: a gateway with authentication, per-team rate limits and quotas, routing by prompt length, autoscaling on queue depth, and a fallback (a smaller model or an external API) when overloaded.

**7. Service levels and monitoring.** Set targets for time to first token (dominated by prefill and queueing) and time per output token (the decode step, here about 15 ms, so roughly 60 tokens a second per user). Track GPU utilisation, KV-cache usage, queue length, errors and cost per million tokens. Re-run your quality evaluations whenever you change the quantisation or the engine.
:::

:::problem
id: ops-case-delayed-labels
title: Design Monitoring for a Lending Model
difficulty: 3
tags: monitoring, drift, delayed labels, fairness
source: Design case
added: 0.5.0
--- prompt
A credit model approves or declines personal loans. You only learn whether a loan defaults 6 to 12 months later. Design the production monitoring so that problems are caught long before then.
--- hint
If the real outcome takes a year, what can you watch next week? Next month?
--- hint
Whose outcomes do you never observe at all?
--- solution
**1. Layers, from fastest to slowest.**
- *Service health* (seconds): latency, errors, timeouts.
- *Data quality* (minutes): schema changes, missing values, out-of-range inputs, upstream systems changing a field's meaning.
- *Input drift* (days): compare each feature's live distribution with the training reference, for example with the population stability index $\text{PSI} = \sum_i (a_i - e_i)\ln(a_i/e_i)$, where $e_i$ and $a_i$ are the expected and actual shares of applicants in bin $i$. A common rule of thumb: below 0.1 is stable, above 0.25 is a big shift.
- *Prediction drift* (days): the score distribution and the approval rate, overall and per segment.
- *Early outcomes* (weeks): missed first payments, and loans 30 or 60 days overdue. These are noisy, but they arrive months before defaults.
- *True outcomes* (months): vintage analysis, comparing each month's cohort of loans with its predicted default curve.

**2. Selection bias.** You only see outcomes for loans you approved, so you never learn whether declined applicants would have repaid. A challenger model evaluated only on approved loans looks better or worse than it really is. Options: reject inference (statistical correction), or a small, carefully governed exploration budget of approvals near the threshold, if regulation and risk appetite allow.

**3. Fairness and regulation.** Monitor approval and error rates across protected groups where law and policy allow. Make sure each decline can be explained with reason codes, and keep model documentation current for model-risk review.

**4. Alerting that people trust.** Give each metric an owner, a threshold and a runbook. Require a shift to persist before paging anyone, and group related alerts to avoid alert fatigue.

**5. Responses.** Roll back to the previous model or a rules fallback, recalibrate the scores, or retrain. Large changes go through model-risk review before release.
:::
