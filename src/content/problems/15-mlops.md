---
topic: mlops
---

:::problem
id: mlops-psi
title: Population Stability Index
difficulty: 2
tags: monitoring, drift, psi
answer: (0.6 - 0.5)*ln(0.6/0.5) + (0.4 - 0.5)*ln(0.4/0.5)
tolerance: 0.5%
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
+ Training–serving skew: compute features once with shared code (for example, a feature store) or log serving features for training
- Concept drift: retrain more often
- Overfitting: add regularisation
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
+ Sending a small share of live traffic to the new version, watching its metrics, then gradually increasing the share if it's healthy
- Testing the model only on synthetic data
- Replacing the old model for all users at once
- Running the model only at night
--- hint
Think of limiting the blast radius.
--- solution
Canaries limit how many users a bad model can hurt, and they catch problems offline tests miss, such as latency spikes, error rates or feature skew. Define automatic rollback criteria before the rollout starts.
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
+ The new model receives copies of real requests and its predictions are logged for comparison, but users only see the old model's outputs
- Users see both models' outputs side by side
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
+ The code version, training data version, hyperparameters, environment, evaluation results and who approved the release
- Only the model file
- Only the final accuracy number
- The name of the engineer's laptop
--- hint
Could someone rebuild and re-evaluate the model from what's recorded?
--- solution
Reproducibility and accountability need the full lineage: code commit, data snapshot, configuration, dependency versions, metrics on fixed evaluation sets, and approvals. Registries such as MLflow's track this alongside the model artefact and its deployment stage.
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
+ Keep a regular schedule, but also trigger retraining (and alerts) when monitored performance or input drift crosses thresholds, with automatic evaluation gates before deployment
- Never retrain once deployed
- Retrain every minute regardless of data
- Retrain only when a customer complains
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
+ Rolling back to the previous model version, which is still deployable from the registry, via a config or feature-flag switch
- Retraining a new model from scratch
- Debugging the model in production before taking any action
- Waiting for the next scheduled release
--- hint
Stop the damage first, then investigate.
--- solution
Keep the previous version ready to serve and make switching a configuration change, not a code deployment. Roll back first, then investigate with logged inputs and predictions, and add the failure as a regression test to the release gates.
:::
