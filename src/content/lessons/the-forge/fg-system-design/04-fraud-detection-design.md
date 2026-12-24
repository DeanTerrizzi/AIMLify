---
id: fraud-detection-design
title: Designing Fraud Detection
summary: Real-time scoring under tight latency, velocity and graph features, delayed and noisy labels, extreme imbalance, cost-based thresholds, review queues and adversaries who adapt.
minutes: 22
xp: 100
tags: fraud detection, system design, imbalance, real-time
---

Fraud detection packs nearly every hard ML problem into one system: rare positives, labels that arrive weeks late, strict latency limits, real money on both sides of every mistake, and an adversary who changes tactics when you catch them. It's a favourite design question at fintech companies, marketplaces and payment processors.

## Requirements

- **What decision?** Approve, decline, step-up verification (like a one-time code), or send to manual review.
- **Latency**: scoring happens inside a checkout, often with a budget of tens of milliseconds.
- **Costs**: a missed fraud costs the transaction amount plus fees; a false decline loses the sale and annoys a real customer, who may never return. Both must be measured in money.
- **Capacity**: the review team can examine only so many cases per day.

## Features

- **Transaction**: amount, merchant category, currency, time.
- **Velocity**: counts and sums over recent windows ("cards used from this device in the last hour", "amount spent in the last 10 minutes"), computed in a streaming pipeline.
- **Behaviour and history**: typical spend, usual locations and devices, account age.
- **Device and network**: device fingerprint, IP reputation, geolocation mismatch.
- **Graph**: links between accounts, cards, devices and addresses. Fraud rings share infrastructure, so graph features and graph neural networks catch coordinated attacks.

## Labels

Chargebacks arrive weeks or months later, and many frauds are never reported. Declined transactions have no outcome at all (the feedback-loop problem). Combine chargebacks, confirmed reports and analyst decisions, give labels time to mature before training, and keep a small randomly sampled stream of transactions you let through (where the risk is acceptable) to estimate true fraud rates without bias.

## Model and decisions

- Gradient-boosted trees on tabular features are the usual backbone; sequence models and graph models add signal.
- Combine with **rules** for known patterns and instant responses to new attacks. Rules are fast to deploy; the model generalises.
- Handle imbalance with class weights or sampling, and evaluate with precision–recall curves.
- Choose thresholds by **expected cost**, not accuracy: decline when $p \cdot \text{loss}_{\text{fraud}} > (1 - p) \cdot \text{cost}_{\text{false decline}}$, with a middle band that goes to step-up verification or review, sized to the team's capacity.

## The adversary

Fraudsters probe the system and adapt within days. Expect concept drift: monitor feature and score distributions daily, retrain often, keep rules quick to update, and avoid leaking your decision logic through error messages.

## Evaluation

- **Offline**: precision at the review capacity, recall at a fixed false-positive rate, money saved, on time-based splits with matured labels.
- **Online**: fraud losses, false-decline rate, customer complaints, review-queue load, latency.

:::exercise
id: fraud-cost-threshold
title: Choose a threshold by expected cost
--- prompt
Write `best_threshold(scores, labels, cost_fp, cost_fn)` that tries every distinct score as a threshold (predict fraud when `score >= threshold`), plus one threshold above the maximum score (flag nothing), computes the total cost `cost_fp × false positives + cost_fn × false negatives` for each, and returns `(threshold, cost)` with the lowest cost (on ties, the higher threshold).
--- starter
import numpy as np

def best_threshold(scores, labels, cost_fp, cost_fn):
    return 0.5, 0.0
--- solution
import numpy as np

def best_threshold(scores, labels, cost_fp, cost_fn):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    candidates = sorted(set(s.tolist()) | {float(s.max()) + 1.0}, reverse=True)
    best = None
    for t in candidates:
        pred = s >= t
        cost = cost_fp * np.sum(pred & ~y) + cost_fn * np.sum(~pred & y)
        if best is None or cost < best[1]:
            best = (float(t), float(cost))
    return best
--- tests
import numpy as np
scores = [0.95, 0.9, 0.7, 0.6, 0.4, 0.2, 0.1]
labels = [1, 1, 0, 1, 0, 0, 0]
t, c = best_threshold(scores, labels, cost_fp=1, cost_fn=10)
assert (t, c) == (0.6, 1.0), "With misses 10× costlier, flag down to 0.6: catch all frauds, one false alarm"
t2, c2 = best_threshold(scores, labels, cost_fp=10, cost_fn=1)
assert (t2, c2) == (0.9, 1.0), "With false alarms 10× costlier, flag only the top two"
t3, c3 = best_threshold([0.3, 0.2], [0, 0], cost_fp=5, cost_fn=5)
assert c3 == 0.0 and t3 > 0.3, "With no fraud at all, the best choice is to flag nothing"
assert best_threshold([0.9, 0.8, 0.7, 0.6, 0.5], [0, 0, 0, 1, 1], cost_fp=1, cost_fn=2) == (0.5, 3.0), "Three false alarms cost 3; flagging nothing misses two frauds and costs 4"
t4, c4 = best_threshold([0.8, 0.6], [0, 1], cost_fp=1, cost_fn=1)
assert t4 > 0.8 and c4 == 1.0, "Flagging nothing and flagging both cost 1 each: on a tie, take the higher threshold"
--- hint
Loop over the candidate thresholds from highest to lowest, compute false positives and false negatives with boolean masks, and keep the cheapest (strict `<` keeps the higher threshold on ties).
:::

:::quiz
Q: A missed fraud costs \$200 and a false decline costs \$10 in lost margin and goodwill. Above what fraud probability should you decline (ignoring review)?
= 10/210
E: Decline when 200p > 10(1 − p), i.e. p > 10/210 ≈ 0.048.

Q: Why combine rules with the ML model?
+ A rule can react to a new attack straight away
- Rules are always more accurate, because people who know the business write them
- ML models can't run in real time
E: Retraining takes time; a rule can stop a new attack today. The model generalises across many signals.

Q: Why do fraud systems keep a small random sample of transactions that would have been declined?
+ To observe true outcomes and correct the feedback loop created by declining
- To increase revenue
- Because the model is uncertain about every transaction
E: Declined transactions otherwise never get labels, which biases future training data.

Q: Which features most directly catch coordinated fraud rings? (Select all that apply.)
+ Graph features linking accounts, devices and cards
+ Velocity features across shared devices or IPs
- The transaction's currency alone
E: Rings reuse infrastructure, which shows up as links and bursts of activity.
:::
