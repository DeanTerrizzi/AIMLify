---
id: objectives-requirements
title: Objectives and Requirements
summary: Turn a business goal into something a model can optimise. Business, product and model metrics, proxies and guardrails, decoupling several objectives, framing choices, and writing requirements as service-level objectives with an error budget.
minutes: 22
xp: 85
tags: production, metrics, requirements, slo, error budget
added: 0.5.0
---

Few ML projects fail because the model is weak. Many fail because they optimise the wrong thing, or the right thing under the wrong constraints. This lesson is about deciding what "good" means before you train anything.

## From business goal to model metric

Every useful model sits under a ladder of metrics:

| Level | Examples | Speed of feedback |
|---|---|---|
| **Business** | Revenue, retention, cost of fraud losses | Weeks to months |
| **Product** | Click-through, time to resolve a ticket, fraud caught per review hour | Days |
| **Model** | Log loss, recall at 95% precision, NDCG@10 | Minutes |

Each step down is easier to measure and faster to iterate on, but further from what the business cares about. The link between the levels is an assumption, so test it: when a better model metric doesn't move the product metric in an online experiment, the model metric is the wrong one.

## Proxies and guardrails

A model metric is almost always a **proxy**. Optimise a proxy hard enough and it drifts away from the goal: when a measure becomes a target, it stops being a good measure (Goodhart's law). Rewarding clicks breeds clickbait; rewarding watch time can promote outrage.

Two defences:

- **Guardrail metrics** must not get worse when you ship: complaints, unsubscribes, p99 latency, gaps in performance between user groups. A launch that improves the target but breaks a guardrail doesn't ship.
- **Long-term holdouts** keep a small group of users on the old system for months, to measure slow effects such as fatigue or trust.

## Several objectives at once

A hotel search should show places people will book *and* places they'll be glad they booked. You could train one model on a weighted sum of the two losses, $\alpha \mathcal{L}_{\text{booking}} + \beta \mathcal{L}_{\text{review}}$, but then every change to the trade-off means retraining.

The usual alternative is to **decouple the objectives**: train one model per objective and combine their scores when ranking,

$$\text{score} = \alpha\,\hat{b} + \beta\,\hat{r},$$

where $\hat{b}$ is the predicted chance of a booking and $\hat{r}$ the predicted review score. Now the trade-off is a configuration change you can test in an experiment, and each model can be retrained on its own schedule with its own labels.

## Framing the problem

The same goal can be framed in several ways, and framing decides what's easy later. Suppose you want to send each support ticket to the team that will solve it:

- As **multiclass classification** with one output per team, adding a team means changing the model's output layer and retraining.
- As **scoring pairs**, predicting whether *this team* would solve *this ticket*, a new team needs only its features, such as a description of what it handles. The model scores every team and you take the best.

Other framing choices: a regression on price or a classification into price bands; one multilabel model or several binary ones; ranking or classification. And before any of them: would a simple rule do? Always measure a heuristic baseline first.

## Requirements beyond accuracy

Write down what the system needs besides a good metric. Chip Huyen's *Designing Machine Learning Systems* sorts these needs under four headings:

- **Reliability**: it keeps giving correct answers, and fails safely. ML systems often fail *silently*, returning confident nonsense with no error, so monitoring is part of reliability.
- **Scalability**: in traffic, in data volume, and in the number of models the team maintains.
- **Maintainability**: others can understand, reproduce and change it.
- **Adaptability**: it can be updated quickly as data and goals shift.

Add the **constraints**: latency, cost per prediction, privacy and regulation, the need to explain decisions, and the hardware it must run on.

## Service-level objectives

Turn requirements into measurable **service-level objectives** (SLOs):

- A **service-level indicator** (SLI) is what you measure, such as the fraction of requests answered within 100 ms.
- The **SLO** is the target for it over a window, such as 99.5% over 30 days.

Use **percentiles**, not averages. A mean of 40 ms can hide a slow tail. The p99 is the latency that 1 request in 100 is slower than, and with fan-out the tail matters even more: a page that calls 20 services is slowed by whichever is slowest.

The **error budget** is what the SLO allows to go wrong: with a 99.5% target, 0.5% of requests may miss. The **burn rate** compares how fast you're using it with how fast you're allowed to:

$$\text{burn rate} = \frac{\text{observed bad fraction}}{1 - \text{target}}.$$

A burn rate of 1 uses exactly the budget over the window; 5 uses it five times too fast. Teams spend the budget on risky releases and experiments; when it runs out, they pause launches and fix reliability.

:::callout interview In design interviews
State the business goal, the product metric, the offline model metric and the guardrails before you draw any boxes. Then give latency and cost requirements as numbers, such as "p99 under 100 ms at 5,000 requests per second".
:::

:::exercise
id: prod-slo-budget
title: Percentiles and an error budget
--- prompt
Write two functions:

- `percentile(xs, q)`: the **nearest-rank** percentile. Sort `xs` and return the value at 1-based rank ⌈q · n / 100⌉, using rank 1 if that comes out as 0. Floating-point rounding can push q · n / 100 just above a whole number (try `99.9 * 1000 / 100`), so subtract a tiny amount, such as 1e-9, before rounding up.
- `slo_report(latencies_ms, threshold_ms, target)` for the SLO "a `target` fraction of requests finish within `threshold_ms`" (a request exactly at the threshold counts as good). Return a dict with:
  - `"good"`: the fraction of good requests;
  - `"bad"`: the number of bad requests;
  - `"budget"`: the number of bad requests allowed, (1 − target) · n;
  - `"budget_left"`: 1 − bad / budget (negative when overspent);
  - `"burn_rate"`: (bad / n) / (1 − target);
  - `"met"`: whether the burn rate is at most 1.
--- starter
def percentile(xs, q):
    return sum(xs) / len(xs)


def slo_report(latencies_ms, threshold_ms, target):
    return {}
--- solution
import math

def percentile(xs, q):
    s = sorted(xs)
    rank = max(1, math.ceil(q * len(s) / 100 - 1e-9))
    return s[rank - 1]


def slo_report(latencies_ms, threshold_ms, target):
    n = len(latencies_ms)
    bad = sum(1 for x in latencies_ms if x > threshold_ms)
    budget = (1 - target) * n
    burn = (bad / n) / (1 - target)
    return {
        "good": (n - bad) / n,
        "bad": bad,
        "budget": budget,
        "budget_left": 1 - bad / budget,
        "burn_rate": burn,
        "met": burn <= 1 + 1e-12,
    }
--- tests
xs = [5, 1, 4, 2, 30]
assert percentile(xs, 50) == 4, "The median by nearest rank is the 3rd of 5 sorted values, not the mean"
assert percentile(xs, 100) == 30
assert percentile(xs, 0) == 1, "Use rank 1 when q · n / 100 rounds up to 0"
assert percentile(xs, 20) == 1 and percentile(xs, 21) == 2
lat = list(range(1, 1001))
assert percentile(lat, 99) == 990
assert percentile(lat, 99.9) == 999, "Subtract a tiny amount before rounding up: 99.9 * 1000 / 100 is slightly more than 999"
r = slo_report(lat, 950, 0.99)
assert r["bad"] == 50, "Requests slower than the threshold are bad"
assert abs(r["good"] - 0.95) < 1e-12
assert abs(r["budget"] - 10) < 1e-9, "The budget is (1 − target) × n bad requests"
assert abs(r["budget_left"] + 4) < 1e-9, "50 bad requests against a budget of 10 leaves 1 − 5 = −4"
assert abs(r["burn_rate"] - 5) < 1e-9
assert not r["met"]
r2 = slo_report(lat, 996, 0.99)
assert r2["bad"] == 4 and abs(r2["budget_left"] - 0.6) < 1e-9 and abs(r2["burn_rate"] - 0.4) < 1e-9 and r2["met"]
assert slo_report([100, 100], 100, 0.5)["bad"] == 0, "A request exactly at the threshold is good"
--- hint
Sort first, then index with `rank - 1` because Python lists start at 0. For the report, count `x > threshold_ms` as bad; everything else follows from `bad`, `n` and `target`.
:::

:::quiz
Q: A ranking change raised click-through by 4%, and complaints about misleading headlines doubled. What went wrong?
+ The team optimised a proxy without a guardrail on quality
- The A/B test was too short
- Click-through is the wrong kind of metric for ranking
- Nothing: the target metric improved
E: Clicks are a proxy for value. A complaints guardrail would have blocked the launch.

Q: Why decouple objectives into separate models whose scores are combined at ranking time?
+ The trade-off can be changed without retraining
- It always gives higher accuracy, because each model can concentrate on one task
- It removes the need for labels
- It makes the model smaller
E: Each model is trained and retrained on its own; the weights that combine them are configuration.

Q: An SLO promises that 99.9% of requests succeed over 30 days. With 50 million requests in that period, how many failures does the error budget allow?
= 50000
E: (1 − 0.999) × 50,000,000 = 50,000.

Q: Over the first week of a 30-day window, 0.4% of requests miss a 99.8% SLO. What is the burn rate?
= 2 ~ 1%
E: 0.004 / 0.002 = 2: at this pace the month's budget runs out in about 15 days.

Q: Why predict "would this team solve this ticket?" for each team rather than classify over all the teams?
+ New teams can be scored without changing the model's outputs
- It needs fewer training examples
- Classification can't handle more than ten classes
- Scoring pairs never needs retraining
E: Pairwise scoring generalises to new candidates through their features.
:::
