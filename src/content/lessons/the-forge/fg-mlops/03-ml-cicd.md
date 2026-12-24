---
id: ml-cicd
title: CI/CD and Reliability for ML
summary: Automated tests for data, code and models, release gates on metrics and slices, feedback loops, and responsible-AI checks as part of the pipeline.
minutes: 20
xp: 90
tags: mlops, ci/cd, testing, reliability
---

Software teams ship safely by automating tests and releases. ML systems need the same discipline plus more, because there are three things that can break: the **code**, the **data** and the **model**. MLOps is the practice of automating all three.

## Three kinds of tests

**Code tests** run on every commit, like any software:

- unit tests for feature transformations and preprocessing (with edge cases such as empty strings, nulls and unicode);
- shape and type tests for model components;
- a smoke test that trains for a few steps and checks the loss falls (overfit a tiny batch).

**Data tests** run on every pipeline run: schema, null rates, ranges, volumes and distribution checks (the Data module covered these).

**Model tests** run before any release:

- **Performance gate**: metrics on a fixed evaluation set must not drop by more than a tolerance compared with the current production model.
- **Slice checks**: performance on important segments (new users, each country, each device type, protected groups) must not regress, even if the average improves.
- **Behavioural tests**: invariances (a name change shouldn't change a credit decision), directional expectations (a higher income shouldn't lower an approval score), and known hard cases.
- **Operational checks**: latency, memory and model size within budget.

## Release gates

Put the model tests in the pipeline as a **gate**: a model that fails doesn't ship, automatically. When it passes, it goes through shadow, canary and A/B stages. Record every decision with the model version and its evaluation report.

## Feedback loops

Deployed models change the data they'll later be trained on:

- a recommender only collects clicks on what it chose to show, so items it never shows never get the chance to prove themselves;
- a fraud model blocks transactions, so you never learn which blocked ones were legitimate;
- a predictive-policing model sends patrols where it predicts crime, which generates more recorded crime there.

Mitigations: keep a small share of **exploration** (random or uncertainty-driven choices), log the propensity (probability) of each action so you can correct for bias, and evaluate with counterfactual methods.

## Reliability and responsibility

- **Reproducibility**: any production model can be rebuilt from versioned code, data and config.
- **Fallbacks** for model or feature-store outages.
- **Documentation**: model cards describing the intended use, the data, the evaluation (including slices), limitations and owners.
- **Fairness and privacy** checks as automated tests, not one-off audits.
- **Incident response**: who gets paged when the model misbehaves, and how to roll back.

:::exercise
id: mlops-release-gate
title: A model release gate
--- prompt
Write `release_gate(candidate, production, max_drop=0.01, slice_max_drop=0.03)`. Both arguments are dicts with an `"overall"` score and a `"slices"` dict mapping slice names to scores (higher is better). Return a list of failure messages (empty means the candidate may ship): `"overall dropped"` if the candidate's overall score is more than `max_drop` below production's, and `"slice dropped: <name>"` for each slice (in sorted order of name) where the candidate is more than `slice_max_drop` below production. A slice missing from the candidate counts as `"slice missing: <name>"`.
--- starter
def release_gate(candidate, production, max_drop=0.01, slice_max_drop=0.03):
    return []
--- solution
def release_gate(candidate, production, max_drop=0.01, slice_max_drop=0.03):
    failures = []
    if candidate["overall"] < production["overall"] - max_drop:
        failures.append("overall dropped")
    for name in sorted(production["slices"]):
        if name not in candidate["slices"]:
            failures.append(f"slice missing: {name}")
        elif candidate["slices"][name] < production["slices"][name] - slice_max_drop:
            failures.append(f"slice dropped: {name}")
    return failures
--- tests
prod = {"overall": 0.90, "slices": {"new_users": 0.80, "mobile": 0.88, "us": 0.91}}
good = {"overall": 0.905, "slices": {"new_users": 0.79, "mobile": 0.90, "us": 0.92}}
assert release_gate(good, prod) == [], "Small changes within tolerance pass"
hidden = {"overall": 0.91, "slices": {"new_users": 0.70, "mobile": 0.89, "us": 0.95}}
assert release_gate(hidden, prod) == ["slice dropped: new_users"], "A better average can hide a regression on a slice"
bad = {"overall": 0.85, "slices": {"mobile": 0.80, "us": 0.91}}
assert release_gate(bad, prod) == ["overall dropped", "slice dropped: mobile", "slice missing: new_users"], f"Got {release_gate(bad, prod)}"
--- hint
Check the overall score first, then loop over `sorted(production["slices"])`, checking for a missing slice before comparing scores.
:::

:::quiz
Q: A new model improves overall accuracy by 1 point but loses 8 points on new users. What should the release gate do?
+ Block it, as new users matter too
- Ship it, because the average went up by a point
- Ship it to new users only, and watch the results
E: Averages hide regressions on important segments, which is why gates check slices.

Q: A fraud model blocks suspicious transactions, so you never learn whether blocked ones were legitimate. What is this an example of?
+ A feedback loop in the training data
- Data leakage, as the model has seen the answers before
- Overfitting
E: The model's own decisions shape which labels you get to observe.

Q: Which of these are behavioural tests for a credit model? (Select all that apply.)
+ Changing only the applicant's name doesn't change the decision
+ Increasing income doesn't lower the approval score
- Training loss decreases
+ Known edge cases produce the expected decisions
E: Behavioural tests check model logic, not optimisation progress.

Q: What does a model card document?
+ What the model is for, and its limits
- The model's weights, in a compressed format
- The type and number of GPUs used for training
E: It covers intended use, training data, evaluation (including slices), limitations and ownership. Model cards make a model's scope and risks clear to everyone who uses it.
:::
