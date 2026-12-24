---
id: data-pipelines-quality
title: Data Pipelines, Labelling and Quality
summary: How training data flows from sources to models, batch versus streaming, validating data like code, labelling strategies, and dataset versioning.
minutes: 22
xp: 90
tags: data engineering, data quality, labelling, pipelines
---

In production ML, the model is a small box in a large diagram, and most of the arrows are data. Teams that ship reliable models invest in pipelines that are automated, validated and reproducible. When a model silently degrades, the cause is usually upstream data, not the architecture.

## Anatomy of a training pipeline

1. **Ingest** raw events and records: application logs, databases, third-party feeds.
2. **Clean and join** them into analysis-ready tables.
3. **Label**: from user behaviour (clicks, purchases, chargebacks), from human annotators, or from rules.
4. **Build features** and training examples, with point-in-time correctness.
5. **Split** into train, validation and test, the way the model will be used (by time, by user).
6. **Validate**, then **snapshot and version** the dataset.
7. **Train**, evaluate and register the model, recording exactly which data produced it.

Orchestrators (Airflow, Dagster, Prefect, Kubeflow and others) schedule these steps and track their dependencies. Warehouses and lakehouses store the data; frameworks such as Spark or a SQL engine do the heavy lifting.

## Batch and streaming

- **Batch** pipelines run on a schedule (hourly, daily). They're simpler, cheaper and fine for most training data and many features.
- **Streaming** pipelines (Kafka, Flink and similar) process events within seconds. They're needed when features must be fresh: fraud signals from the last five minutes, a session's recent clicks.

A common design computes most features in batch and only the time-critical ones in streaming.

## Validate data like you test code

Bad data rarely crashes a pipeline. It flows through and quietly corrupts the model. Add automated checks at each stage:

- **Schema**: expected columns and types.
- **Completeness**: null rates within bounds; row counts in line with history.
- **Validity**: values in allowed ranges and categories; unique keys really unique.
- **Distribution**: means, quantiles and category frequencies close to the last run (big jumps mean something changed upstream).
- **Freshness**: the newest timestamp is recent.

Fail the pipeline, or at least alert, before training on data that fails the checks. Libraries such as Great Expectations, pandera and TFDV implement these ideas.

## Labelling

Labels are often the most expensive part of a dataset:

- **Implicit labels** from behaviour are cheap and plentiful but noisy and biased. A click isn't satisfaction, and a chargeback arrives weeks late.
- **Human annotation** needs clear guidelines, examples of hard cases, **inter-annotator agreement** checks and adjudication of disagreements.
- **Active learning** sends the examples the model is most unsure about to annotators first, getting more value from each label.
- **Model-assisted labelling**: a model (often an LLM) pre-labels and humans correct, which is much faster, but audit it so its biases don't become your ground truth.

## Version everything

Snapshot every training set and record its lineage: sources, queries, code version. When a model regresses, "what changed in the data?" should be answerable in minutes. Tools like DVC, lakeFS or table formats with time travel (Delta Lake, Iceberg) help.

:::exercise
id: data-validate
title: Data validation checks
--- prompt
Write `validate(df, schema, max_null_frac=0.05)` that returns a list of problem strings (empty if the data is fine). `schema` maps each expected column to a dict with an optional `"min"` and `"max"`. Report, in this order for each schema column: a missing column as `"missing column: <name>"`; a null fraction above `max_null_frac` as `"too many nulls: <name>"`; any non-null value below `min` as `"below min: <name>"`; any above `max` as `"above max: <name>"`. Finally, report columns in `df` that aren't in the schema as `"unexpected column: <name>"`, in the DataFrame's column order.
--- starter
def validate(df, schema, max_null_frac=0.05):
    return []
--- solution
def validate(df, schema, max_null_frac=0.05):
    problems = []
    for col, rules in schema.items():
        if col not in df.columns:
            problems.append(f"missing column: {col}")
            continue
        s = df[col]
        if s.isna().mean() > max_null_frac:
            problems.append(f"too many nulls: {col}")
        vals = s.dropna()
        if "min" in rules and (vals < rules["min"]).any():
            problems.append(f"below min: {col}")
        if "max" in rules and (vals > rules["max"]).any():
            problems.append(f"above max: {col}")
    for col in df.columns:
        if col not in schema:
            problems.append(f"unexpected column: {col}")
    return problems
--- tests
import pandas as pd
import numpy as np
schema = {"age": {"min": 0, "max": 120}, "income": {"min": 0}, "country": {}}
good = pd.DataFrame({"age": [30, 41, 25], "income": [50.0, 0.0, 12.5], "country": ["us", "fr", "de"]})
assert validate(good, schema) == [], "Clean data has no problems"
bad = pd.DataFrame({"age": [30, -1, 200, np.nan], "income": [1.0, 2.0, 3.0, 4.0], "debug_flag": [0, 0, 1, 0]})
assert validate(bad, schema) == [
    "too many nulls: age", "below min: age", "above max: age",
    "missing column: country", "unexpected column: debug_flag",
], f"Got {validate(bad, schema)}"
edge = pd.DataFrame({"age": [0, 120] + [30.0] * 96 + [np.nan] * 2, "income": [1.0] * 100, "country": ["us"] * 100})
assert validate(edge, schema) == [], "2 missing values in 100 are below 5%, and values equal to the minimum or maximum are fine"
--- hint
Loop over the schema first (skipping the other checks for a missing column), using `isna().mean()` and comparisons on `dropna()` values; then loop over `df.columns` for unexpected ones.
:::

:::quiz
Q: A fraud model's features need data from the last five minutes. What kind of pipeline do those features need?
+ Streaming
- Weekly batch
- Manual export
E: Fresh, time-critical signals require streaming computation.

Q: Yesterday's training data had 1.2 million rows; today's has 300,000. What should the pipeline do?
+ Raise an alert before training
- Train as usual, since the data is still recent
- Duplicate rows to reach the usual count
E: A sudden drop in volume suggests an upstream problem. Volume and distribution checks catch upstream breakages before they reach the model.

Q: What does inter-annotator agreement tell you?
+ How consistently people label the same examples
- How fast annotators work, compared with the average for the whole team
- The model's accuracy
E: Low agreement means the task or guidelines are ambiguous, and the labels are noisy.

Q: Which are benefits of versioning training datasets? (Select all that apply.)
+ Reproducing a past model exactly
+ Diagnosing regressions by comparing data versions
+ Auditing which data a deployed model was trained on
- Making training faster
E: Versioning is about reproducibility and accountability, not speed.
:::
