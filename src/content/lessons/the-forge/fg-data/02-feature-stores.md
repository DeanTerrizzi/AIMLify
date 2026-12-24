---
id: feature-stores
title: Features, Feature Stores and Training–Serving Skew
summary: Engineering features that work in production, point-in-time correct training data, online and offline stores, and the skew that makes good offline models fail live.
minutes: 22
xp: 90
tags: features, feature store, training-serving skew
---

A feature that is easy to compute in a notebook can be impossible to compute in a 50-millisecond production request, or subtly different when you do. Many production failures come not from the model but from **features** that mean one thing at training time and something else at serving time.

## Kinds of features

- **Request-time features**: everything in the request itself (the transaction amount, the query text, the device).
- **Entity features**: properties of a user, item or merchant (account age, average order value over 30 days), looked up by ID.
- **Aggregates over windows**: counts and averages over recent periods ("purchases in the last hour").
- **Embeddings**: learned vector representations of users, items or text.

## Training–serving skew

The model learns a mapping from features to labels. If the features look different in production, that mapping no longer applies. Common causes:

- **Different code paths**: features computed in SQL for training and reimplemented in Java for serving, with subtly different logic (time zones, rounding, the handling of missing values).
- **Different data freshness**: training used values computed after the fact, but at serving time only stale values exist.
- **Leaky features**: training features that accidentally used information from after the prediction time.

Detect skew by logging the features actually used at serving time and comparing their distributions with training. Prevent it by computing features **once**, in one place, for both.

## Point-in-time correctness

Every training example has a timestamp: the moment a prediction would have been made. Each feature must be the value **as known at that moment**. Joining labels to a features table naively attaches the *latest* value, which includes the future. The correct operation is an **as-of join**: for each label, take the most recent feature value at or before its timestamp.

```python
train = pd.merge_asof(labels.sort_values("ts"), features.sort_values("ts"),
                      on="ts", by="user_id", direction="backward")
```

## Feature stores

A **feature store** packages these ideas into infrastructure:

- an **offline store** (warehouse tables) with full feature history, used to build point-in-time correct training sets;
- an **online store** (a low-latency key–value store) with the latest value per entity, used at serving time;
- shared **feature definitions**, so training and serving compute the same thing;
- discovery, documentation and reuse across teams.

Feast (open source), Tecton (bought by Databricks in 2025) and the feature stores built into cloud ML platforms are common examples. Small teams can get most of the benefit with disciplined shared code plus careful as-of joins.

:::callout interview Interview insight
In ML system design rounds, say explicitly which features are computed in batch versus in real time, where each is stored, how you'd guarantee point-in-time correctness for training, and how you'd detect training–serving skew. It's one of the clearest signals of production experience.
:::

:::exercise
id: data-asof-join
title: A point-in-time correct join
--- prompt
Write `point_in_time_join(labels, features)`. `labels` has columns `user_id`, `ts` and `label`; `features` has `user_id`, `ts` and `spend_30d`. Return a DataFrame with the labels' columns plus `spend_30d`: for each label row, the feature value from the most recent feature row for the same user with `features.ts <= labels.ts` (NaN if none). Use `pd.merge_asof`, and return the rows sorted by `ts` with a fresh index.
--- starter
import pandas as pd

def point_in_time_join(labels, features):
    latest = features.sort_values("ts").groupby("user_id").last().reset_index()[["user_id", "spend_30d"]]
    return labels.merge(latest, on="user_id", how="left")
--- solution
import pandas as pd

def point_in_time_join(labels, features):
    out = pd.merge_asof(
        labels.sort_values("ts"),
        features.sort_values("ts"),
        on="ts",
        by="user_id",
        direction="backward",
    )
    return out.reset_index(drop=True)
--- tests
import pandas as pd
import numpy as np
features = pd.DataFrame({
    "user_id": [1, 1, 1, 2],
    "ts": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01", "2026-02-15"]),
    "spend_30d": [10.0, 25.0, 90.0, 5.0],
})
labels = pd.DataFrame({
    "user_id": [1, 2, 1, 2],
    "ts": pd.to_datetime(["2026-02-10", "2026-02-01", "2026-03-01", "2026-03-20"]),
    "label": [0, 1, 1, 0],
})
out = point_in_time_join(labels, features)
assert list(out.columns) == ["user_id", "ts", "label", "spend_30d"], "Keep the label columns and add the feature"
assert out["ts"].is_monotonic_increasing and list(out.index) == [0, 1, 2, 3], "Sort by time with a fresh index"
by_key = {(r.user_id, str(r.ts.date())): r.spend_30d for r in out.itertuples()}
assert by_key[(1, "2026-02-10")] == 25.0, "On 10 Feb, user 1's latest known value is the 1 Feb one (25), not March's 90"
assert np.isnan(by_key[(2, "2026-02-01")]), "User 2 has no feature row before 1 Feb"
assert by_key[(1, "2026-03-01")] == 90.0, "A feature row with the same timestamp counts as known"
assert by_key[(2, "2026-03-20")] == 5.0, "User 2's latest value before 20 Mar"
--- hint
`pd.merge_asof(labels.sort_values("ts"), features.sort_values("ts"), on="ts", by="user_id", direction="backward")`, then reset the index.
:::

:::quiz
Q: A model scores 0.91 AUC offline and 0.74 in production with the same traffic. Which is a likely cause?
+ Features are computed differently in production
- The production servers are too slow to run the full model
- AUC can't be measured in production, only estimated
E: This is called training–serving skew. A large offline–online gap is a classic sign of skew or leakage.

Q: What does an as-of join attach to each training label?
+ The latest feature value known at the label's time
- The latest feature value in the table, which is the best estimate of the customer today
- The average of all feature values
E: That's point-in-time correctness: no information from the future.

Q: What are the two storage layers of a typical feature store?
+ An offline store and an online store
- A GPU store for training and a CPU store for serving
- A training store and a test store, kept strictly apart
E: Offline gives history for point-in-time joins; online gives millisecond lookups.

Q: What is the most robust way to prevent training–serving skew?
+ Compute each feature once, in code that both share
- Retrain the model more often, so that it adapts to the differences
- Use a bigger model
E: One definition means one behaviour, wherever it runs.
:::
