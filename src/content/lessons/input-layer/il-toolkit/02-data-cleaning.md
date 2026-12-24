---
id: data-cleaning
title: Cleaning Real-World Data
summary: Duplicates, messy categories, outliers, broken timestamps and noisy labels, and why data quality beats model choice.
minutes: 18
xp: 70
tags: data cleaning, pandas, data quality
---

"Garbage in, garbage out" is the oldest rule in computing, and machine learning makes it worse: a model will faithfully learn whatever patterns your data contains, including the bugs. Improving data quality usually beats switching to a fancier model.

## Duplicates

Exact duplicates inflate some patterns and, worse, can land on both sides of a train/test split. The model then "predicts" test examples it memorised during training. Near-duplicates (the same image resized, the same text with different whitespace) cause the same problem in subtler ways. Deduplicate *before* splitting, and for text and images use normalisation or hashing to catch near-copies.

## Inconsistent categories

`"United States"`, `"USA"`, `"us "` and `"U.S."` are four categories to a model and one to a human. Normalise strings (trim, lowercase), then map known aliases to canonical values. Watch for rare categories too: a category seen twice in training gives the model almost nothing to learn from, so group rare values into `"other"`.

## Outliers

An outlier might be an error (a negative age, a price of \$0.01 on a \$500 item) or a real extreme (a whale customer). Look before you decide:

- **Errors**: fix or drop them, and track why they happen.
- **Real extremes**: keep them, but consider **clipping** (winsorising) at a high quantile, or log-transforming skewed variables like income and prices, so a few points don't dominate a squared-error loss.

## Timestamps

Time is a constant source of bugs: mixed timezones, daylight-saving jumps, dates parsed as month/day versus day/month, and events logged when they're *processed* rather than when they *happened*. Store times in UTC, parse with explicit formats, and be suspicious of spikes at midnight or on the first of the month, which often mark default values.

## Noisy labels

Labels come from people and processes, and both make mistakes. Some studies found that a few percent of the labels in popular benchmark test sets were wrong. With noisy labels:

- **Measure the noise**: have two annotators label a sample and compute their agreement.
- **Find suspicious examples**: training examples the model confidently disagrees with are often mislabelled.
- **Prefer clean evaluation data**: a noisy test set makes every model look worse and can scramble the ranking between models.

:::callout key Look at your data
The single highest-value habit in machine learning is opening the raw data and reading examples: rows, images, text. Plot distributions. Read twenty random examples per class. Most data problems are obvious the moment a person looks.
:::

:::exercise
id: clean-dataframe
title: Clean a messy table
--- prompt
Write `clean(df)` for a DataFrame with columns `country` (strings), `age` (numbers) and `spend` (numbers). Return a new DataFrame where:

1. `country` is stripped of surrounding whitespace and lowercased, and the aliases `"usa"`, `"us"` and `"u.s."` become `"united states"`;
2. rows with an `age` outside 0–120 (inclusive) are dropped;
3. `spend` is clipped to at most its 99th percentile, computed on the rows that remain after step 2;
4. exact duplicate rows are dropped, keeping the first;
5. the index is reset (0, 1, 2, …).
--- starter
import pandas as pd

def clean(df):
    return df.copy()
--- solution
import pandas as pd

ALIASES = {"usa": "united states", "us": "united states", "u.s.": "united states"}

def clean(df):
    out = df.copy()
    out["country"] = out["country"].str.strip().str.lower().replace(ALIASES)
    out = out[(out["age"] >= 0) & (out["age"] <= 120)]
    out["spend"] = out["spend"].clip(upper=out["spend"].quantile(0.99))
    out = out.drop_duplicates(keep="first")
    return out.reset_index(drop=True)
--- tests
import pandas as pd
import numpy as np
df = pd.DataFrame({
    "country": [" USA", "us", "United States ", "Canada", "canada", "U.S.", "Mexico", "Mexico"],
    "age": [34, 34, 51, 29, -3, 45, 200, 38],
    "spend": [10.0, 10.0, 12.0, 8.0, 5.0, 1000.0, 7.0, 9.0],
})
out = clean(df)
assert set(out["country"]) == {"united states", "canada", "mexico"}, "Normalise country names and map the aliases"
assert out["age"].between(0, 120).all(), "Ages outside 0–120 should be removed"
assert list(out.index) == list(range(len(out))), "Reset the index"
assert out["spend"].max() < 1000.0, "Clip extreme spend at the 99th percentile"
assert len(out) == 5, "After filtering ages (2 rows) and the duplicate USA row, 5 rows should remain"
assert df.loc[0, "country"] == " USA", "Don't modify the input DataFrame"
assert abs(out["spend"].max() - 950.6) < 1e-6, "The 99th percentile comes from the six rows left after the age filter, before duplicates are dropped"
assert list(out.columns) == ["country", "age", "spend"], "Keep the same columns, without the old index"
edges = pd.DataFrame({"country": ["Peru"] * 4, "age": [-1, 0, 120, 121], "spend": [1.0, 1.0, 1.0, 1.0]})
assert list(clean(edges)["age"]) == [0, 120], "Ages of exactly 0 and 120 are valid; -1 and 121 aren't"
--- hint
`.str.strip().str.lower()`, then `.replace(dict)`. Filter with a boolean mask, then `clip(upper=...quantile(0.99))`, `drop_duplicates()` and `reset_index(drop=True)`.
:::

:::quiz
Q: Why should you deduplicate before splitting into train and test sets?
+ A copy in both sets leaks test examples
- Duplicates make training slower, and cost more to store
- pandas cannot split data that contains duplicates
E: The model gets to "predict" test examples it has already memorised. Leaked duplicates inflate test scores and hide overfitting.

Q: A feature has a long right tail (incomes from 0 to 10 million). Which transformations are common? (Select all that apply.)
+ Log-transforming the values
+ Clipping at a high quantile
- Deleting every value above the mean
E: Logs and clipping tame extremes without throwing away the information in them.

Q: You see a large spike of events at exactly 00:00:00 on the first of each month. What is the most likely explanation?
- Users are most active at midnight, once the new month's quota starts
+ A placeholder is filled in for missing times
- It is a daylight-saving-time effect
E: Suspiciously round timestamps usually mean defaults or batch processing times, not real events.
:::
