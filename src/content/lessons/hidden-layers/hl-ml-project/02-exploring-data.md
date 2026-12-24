---
id: exploring-data
title: Exploring Data Before Modelling
summary: A practical exploratory data analysis (EDA) checklist. Types, missingness, distributions, the target, relationships and time; plus Simpson's paradox, ID-like columns and adversarial validation for spotting trouble early.
minutes: 20
xp: 80
tags: ml projects, eda, data quality, pandas
added: 0.5.0
---

Exploratory data analysis is detective work. The goal isn't pretty plots: it's finding out what the data really contains, what's wrong with it, and what that means for the model, *before* those problems are baked into one. An hour here routinely saves a week later.

## A checklist that works

**1. Shape and types.** How many rows and columns? Is each column the type you expect? Numbers stored as text, dates stored as strings and IDs stored as numbers are all common. `df.info()` and `df.dtypes` are the first commands to run.

**2. Missing values.** What fraction of each column is missing, and is the missingness itself informative? "Income missing" may correlate with the target. The missing-data lesson covers what to do about it.

**3. Single-column distributions.** For numbers: range, skew, outliers, impossible values (negative ages, prices of 0, dates in 1900). For categories: how many levels, how rare the rarest ones are, and spelling variants ("UK", "U.K.", "United Kingdom").

**4. The target.** How is it distributed? How imbalanced is it? Does its rate drift over time? A target whose base rate jumped last March tells you something changed in the world or in the logging.

**5. Relationships.** How does the target vary with each feature? Plot the target rate by category, or by binned numeric features. Check correlations between features too, since near-duplicates will matter for interpretation.

**6. Time.** If rows have timestamps, plot volumes and key rates over time. Gaps, spikes and sudden level shifts are usually pipeline or business events you need to understand.

**7. Duplicates and identifiers.** Exact duplicate rows, the same entity appearing many times, and columns that are unique for every row (IDs). An ID column should never be a feature.

**8. Ask the people who made the data.** Every oddity on the list above is a question for whoever owns the data. Write the answers down.

:::widget python-sandbox
{"example": "pandas"}
:::

## Simpson's paradox: when aggregates lie

A trend in the combined data can reverse inside every group. A classic medical example: treatment A had a higher success rate than treatment B for small kidney stones *and* for large ones, yet B looked better overall, because B was used mostly on the easier small stones. The overall comparison mixed the treatment effect with case difficulty.

Whenever you compare rates across groups, ask whether some third variable (segment, region, time, difficulty) differs between them, and look at the comparison within each level of it.

## Leakage smells

EDA is your first leakage detector. Be suspicious of:

- a single feature that predicts the target almost perfectly;
- features whose values are only filled in *after* the outcome (a "cancellation reason" field in a churn dataset);
- anything derived from the target or from future data;
- IDs or timestamps that encode how the dataset was assembled.

## Do train and test look alike?

If the data the model will meet in production differs from the training data, offline metrics mislead. A neat check is **adversarial validation**: label training rows 0 and test (or recent production) rows 1, then train a classifier to tell them apart. An AUC near 0.5 means the two sets are indistinguishable. An AUC near 1 means they differ, and the most important features show you *how*: often a time trend or a pipeline change.

:::callout tip Keep an EDA log
Write down every finding and decision as you go: "dropped 312 duplicate orders", "price in pence before 2025, in pounds after". This log becomes your data documentation and saves the next person, possibly you, from rediscovering it.
:::

:::exercise
id: proj-eda-summary
title: A one-call data audit
--- prompt
Write `audit(df)` that returns a pandas DataFrame with **one row per column of `df`** (the index is the column name) and these columns:

- `"dtype"`: the column's dtype as a string;
- `"missing"`: the fraction of values that are missing;
- `"unique"`: the number of distinct non-missing values;
- `"constant"`: `True` if the column has at most one distinct non-missing value;
- `"id_like"`: `True` if every row has a different non-missing value (as many distinct values as rows).
--- starter
import pandas as pd

def audit(df):
    return pd.DataFrame()
--- solution
import pandas as pd

def audit(df):
    rows = {}
    n = len(df)
    for col in df.columns:
        s = df[col]
        nunique = int(s.nunique(dropna=True))
        rows[col] = {
            "dtype": str(s.dtype),
            "missing": float(s.isna().mean()),
            "unique": nunique,
            "constant": nunique <= 1,
            "id_like": n > 0 and nunique == n,
        }
    return pd.DataFrame.from_dict(rows, orient="index")
--- tests
import numpy as np
import pandas as pd
df = pd.DataFrame({
    "customer_id": [101, 102, 103, 104],
    "plan": ["pro", "free", "free", None],
    "country": ["UK", "UK", "UK", "UK"],
    "spend": [9.5, 0.0, np.nan, 3.2],
})
a = audit(df)
assert list(a.index) == ["customer_id", "plan", "country", "spend"], "One row per column, indexed by column name"
assert a.loc["plan", "missing"] == 0.25 and a.loc["spend", "missing"] == 0.25, "One of four values is missing in plan and spend"
assert a.loc["plan", "unique"] == 2, "plan has two distinct non-missing values"
assert bool(a.loc["country", "constant"]) and not bool(a.loc["plan", "constant"]), "country never changes"
assert bool(a.loc["customer_id", "id_like"]) and not bool(a.loc["spend", "id_like"]), "customer_id is unique on every row; spend has a missing value"
assert a.loc["spend", "dtype"] == "float64", "Report the dtype as a string"
--- hint
For each column `s = df[col]`: `s.isna().mean()` is the missing fraction and `s.nunique(dropna=True)` the distinct count. Build a dictionary of dictionaries and use `pd.DataFrame.from_dict(rows, orient="index")`.
:::

:::quiz
Q: Treatment A beats B within every patient group, but B looks better overall. What is this called?
+ Simpson's paradox
- Overfitting
- Regression to the mean
- Data leakage
E: The groups differ in composition (here, case difficulty), which reverses the aggregate comparison.

Q: A column has a different value on every row. What is it most likely to be, and what should you do?
+ An identifier; exclude it from the features
- The most predictive feature; keep it
- A constant; drop it
- A categorical feature; one-hot encode it
E: Unique-per-row columns are usually IDs, which can't generalise and may leak how the data was assembled.

Q: A classifier trained to tell training rows from recent production rows reaches AUC 0.95. What does that suggest?
+ Production data differs from training data
- The model is excellent, and ready for production
- The data has no missing values or duplicated rows
- Nothing: AUC isn't meaningful for this purpose
E: That's adversarial validation: high AUC means the two sets are easy to tell apart. Its top features show what changed.

Q: A single feature predicts the target with 99.8% accuracy in your EDA. What's your first reaction?
+ Suspect leakage, and find out when it's recorded
- Ship the model, since nothing else could add much to such a strong feature
- Remove all the other features
- Collect more data
E: Near-perfect single predictors are usually filled in after the outcome, or derived from it.
:::
