---
id: pandas-data
title: pandas for Data Wrangling
summary: DataFrames, selecting and filtering, missing values, group-by and joins, the everyday tools for getting data ready to model.
minutes: 18
xp: 60
tags: pandas, data, python
---

Before any model trains, someone has to load the data, find the broken rows, join the tables and compute features. In Python that someone uses **pandas**. A `DataFrame` is a table: named columns, each holding one type, with a row index.

## Loading and looking

```python
import pandas as pd

df = pd.read_csv("users.csv")
df.shape          # (rows, columns)
df.head()         # first five rows
df.dtypes         # the type of each column
df.describe()     # count, mean, std, min, quartiles, max of numeric columns
df.isna().sum()   # missing values per column
```

Always look at the data before modelling it. Five minutes with `head`, `describe` and `isna` catches problems that would otherwise surface weeks later as a mysteriously bad model.

## Selecting and filtering

```python
df["age"]                          # one column (a Series)
df[["age", "plan"]]                # several columns (a DataFrame)
df[df["age"] >= 18]                # rows where the condition holds
df.loc[df["plan"] == "pro", "age"] # rows by condition, column by name
df.iloc[:10]                       # first ten rows by position
```

Conditions combine with `&` (and), `|` (or) and `~` (not), and each needs parentheses: `df[(df.age > 30) & (df.plan == "pro")]`.

## Missing values

Real data has holes. The three standard moves:

```python
df = df.dropna(subset=["label"])                            # drop rows with no label
df["income_missing"] = df["income"].isna()                  # keep "missing" as a feature
df["income"] = df["income"].fillna(df["income"].median())   # impute with the median
```

The second one matters more than it looks (and has to come before the third, which fills the gaps in): *why* a value is missing often carries signal. A missing income field on a loan application is not random.

:::callout warning Impute with training statistics only
If you fill missing values with the median of the *whole* dataset, information from the test set leaks into training. Compute the median on the training split and reuse it for validation, test and production. The Evaluating Models Honestly module returns to this.
:::

## Group-by: split, apply, combine

Group-by answers "per category" questions in one line:

```python
df.groupby("plan")["revenue"].mean()
df.groupby("plan").agg(users=("user_id", "nunique"),
                       avg_sessions=("sessions", "mean"),
                       churn_rate=("churned", "mean"))
```

Group-by is also how you build features: "average order value per user over the last 30 days" is a group-by over a filtered window.

## Joins

Data usually lives in several tables. `merge` joins them on keys:

```python
orders.merge(users, on="user_id", how="left")
```

After every join, check the row count. If a key repeats on both sides, a join silently multiplies rows, and duplicated examples inflate your metrics.

:::exercise
id: pd-group-means
title: Average by group, ignoring missing values
--- prompt
Write `avg_by_group(df, group_col, value_col)` that returns a pandas `Series` with the mean of `value_col` for each value of `group_col`, sorted from highest to lowest mean. Rows where `value_col` is missing must be ignored, and groups that have no non-missing values must not appear at all.
--- starter
import pandas as pd

def avg_by_group(df, group_col, value_col):
    # Return a Series: index = group, values = mean, highest first.
    return pd.Series(dtype=float)
--- solution
import pandas as pd

def avg_by_group(df, group_col, value_col):
    clean = df.dropna(subset=[value_col])
    return clean.groupby(group_col)[value_col].mean().sort_values(ascending=False)
--- tests
import pandas as pd
import numpy as np
df = pd.DataFrame({
    "plan": ["free", "pro", "free", "team", "pro", "ghost"],
    "revenue": [0.0, 30.0, 2.0, 120.0, np.nan, np.nan],
})
out = avg_by_group(df, "plan", "revenue")
assert isinstance(out, pd.Series), "Return a pandas Series"
assert list(out.index) == ["team", "pro", "free"], "Groups should be sorted by mean, highest first, with empty groups dropped"
assert np.allclose(out.values, [120.0, 30.0, 1.0]), "Means should ignore missing values"
df2 = pd.DataFrame({"plan": ["a", "a", "a", "b"], "revenue": [1.0, 2.0, 9.0, 3.0], "note": [None, "x", "y", "z"]})
assert np.allclose(avg_by_group(df2, "plan", "revenue").values, [4.0, 3.0]), "Only a missing revenue removes a row; a gap in another column doesn't matter"
--- hint
Drop rows with a missing value first (`dropna(subset=[value_col])`), then `groupby(...)[value_col].mean()` and `sort_values(ascending=False)`.
:::

:::quiz
Q: Which expression keeps rows where age is over 30 AND plan is "pro"?
+ df[(df.age > 30) & (df.plan == "pro")]
- df[df.age > 30 and df.plan == "pro"]
- df[(df.age > 30) | (df.plan == "pro")]
E: pandas needs the element-wise operator & with parentheses around each condition; Python's `and` raises an error on Series.

Q: You join `orders` (one row per order) to `users` on user_id, but user_id is duplicated in `users` because of a data bug. What happens?
- pandas raises an error
+ Order rows are silently duplicated
- The duplicate users are dropped automatically
E: A join pairs every match, so duplicated keys multiply rows. Check row counts after every join.

Q: Why should you impute missing values using statistics from the training split only?
+ Using the full dataset leaks information from the test set into training
- The training split always has fewer missing values
- pandas can only compute medians on small tables
E: Any statistic computed on test data and used in training is leakage, which makes your evaluation optimistic.
:::
