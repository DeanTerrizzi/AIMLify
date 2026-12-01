---
topic: data
---

:::problem
id: data-left-join-rows
title: How Many Rows After the Join?
difficulty: 1
tags: sql, joins
answer: 600*2 + 400
tolerance: 0
source: AIMLify
--- prompt
A `users` table has 1,000 rows. In `orders`, 600 of those users have exactly 2 orders each and the other 400 have none. How many rows does `users LEFT JOIN orders ON users.id = orders.user_id` return?
--- hint
A left join keeps every user; users with several matches appear once per match.
--- solution
The 600 users with orders appear twice each (1,200 rows) and the 400 without orders appear once with NULLs (400 rows): 1,600 rows. Joins that unexpectedly multiply rows are a classic source of inflated counts and duplicated training examples, so check row counts after every join.
:::

:::problem
id: data-running-total
title: A Running Total in SQL
difficulty: 2
tags: sql, window functions
source: AIMLify
--- prompt
For each user's purchases, you want a column with that user's cumulative spend up to and including each purchase. Which SQL expression does this?
--- choices
+ `SUM(amount) OVER (PARTITION BY user_id ORDER BY purchased_at)`
- `SUM(amount) GROUP BY user_id`
- `COUNT(*) OVER ()`
- `MAX(amount) OVER (PARTITION BY purchased_at)`
--- hint
You need one output row per purchase, not one per user.
--- solution
A window function keeps every row while aggregating over a window: partition by user, order by time, and the default frame accumulates from the first row to the current one. For a leakage-safe feature that excludes the current purchase, use the frame `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`.
:::

:::problem
id: data-simpsons-paradox
title: Better Everywhere, Worse Overall
difficulty: 2
tags: statistics, simpson's paradox, experiments
source: Classic
--- prompt
A new model has a higher conversion rate than the old one on mobile **and** on desktop, yet a lower conversion rate overall. How is that possible?
--- choices
+ The new model's traffic is skewed towards the segment with a lower baseline conversion rate (Simpson's paradox)
- It's impossible; there must be a bug
- The overall rate is always the average of the two segment rates
- Mobile users don't count
--- hint
The overall rate is a weighted average, and the weights can differ between the two models.
--- solution
If the new model mostly served mobile users (who convert less) while the old model mostly served desktop users, the aggregate can reverse the within-segment comparison. Randomised assignment prevents this in A/B tests; in observational data, compare within segments or adjust for the confounder.
:::

:::problem
id: data-ab-sample-size
title: Sample Size for a Small Lift
difficulty: 2
tags: a/b testing, power
answer: 16*0.05*0.95/0.005^2
tolerance: 5%
source: Rule of thumb
--- prompt
Your conversion rate is 5% and you want to detect an absolute change of 0.5 percentage points with 80% power at a 5% significance level. Using $n \approx 16\,p(1 - p)/\delta^2$, how many users does each variant need?
--- hint
$p = 0.05$ and $\delta = 0.005$.
--- solution
$16 \times 0.05 \times 0.95 / 0.000025 = 30{,}400$ users per variant. If that would take months, consider a larger minimum detectable effect, a more sensitive metric or variance reduction such as CUPED.
:::

:::problem
id: data-srm
title: Sample Ratio Mismatch
difficulty: 3
tags: a/b testing, chi-squared, data quality
answer: 2*600^2/50000
tolerance: 0.5%
source: AIMLify
--- prompt
An A/B test was meant to split 100,000 users 50/50, but the groups ended up with 50,600 and 49,400 users. What is the chi-squared statistic $\sum (O - E)^2/E$ for the split? (With one degree of freedom, values above about 10.8 have $p < 0.001$.)
--- hint
Each group expected 50,000; each is off by 600.
--- solution
$\frac{600^2}{50{,}000} + \frac{600^2}{50{,}000} = 7.2 + 7.2 = 14.4$, so $p < 0.001$. That's a sample ratio mismatch: something in assignment or logging is broken (bot filtering, redirects or crashes affecting one variant), and the experiment's results can't be trusted until it's found.
:::

:::problem
id: data-missing-not-at-random
title: Why Is This Value Missing?
difficulty: 2
tags: data cleaning, missing data
source: AIMLify
--- prompt
In a loan dataset, income is blank more often for applicants with low incomes, who are less willing to report it. What kind of missingness is this, and what's a sensible treatment?
--- choices
+ Missing not at random: impute if needed, but also add a "was missing" indicator feature, because missingness itself carries information
- Missing completely at random: drop those rows
- Missing completely at random: fill with the mean and move on
- It isn't missing data
--- hint
Does the probability of being missing depend on the missing value itself?
--- solution
When missingness depends on the unobserved value, dropping rows biases the data and mean imputation hides the signal. A missingness indicator lets the model learn from the pattern. Also check that the same missingness process holds at serving time.
:::

:::problem
id: data-cuped
title: Variance Reduction with CUPED
difficulty: 3
tags: a/b testing, variance reduction
answer: 1 - 0.6^2
tolerance: 0.5%
source: Deng et al. (2013)
--- prompt
CUPED adjusts each user's experiment metric using the same metric measured before the experiment. If the pre-period and in-period metrics have correlation 0.6, the adjusted metric's variance is what fraction of the original?
--- hint
The optimal linear adjustment removes the explained share of variance, $\rho^2$.
--- solution
$1 - \rho^2 = 1 - 0.36 = 0.64$. Since the required sample size is proportional to the variance, the experiment needs about 36% fewer users for the same power, for free.
:::

:::problem
id: data-novelty-effect
title: The Lift That Faded
difficulty: 1
tags: a/b testing, novelty effect
source: Classic
--- prompt
A redesigned recommendation widget shows a 6% engagement lift in its first three days, shrinking to 1% by week three. What is the most likely explanation?
--- choices
+ A novelty effect: users explored the new design because it was new, and the effect faded
- The randomisation broke in week two
- The model improved over time
- Engagement metrics can't be measured over weeks
--- hint
How do people react to anything that looks different?
--- solution
New designs attract curiosity clicks that fade. Run experiments long enough to see the effect stabilise (covering full weekly cycles), and look at effects by days since first exposure. Change aversion is the opposite pattern: an initial dip that recovers.
:::

:::problem
id: data-dedupe-latest
title: Keep the Latest Record per User
difficulty: 2
tags: python, pandas, data cleaning
--- prompt
Implement `latest_per_user(df)`. The DataFrame has columns `user_id`, `updated_at` (timestamps) and `plan`. Return a DataFrame with exactly one row per user (the row with the latest `updated_at`), sorted by `user_id`, with a fresh 0-based index.
--- starter
import pandas as pd

def latest_per_user(df):
    return df.drop_duplicates("user_id").reset_index(drop=True)
--- reference
import pandas as pd

def latest_per_user(df):
    out = df.sort_values("updated_at").drop_duplicates("user_id", keep="last")
    return out.sort_values("user_id").reset_index(drop=True)
--- tests
import pandas as pd
df = pd.DataFrame({
    "user_id": [2, 1, 2, 1, 3],
    "updated_at": pd.to_datetime(["2026-01-05", "2026-01-01", "2026-02-01", "2026-03-01", "2026-01-10"]),
    "plan": ["basic", "basic", "pro", "team", "basic"],
})
out = latest_per_user(df)
assert list(out["user_id"]) == [1, 2, 3], "One row per user, sorted by user"
assert list(out["plan"]) == ["team", "pro", "basic"], "Keep each user's most recent record"
assert list(out.index) == [0, 1, 2], "Reset the index"
assert len(df) == 5, "Don't modify the input"
--- hint
Sort by `updated_at`, then `drop_duplicates("user_id", keep="last")`. Alternatively use `groupby("user_id")["updated_at"].idxmax()`.
--- solution
Sorting by time and keeping the last duplicate is a common pattern for change logs and slowly changing dimension tables. For training data, you usually want the record as of the prediction time, not the latest one, to avoid leakage.
:::

:::problem
id: data-prior-count
title: A Leakage-Safe Count Feature
difficulty: 2
tags: python, pandas, feature engineering, leakage
--- prompt
Implement `add_prior_orders(df)`. The DataFrame has columns `user_id` and `ts` (timestamps), one row per order. Return a copy with a new column `prior_orders`: the number of that user's orders strictly **before** the current one. The output rows should be in the same order as the input.
--- starter
import pandas as pd

def add_prior_orders(df):
    out = df.copy()
    out["prior_orders"] = out.groupby("user_id")["ts"].transform("count")
    return out
--- reference
import pandas as pd

def add_prior_orders(df):
    out = df.copy()
    order = out.sort_values(["user_id", "ts"]).index
    counts = out.loc[order].groupby("user_id").cumcount()
    out["prior_orders"] = counts.reindex(out.index)
    return out
--- tests
import pandas as pd
df = pd.DataFrame({
    "user_id": ["a", "b", "a", "a", "b"],
    "ts": pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-01", "2026-01-05", "2026-01-02"]),
})
out = add_prior_orders(df)
assert list(out["prior_orders"]) == [1, 0, 0, 2, 1], "Count only each user's earlier orders"
assert list(out["user_id"]) == list(df["user_id"]), "Keep the original row order"
assert "prior_orders" not in df.columns, "Return a copy"
--- hint
Sort by user and time, use `groupby("user_id").cumcount()` (which numbers rows 0, 1, 2, … within each group), then align the result back to the original index.
--- solution
A total count per user would include future orders, leaking information the model won't have at prediction time. `cumcount` on time-sorted data counts only the past. The same idea generalises to time-windowed aggregates, which is what feature stores compute.
:::
