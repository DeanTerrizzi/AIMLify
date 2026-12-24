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
A window function keeps every row while aggregating over a window: partition by user, order by time, and the default frame accumulates from the first row to the current one (rows with exactly the same time share one total). For a leakage-safe feature that excludes the current purchase, use the frame `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`.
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
+ Missing not at random: add a feature that says income was missing
- Missing completely at random: drop those rows, which loses nothing but a little data
- Missing completely at random: fill with the mean and move on
- It isn't missing data
--- hint
Does the probability of being missing depend on the missing value itself?
--- solution
You can still impute a value, but the missingness itself carries information. When missingness depends on the unobserved value, dropping rows biases the data and mean imputation hides the signal. A missingness indicator lets the model learn from the pattern. Also check that the same missingness process holds at serving time.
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
assert list(out.columns) == ["user_id", "updated_at", "plan"], "Keep the same columns, without the old index"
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
Implement `add_prior_orders(df)`. The DataFrame has columns `user_id` and `ts` (timestamps), one row per order. Return a copy with a new column `prior_orders`: the number of that user's orders strictly **before** the current one (no user has two orders at the same time). The output rows should be in the same order as the input.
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

:::problem
id: data-case-dau-drop
title: Product Case: Daily Users Fell 8%
difficulty: 2
tags: product analytics, metrics, debugging
source: Design case
added: 0.5.0
--- prompt
You're the data scientist for a messaging app. This morning's dashboard shows daily active users (DAU) fell 8% yesterday compared with the same weekday last week. Your manager asks what happened. Walk through your investigation.
--- hint
Before explaining the drop, check whether it's real. What could make the number fall while user behaviour stayed the same?
--- hint
Break the drop down. If it all comes from one platform, country or app version, the cause is usually close by.
--- solution
Build a tree of hypotheses, and check the most likely and cheapest ones first.

**1. Is it real?** Data problems cause many "drops":
- a pipeline loaded only part of yesterday's data, or events are arriving late;
- a new app release broke the event that counts a user as active;
- the metric's definition changed, or a time-zone or date-boundary bug crept in;
- a clean-up removed bot or spam accounts, which lowers DAU for good reasons.

Cross-check against an independent source, such as server-side logins or the number of messages sent.

**2. Is it external?** A public holiday, a widespread outage (yours or a provider's), a competitor's launch, a major news event, or seasonality. Compare with the same date last year.

**3. Segment it.** Split by platform (iOS, Android, web), app version, country, new versus returning users, acquisition channel and device. A drop concentrated in one segment, say Android version 5.2 released yesterday, points straight at the cause.

**4. Walk the funnel.** App opens → successful logins → messages sent. Which step fell?

**5. Check internal changes.** Releases, experiments that started (check their assignments), marketing campaigns that ended, notification changes, login or security changes.

**6. Quantify and communicate.** Estimate how much of the drop each segment explains. Then report: what happened, your confidence, the evidence, the next steps, and an alert so it's caught faster next time.

Interviewers look for structure (data issue or real change? internal or external?), sensible priorities and a clear summary, not for a lucky guess.
:::

:::problem
id: data-case-conflicting-metrics
title: Product Case: More Clicks, Fewer Returning Users
difficulty: 3
tags: a/b testing, metrics, decision making
source: Design case
added: 0.5.0
--- prompt
A new home-page layout ran in a two-week A/B test with a million users in each group. Clicks per user rose 3% (highly significant), but 14-day retention fell by 0.4 percentage points ($p = 0.04$). The product manager wants to ship it. What do you recommend, and how do you decide?
--- hint
Before interpreting the results, check the experiment itself: assignment, logging, novelty.
--- hint
Which metric is closer to long-term value for the business: clicks, or users coming back?
--- solution
**1. Check the test is valid.**
- *Sample ratio:* are the groups the expected sizes? A mismatch means assignment or logging is broken.
- *Instrumentation:* does the new layout simply have more clickable elements, or log clicks differently? Then "more clicks" may mean nothing.
- *Novelty:* split the effect by week. Clicks often rise just because something is new.
- *Multiple testing:* if twenty metrics were tested, one with $p = 0.04$ could be chance. But if retention was a pre-registered guardrail, its drop counts.

**2. Interpret.** Clicks are a proxy; retention is much closer to long-term value. More clicks together with fewer returning users suggests the layout attracts clicks without satisfying people, or makes things harder to find, so people click around more.

**3. Dig deeper.** Split by new and existing users. Look at what happens *after* a click (time spent, conversions, quick bounces back), at how the retention effect moves over time, and at user feedback.

**4. Decide by rules set in advance.** Good teams agree before the test on one primary success metric and on guardrails that must not get worse. A retention guardrail that fails blocks the launch. Note also that a retention drop compounds: losing 0.4 points of users each cohort adds up over a year.

**5. Recommend.** Don't ship as it is. Investigate the cause, revise the design, and test again, possibly for longer and with a long-term holdout. If one segment clearly benefits without the retention loss, consider a targeted rollout, tested in its own right.

**6. Communicate.** Explain the trade-off in business terms (expected users lost against clicks gained), not in p-values.
:::

:::problem
id: data-case-marketplace
title: Product Case: Testing Prices in a Marketplace
difficulty: 4
tags: experiments, interference, switchback
source: Design case
added: 0.5.0
--- prompt
A ride-hailing company wants to test a new surge-pricing algorithm. If you randomly assign riders to control and treatment, they still compete for the same drivers. Why is that a problem, and how would you design the experiment instead?
--- hint
Standard A/B analysis assumes one user's treatment doesn't affect another user's outcome. Does that hold here?
--- hint
What could you randomise instead of riders, so that everyone competing for the same drivers gets the same treatment?
--- solution
**1. The problem: interference.** A/B tests assume that one unit's treatment doesn't change another unit's outcome. Here it does. If treatment prices attract more requests, treatment riders take drivers that control riders would have had, so control gets worse because of the treatment. The measured difference is biased, and often exaggerated. The results also won't hold when the policy runs for everyone.

**2. Better designs.**
- *Switchback experiments:* randomise time windows within each city (say 30–60 minutes). Everyone in a city during a window gets the same policy, and the window is the unit of analysis. Randomise within time-of-day strata, and drop the first minutes after each switch so the previous policy's effects (*carryover*) die out.
- *Geographic randomisation:* assign whole cities or regions. There are far fewer units, so power is low; use matched pairs of similar cities or synthetic-control methods.
- In both, everyone competing for the same drivers is in the same group.

**3. Metrics.** For both sides of the market: completed trips, the share of requests that become rides, rider waiting times, cancellations, driver earnings and hours online, revenue, and longer-term retention of riders and drivers.

**4. Analysis.** Analyse at the level you randomised (windows or regions), with standard errors that account for clustering. Use pre-period data to reduce variance (CUPED or regression adjustment). Do a power analysis, because the effective sample size is the number of windows or regions, not the number of riders.

**5. Pitfalls.** Carryover between windows, drivers learning and adapting to the new policy (short tests miss this), novelty, and effects that only show up when the whole market runs the policy.
:::

:::problem
id: data-case-feature-success
title: Product Case: Is the New Feature Working?
difficulty: 2
tags: metrics, causal inference, product analytics
source: Design case
added: 0.5.0
--- prompt
Your team is launching "saved searches" on a property-listings site: users can save a search and get alerts when matching homes appear. Before launch, the head of product asks how you'll know whether it's working. What metrics and analyses do you propose?
--- hint
People who save searches are probably keener buyers anyway. Why does that matter when you compare them with everyone else?
--- solution
**1. Purpose.** The feature should help serious buyers find a home faster, leading to more enquiries to estate agents (the business model) and to users coming back.

**2. A hierarchy of metrics.**
- *Primary:* enquiries per active searcher, attributed to alerts or not.
- *Adoption:* the share of searchers who save a search, alerts sent, alert open and click rates.
- *Engagement:* return visits started from alerts; time from saving a search to first enquiry.
- *Guardrails:* unsubscribes and spam complaints, notification fatigue (app uninstalls, notifications turned off), and total sessions, to check alerts don't simply replace visits that would have happened anyway.

**3. Measure the cause, not the correlation.** People who save searches are more motivated buyers, so comparing them with non-savers mostly measures motivation. Randomise instead: show the feature to a random half (an A/B test) and compare *all* users in each group (intention to treat). If you must launch to everyone, use an encouragement design: randomise prompts that promote the feature.

**4. Instrumentation first.** Before launch, define events for saving a search and for alerts sent, opened and clicked, plus enquiry attribution, with clear time windows.

**5. Analysis plan.** Pre-register the primary metric and the guardrails; run a power calculation to set the test's length; plan segments (buyers versus renters, app versus web); check for novelty effects.

**6. Afterwards.** Follow cohort retention over months, and run follow-up experiments on alert frequency and content.
:::
