---
topic: causal
---

:::problem
id: causal-mde
title: The Smallest Lift You Can See
difficulty: 2
tags: a/b testing, power, minimum detectable effect
answer: 0.85
tolerance: 0.03
source: Rule of thumb
added: 0.5.0
--- prompt
A checkout test will run with 20,000 users in each arm. The baseline conversion rate is 10%. With 80% power and a two-sided 5% significance level, what is the smallest absolute lift you can reliably detect, in percentage points? Use $n \approx 16\,p(1-p)/\delta^2$ per arm and solve for $\delta$.
--- hint
Rearrange to $\delta = \sqrt{16\,p(1-p)/n}$.
--- solution
$\delta = \sqrt{16 \times 0.1 \times 0.9 / 20{,}000} = \sqrt{7.2 \times 10^{-5}} \approx 0.0085$, so about 0.85 percentage points. If the change you hope for is smaller, the test is underpowered: run it longer, use a more sensitive metric, or reduce variance with a pre-experiment covariate. Working out the minimum detectable effect before launch stops you from running tests that can't answer their question.
:::

:::problem
id: causal-cuped-users
title: What CUPED Is Worth in Users
difficulty: 2
tags: a/b testing, cuped, variance reduction
answer: 1/(1-0.7^2)
tolerance: 2%
source: AIMLify
added: 0.5.0
--- prompt
A test metric has a correlation of 0.7 with the same metric measured in the weeks before the experiment. Using that pre-period value as a CUPED covariate, how many times more users would you need **without** CUPED to get the same precision?
--- hint
CUPED multiplies the variance by $1 - \rho^2$, and the variance of a mean is inversely proportional to the sample size.
--- solution
The variance falls to $1 - 0.49 = 0.51$ of its original value, so without CUPED you need $1/0.51 \approx 1.96$ times as many users for the same standard error. A strong pre-period covariate nearly halves the length of a test. It only works because the covariate was measured before treatment, so it can't be affected by it.
:::

:::problem
id: causal-srm-statistic
title: Is This Split Broken?
difficulty: 2
tags: a/b testing, sample ratio mismatch, chi-square
answer: 8
tolerance: 0.01
source: AIMLify
added: 0.5.0
--- prompt
A test was designed as a 50/50 split. Control received 10,200 users and treatment 9,800. What is the chi-square statistic for the sample ratio, $\sum (O - E)^2 / E$?
--- hint
The expected count in each arm is half of 20,000.
--- solution
Each arm expects 10,000, so the statistic is $200^2/10{,}000 + 200^2/10{,}000 = 4 + 4 = 8$. With one degree of freedom, that's a p-value of about 0.005: strong evidence of a sample ratio mismatch. (Automatic alarms often use a stricter threshold, such as 0.001, to avoid false ones.) Don't analyse the results until you find the cause, which is usually a bug in assignment, a redirect that loses users in one arm, or bots filtered unevenly.
:::

:::problem
id: causal-peeking-fix
title: Watching a Test Every Day
difficulty: 2
tags: a/b testing, sequential testing, peeking
source: AIMLify
added: 0.5.0
--- prompt
Your product manager wants to check the test dashboard every day and stop as soon as the result is significant. What should you do?
--- choices
+ Use a sequential method, such as always-valid p-values or a group-sequential design with planned looks, which keeps the false positive rate at 5% however often you look
- Allow it: the p-value is valid at every look
- Use a stricter threshold of 0.04 for every look
- Check every day, but only stop if the result is significant two days in a row
--- hint
A fixed-sample p-value assumes you look once, at a sample size you chose in advance.
--- solution
Each look at a fixed-sample test is another chance for noise to cross the threshold, so stopping at the first significant look inflates the false positive rate far above 5%. Sequential methods are designed for continuous monitoring: they spend the error rate across looks, so you can stop early for a large effect without fooling yourself.
:::

:::problem
id: causal-novelty
title: The Effect That Faded
difficulty: 2
tags: a/b testing, novelty effect, long-term effects
source: AIMLify
added: 0.5.0
--- prompt
A redesigned home page lifts clicks by 8% in the first week of a test, 4% in the second and 1% in the third. What is the most likely explanation, and what should you look at?
--- choices
+ A novelty effect: returning users click on what's new and then settle down. Plot the effect by days since each user first saw the change, and look at new users separately
- The test is broken and should be restarted
- Users are getting bored of the old design in control
- The effect is growing, because the later weeks have more data
--- hint
Who has seen the old design before, and who hasn't?
--- solution
Users who know the old page notice the change and explore it, and that wears off. New users have no old habit to compare against, so their effect is closer to the long-run one. Running the test longer, or using holdout groups, estimates the lasting effect. The opposite pattern, a change effect that grows as users learn a new feature, also happens.
:::

:::problem
id: causal-marketplace-interference
title: Randomising Riders but Not Drivers
difficulty: 3
tags: interference, marketplaces, experiment design
source: AIMLify
added: 0.5.0
--- prompt
A ride-hailing company tests a new pricing algorithm by randomising riders: half see the new prices. Treated riders book more rides. Why might the measured effect be wrong, and what design helps?
--- choices
+ Both arms share the same drivers, so treated riders take rides that control riders would have had; randomising by city and time window (switchback tests) or by region avoids the interference
- The effect is right, because riders were randomised
- The sample is too small, so the test should run longer
- Riders should be randomised by their phone model instead
--- hint
The stable unit treatment value assumption says one unit's treatment doesn't affect another unit's outcome.
--- solution
In a two-sided marketplace, the arms compete for the same limited supply. If treatment makes riders book more, some of those rides are taken from control riders, so the difference between arms overstates what would happen if everyone got the new prices. Randomising at the level where the interference happens, such as whole cities in alternating time windows, gives an estimate closer to the effect of a full launch, at the cost of fewer independent units.
:::

:::problem
id: causal-notifications
title: Do Notifications Cause Retention?
difficulty: 1
tags: confounding, observational data
source: AIMLify
added: 0.5.0
--- prompt
Users who turn on notifications retain twice as well as users who don't. A team wants to force notifications on for everyone. What is the main problem with the reasoning?
--- choices
+ Engaged users are the ones who turn notifications on, so engagement drives both; the comparison says little about the effect of notifications themselves
- Retention can't be measured accurately
- Notifications can't affect retention
- Twice is too large an effect to be real
--- hint
Who chooses to turn on notifications?
--- solution
Turning notifications on is a choice, and the users who make it differ from those who don't. The cleanest answer is an experiment: prompt a random subset of users to enable notifications, and compare everyone offered the prompt with those not offered it. The intention-to-treat effect is likely to be much smaller than the raw comparison, and it's the number that matters for the decision.
:::

:::problem
id: causal-funded-founders
title: Funded Startups and Founder Skills
difficulty: 3
tags: collider bias, selection
source: AIMLify
added: 0.5.0
--- prompt
Among startups that raised venture funding, founders with strong technical skills tend to have weaker business skills. Investors fund companies whose founders are strong in at least one of the two. What explains the pattern?
--- choices
+ Selecting on funding, which both skills cause, creates a negative association between them even if they are unrelated among all founders
- Technical skill reduces business skill
- Business skill reduces technical skill
- Investors prefer founders who are weak in business
--- hint
Funding is a common effect of the two skills.
--- solution
Funding is a collider: technical skill → funded ← business skill. Among funded companies, a founder weak in one skill must be strong in the other to have been funded, so the skills look negatively related. This is selection bias, and it appears whenever data is filtered on an outcome of the variables being compared, such as studying only hired candidates, admitted students or approved loans.
:::

:::problem
id: causal-backdoor-set
title: What to Adjust For
difficulty: 3
tags: causal graphs, backdoor criterion
source: AIMLify
added: 0.5.0
--- prompt
In a causal graph, a user's prior activity $A$ affects both whether they receive a discount $D$ and whether they buy $Y$. The discount affects buying directly and through the number of items viewed $V$. Spending after the purchase $S$ is caused by $Y$. To estimate the total effect of $D$ on $Y$, which set of variables should you adjust for?
--- choices
+ $\{A\}$ only
- $\{A, V\}$
- $\{A, V, S\}$
- Nothing at all
--- hint
Block every backdoor path from $D$ to $Y$, and don't adjust for anything caused by $D$.
--- solution
The only backdoor path is $D \leftarrow A \rightarrow Y$, and adjusting for $A$ blocks it. $V$ is a mediator: adjusting for it removes the part of the effect that flows through viewing more items. $S$ is caused by the outcome, and conditioning on it biases the estimate. "Adjust for everything available" is a common and costly mistake.
:::

:::problem
id: causal-overlap
title: Propensity Scores Near Zero and One
difficulty: 3
tags: propensity scores, overlap, ipw
source: AIMLify
added: 0.5.0
--- prompt
You estimate propensity scores for a treatment that was given mostly to heavy users. Many treated users have propensities above 0.99 and many untreated users below 0.01. What does that mean for an inverse-probability-weighted estimate?
--- choices
+ Overlap is poor: some units get enormous weights, the estimate becomes very noisy and relies on extrapolation, so trim or restrict to the region of overlap and say so
- Nothing: weighting corrects for any imbalance
- The estimate is more precise than usual
- The propensity model must be wrong and should be replaced with a random forest
--- hint
What weight does an untreated unit with propensity 0.99 get?
--- solution
An untreated unit with propensity 0.99 gets weight $1/(1 - 0.99) = 100$, so a handful of units can dominate the estimate. Worse, if some kinds of users are almost never untreated, the data says almost nothing about what would happen to them without treatment. Trimming extreme propensities, or estimating the effect only for the population with overlap, gives an honest answer to a narrower question.
:::

:::problem
id: causal-ipw-by-hand
title: Inverse Probability Weighting by Hand
difficulty: 3
tags: ipw, horvitz-thompson, average treatment effect
answer: 0.625
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
Four users have treatment $t$, outcome $y$ and propensity $e$: $(1, 10, 0.8)$, $(1, 6, 0.4)$, $(0, 4, 0.8)$ and $(0, 3, 0.4)$. Compute the Horvitz–Thompson estimate of the average treatment effect, $\frac{1}{n}\sum_i \left[\frac{t_i y_i}{e_i} - \frac{(1-t_i) y_i}{1 - e_i}\right]$.
--- hint
The untreated users are weighted by $1/(1 - e)$: 5 and $1/0.6$.
--- solution
$\frac{1}{4}\left[\frac{10}{0.8} + \frac{6}{0.4} - \frac{4}{0.2} - \frac{3}{0.6}\right] = \frac{1}{4}[12.5 + 15 - 20 - 5] = 0.625$. The untreated user with propensity 0.8 gets a weight of 5, because users like them are rarely untreated, so each one stands in for several. In practice, the normalised (Hájek) version, which divides by the sum of the weights in each arm, is usually less noisy.
:::

:::problem
id: causal-did-by-hand
title: Difference-in-Differences by Hand
difficulty: 1
tags: difference-in-differences, policy evaluation
answer: 15
tolerance: 0.01
source: AIMLify
added: 0.5.0
--- prompt
A delivery app launched a loyalty programme in one city. Weekly orders there went from 100 (thousand) before the launch to 130 after. In a similar city without the programme, orders went from 80 to 95 over the same period. What is the difference-in-differences estimate of the programme's effect, in thousands of weekly orders?
--- hint
Subtract the control city's change from the treated city's change.
--- solution
$(130 - 100) - (95 - 80) = 30 - 15 = 15$ thousand weekly orders. The control city's change estimates what would have happened in the treated city without the programme, which is only valid under parallel trends. Check that the two cities moved together in the months before the launch, and use several control cities if you can.
:::

:::problem
id: causal-encouragement
title: The Effect of Actually Using It
difficulty: 3
tags: instrumental variables, encouragement design, late
answer: 10
tolerance: 0.01
source: AIMLify
added: 0.5.0
--- prompt
You can't force people to use a budgeting tool, so you randomly send half of the users an encouragement email. 60% of encouraged users try the tool, against 20% of the others. Average savings are 50 in the encouraged group and 46 in the other. Assuming the email affects savings only through the tool, what is the effect of using the tool for the users the email persuaded?
--- hint
Divide the effect of the email on savings by its effect on tool use (the Wald estimator).
--- solution
$(50 - 46) / (0.6 - 0.2) = 4 / 0.4 = 10$. The email raised savings by 4 on average, but it only changed tool use for 40% of users, so the effect per persuaded user is 10. That's the local average treatment effect: it applies to the compliers, the users who use the tool only if encouraged, and may differ for those who'd use it anyway.
:::

:::problem
id: causal-rdd
title: Just Above and Just Below the Line
difficulty: 2
tags: regression discontinuity
source: AIMLify
added: 0.5.0
--- prompt
Customers who spend at least 500 in a year get gold status. You want to know whether gold status makes customers spend more the next year. What does a regression discontinuity design compare, and what can break it?
--- choices
+ Customers just above 500 with those just below, who should be alike apart from status; it breaks if customers can deliberately push themselves over the line
- All gold customers with all other customers
- Customers before and after they reached gold status
- Gold customers with a random sample of the population
--- hint
What makes a customer who spent 501 comparable with one who spent 499?
--- solution
Near the threshold, which side a customer lands on is almost luck, so the jump in next year's spending at 500 estimates the effect of status for customers near 500. If customers know about the threshold and make a last purchase to get over it, those just above differ from those just below, which shows up as a pile of customers just above the line. Check the density of the running variable around the cutoff.
:::

:::problem
id: causal-synthetic-control
title: One Treated Country
difficulty: 3
tags: synthetic control, observational causal inference
source: AIMLify
added: 0.5.0
--- prompt
A streaming service raised prices in one country only. There is no similar single country to compare with. Which method fits best?
--- choices
+ A synthetic control: a weighted combination of untreated countries chosen to match the treated country's outcome before the change, used as its counterfactual afterwards
- Compare the country with the global average
- Compare the country before and after the change, with no control
- Run an A/B test on past data
- Use propensity score matching across countries
--- hint
You need a comparison that tracks the treated country closely before the change.
--- solution
No single country is a good match, but a blend of several can follow the treated country's subscriptions closely over the months before the change. The gap after the change is the estimated effect. Check the fit before the change, and run placebo tests that pretend each control country was treated: if many placebos show gaps as large as the real one, the result is noise.
:::

:::problem
id: causal-uplift-targeting
title: Who Should Get the Coupon?
difficulty: 2
tags: uplift modelling, heterogeneous treatment effects
source: AIMLify
added: 0.5.0
--- prompt
A team sends coupons to the customers its model rates most likely to buy. Why is that a poor targeting rule, and what should the model predict instead?
--- choices
+ Many of those customers would buy anyway, so the coupon is wasted on them; predict the uplift, the difference in buying probability with and without the coupon
- The model should predict the least likely buyers instead
- Coupons should go to random customers
- The model should predict how much each customer spends
--- hint
The coupon's value is in the purchases it causes, not in the purchases that happen.
--- solution
Targeting by purchase probability picks out loyal customers who'd buy without a coupon. Uplift models, such as T-learners or causal forests trained on randomised data, estimate the effect of the coupon for each customer, and the best targets are those with the largest positive effect. Some customers even respond negatively to contact, and they should be left alone.
:::

:::problem
id: causal-subgroups
title: The Subgroup That Worked
difficulty: 2
tags: multiple comparisons, heterogeneous effects, forking paths
source: AIMLify
added: 0.5.0
--- prompt
A test shows no overall effect. An analyst then splits the results by 20 segments (country, device, plan and so on) and finds that the treatment significantly helps Android users in Brazil, with $p = 0.03$. What should you conclude?
--- choices
+ Very little: with 20 segments, about one is expected to reach $p < 0.05$ by chance. Treat it as a hypothesis and test it in a new experiment
- The feature should launch for Android users in Brazil
- The overall result was wrong
- The test should be rerun for all other segments
--- hint
How many false positives would you expect from 20 tests at 5%?
--- solution
Twenty tests at the 5% level produce one significant result on average even when nothing is going on. Without a reason given in advance, a lone significant subgroup is most likely noise. Correct for multiple comparisons, or better, plan the segments you care about before the test, and confirm surprising subgroups in a fresh experiment.
:::

:::problem
id: causal-design-marketplace-ranking
title: Testing a New Search Ranker in a Marketplace
difficulty: 4
tags: experiment design, interference, marketplaces
source: Design case
added: 0.5.0
--- prompt
You work at an online marketplace for second-hand goods. A new search ranking model promises more sales. Design the experiment to decide whether to launch it. Cover the unit of randomisation, the metrics (primary, secondary and guardrails), how interference between buyers and sellers could bias the result, how long to run it, and how you'll decide.
--- hint
Buyers in both arms compete for the same listings, and sellers in both arms are seen by the same buyers.
--- hint
Think about what would happen to sellers' visibility if the new ranker favoured some kinds of listings.
--- solution
**Unit.** Randomising buyers is simplest, with enough units for power, but both arms buy from the same limited stock: if the new ranker steers treated buyers to the best listings, control buyers find fewer of them, and the test overstates the gain. Check for this with a second design, such as randomising by region or category, or a switchback by time, where both buyers and sellers are in the same arm.

**Metrics.** Primary: completed purchases (or gross merchandise value) per buyer. Secondary: searches with a click, time to purchase, the share of listings that sell. Guardrails: returns and complaints, seller-side health such as the share of sellers who make any sale (a ranker that concentrates sales on top sellers can harm the marketplace long term), latency.

**Power and duration.** Work out the minimum detectable effect from the baseline variance; use CUPED with pre-period purchases. Run whole weeks, at least two, to cover weekly patterns, and decide the duration in advance or use a sequential method.

**Checks.** Sample ratio mismatch, an A/A test of the pipeline, novelty effects by days since exposure.

**Decision.** Launch if the primary metric improves by at least the minimum effect worth the cost, guardrails don't degrade beyond agreed limits, and the region-level check agrees in direction. Keep a small holdout after launch to measure the long-run effect.
:::

:::problem
id: causal-design-no-experiment
title: Measuring a Launch That Had No Test
difficulty: 4
tags: observational causal inference, difference-in-differences, interrupted time series
source: Design case
added: 0.5.0
--- prompt
A feature that suggests recipes was rolled out to all users of a cooking app three months ago, without an experiment. Leadership asks whether it increased weekly active users. Describe how you'd estimate its effect from the data you have, which assumptions each method needs, and how you'd present the uncertainty.
--- hint
Was the rollout really simultaneous everywhere? Staggered rollouts by country or app version are natural experiments.
--- hint
Some users never saw the feature, for example because their app version was too old.
--- solution
**Look for variation in exposure.** If the rollout was staggered by country or by app version, a difference-in-differences design compares groups that got the feature earlier with those that got it later, assuming parallel trends; plot the pre-launch trends to check. Users stuck on old app versions are tempting controls, but they differ (older phones, less engaged), so compare their pre-launch trends too.

**If everyone got it at once.** An interrupted time series models the weekly-active trend and seasonality before the launch and compares the forecast with what happened. It assumes nothing else changed at the same time, so list concurrent changes (marketing pushes, holidays, other launches). A synthetic control built from similar apps or markets, if any are available, is stronger.

**Usage-based comparisons.** Comparing users who used the feature with those who didn't is badly confounded by engagement. Don't present it as an effect.

**Uncertainty.** Report ranges from several methods, placebo tests (pretend the launch happened at an earlier date and check that no effect appears), and sensitivity to the choice of controls. Be clear that these are weaker than an experiment, and recommend a holdout for future launches.
:::

:::problem
id: causal-code-ipw
title: Normalised Inverse Probability Weighting
difficulty: 3
tags: ipw, propensity scores, numpy
source: AIMLify
added: 0.5.0
--- prompt
Write `ipw_ate(y, t, e)`, the normalised (Hájek) inverse-probability-weighted estimate of the average treatment effect. `y` are outcomes, `t` treatment indicators (0 or 1) and `e` propensity scores, all NumPy arrays of the same length.

Weight each treated unit by $1/e$ and each untreated unit by $1/(1-e)$. Return the weighted mean outcome of the treated minus the weighted mean outcome of the untreated, where each weighted mean divides by the sum of its own weights.
--- starter
import numpy as np

def ipw_ate(y, t, e):
    # TODO: weight each arm and compare the weighted means
    return float(y[t == 1].mean() - y[t == 0].mean())
--- reference
import numpy as np

def ipw_ate(y, t, e):
    y, t, e = (np.asarray(a, dtype=float) for a in (y, t, e))
    w1 = t / e
    w0 = (1 - t) / (1 - e)
    return float((w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum())
--- tests
import numpy as np
y = np.array([10.0, 6.0, 4.0, 3.0])
t = np.array([1, 1, 0, 0])
e = np.array([0.8, 0.4, 0.8, 0.4])
expected = (10 / 0.8 + 6 / 0.4) / (1 / 0.8 + 1 / 0.4) - (4 / 0.2 + 3 / 0.6) / (1 / 0.2 + 1 / 0.6)
assert abs(ipw_ate(y, t, e) - expected) < 1e-9, "Normalise each arm by the sum of its own weights"
rng = np.random.default_rng(0)
x = rng.normal(size=20000)
prop = 1 / (1 + np.exp(-1.5 * x))
treat = (rng.random(20000) < prop).astype(int)
out = 2.0 * treat + 3.0 * x + rng.normal(size=20000)
naive = out[treat == 1].mean() - out[treat == 0].mean()
assert naive > 3, "Sanity check: the naive difference is badly confounded"
assert abs(ipw_ate(out, treat, prop) - 2.0) < 0.3, "With the true propensities, IPW should recover the effect of 2"
--- hint
Two sets of weights: `t / e` for the treated and `(1 - t) / (1 - e)` for the untreated. Units in the other arm get weight 0.
--- hint
Each arm's weighted mean is `(w * y).sum() / w.sum()`.
--- solution
Weighting by the inverse propensity builds a pseudo-population in which treatment is unrelated to the measured covariates: treated units that were unlikely to be treated count for more, because they stand in for many similar units that weren't. Dividing by the sum of the weights in each arm (the Hájek form) rather than by $n$ keeps the estimate in the range of the outcomes and usually lowers its variance. The naive difference here is more than twice the true effect, because units with high $x$ are both more likely to be treated and have higher outcomes.
:::

:::problem
id: causal-code-did
title: Difference-in-Differences from Raw Data
difficulty: 2
tags: difference-in-differences, numpy
source: AIMLify
added: 0.5.0
--- prompt
Write `did(y, treated, post)`. Each observation has an outcome `y`, a group flag `treated` (1 for the group that gets the policy) and a period flag `post` (1 after the policy starts). Return the difference-in-differences estimate: the change in the treated group's mean outcome from before to after, minus the change in the control group's mean.
--- starter
import numpy as np

def did(y, treated, post):
    # TODO
    y, treated, post = map(np.asarray, (y, treated, post))
    return float(y[(treated == 1) & (post == 1)].mean() - y[(treated == 1) & (post == 0)].mean())
--- reference
import numpy as np

def did(y, treated, post):
    y, treated, post = map(np.asarray, (y, treated, post))
    def m(g, p):
        return y[(treated == g) & (post == p)].mean()
    return float((m(1, 1) - m(1, 0)) - (m(0, 1) - m(0, 0)))
--- tests
import numpy as np
y = [100, 102, 130, 128, 80, 82, 95, 93]
treated = [1, 1, 1, 1, 0, 0, 0, 0]
post = [0, 0, 1, 1, 0, 0, 1, 1]
assert abs(did(y, treated, post) - 15.0) < 1e-9, "(129 - 101) - (94 - 81) = 15"
rng = np.random.default_rng(3)
n = 4000
g = rng.integers(0, 2, n)
p = rng.integers(0, 2, n)
out = 5 + 3 * g + 2 * p + 1.5 * g * p + rng.normal(size=n)
X = np.column_stack([np.ones(n), g, p, g * p])
coef = np.linalg.lstsq(X, out, rcond=None)[0]
assert abs(did(out, g, p) - coef[3]) < 1e-8, "It equals the interaction coefficient of a two-way regression"
assert abs(did(out, g, p) - 1.5) < 0.2
--- hint
You need four means: treated before, treated after, control before and control after.
--- solution
The control group's change estimates what would have happened to the treated group without the policy, so subtracting it removes trends shared by both groups. The same number is the coefficient on `treated × post` in a regression with both main effects, which is how it's usually computed when you want standard errors (clustered by group) or extra covariates. The key assumption, parallel trends, can't be tested after the policy starts, but trends before it can be checked.
:::

:::problem
id: causal-assist-srm
title: The Assistant's Sample Ratio Check
difficulty: 2
tags: sample ratio mismatch, chi-square, scipy, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for `srm_pvalue(n_a, n_b, share_a=0.5)`: the p-value of a chi-square test that arm A received the planned share `share_a` of the users, given the observed counts `n_a` and `n_b`.

The draft runs, but it's wrong in two ways. Find the bugs and fix them.
--- assistant
from scipy import stats

def srm_pvalue(n_a, n_b, share_a=0.5):
    total = n_a + n_b
    exp_a = n_a * share_a
    exp_b = n_b * (1 - share_a)
    chi2 = (n_a - exp_a) ** 2 / exp_a + (n_b - exp_b) ** 2 / exp_b
    return float(stats.chi2.sf(chi2, df=2))
--- reference
from scipy import stats

def srm_pvalue(n_a, n_b, share_a=0.5):
    total = n_a + n_b
    exp_a = total * share_a
    exp_b = total * (1 - share_a)
    chi2 = (n_a - exp_a) ** 2 / exp_a + (n_b - exp_b) ** 2 / exp_b
    return float(stats.chi2.sf(chi2, df=1))
--- tests
assert abs(srm_pvalue(5000, 5000) - 1.0) < 1e-12, "A perfect 50/50 split has p = 1"
assert abs(srm_pvalue(10200, 9800) - 0.004677734981047) < 1e-6, "Expected counts come from the total, and two arms give one degree of freedom"
assert abs(srm_pvalue(2000, 8000, share_a=0.2) - 1.0) < 1e-12, "An exact 20/80 split matches a 20/80 plan"
assert srm_pvalue(2100, 7900, share_a=0.2) < 0.02
--- hint
What should the expected count in arm A be if the plan was followed? It shouldn't depend on how many users arm A actually got.
--- hint
A goodness-of-fit test over $k$ categories has $k - 1$ degrees of freedom.
--- solution
Two bugs:

1. **Expected counts use the observed counts.** Under the plan, arm A expects `total * share_a` users. Multiplying `n_a` by the share compares each arm with half of itself, so even a perfect split looks wildly off.
2. **Wrong degrees of freedom.** Two arms whose counts must add up to the total give one degree of freedom, not two. With `df=2` the p-values are too large, so real mismatches get missed.

Sample ratio checks are cheap and catch serious bugs, so many teams run them automatically and block analysis when $p$ is below a strict threshold such as 0.001.
:::
