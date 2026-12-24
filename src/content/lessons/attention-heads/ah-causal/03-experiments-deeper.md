---
id: experiments-deeper
title: Experiments in Depth
summary: Beyond the basic A/B test. Variance reduction with CUPED, checking the assignment with a sample ratio mismatch test, valid ways to monitor a running test, ratio metrics and the delta method, interference and the designs that handle it, triggered analyses, long-term effects, subgroups, and interleaving.
minutes: 28
xp: 110
tags: experimentation, ab-testing, cuped, sample-ratio-mismatch, interference
added: 0.5.0
---

Randomised experiments are the cleanest route to causal effects, and large technology companies each run thousands of them a year. The A/B testing lesson covered the basics: sample sizes, peeking and guardrail metrics. This lesson covers what experimentation teams actually wrestle with: getting more power from the same traffic, catching broken experiments, and running tests where the textbook assumptions fail.

## Variance reduction with CUPED

Most of the variance in a metric such as spend per user comes from differences that existed before the test: heavy users spend a lot in both groups, light users little. That variance has nothing to do with the treatment, but it widens every confidence interval.

**CUPED** (Controlled-experiment Using Pre-Experiment Data, from Microsoft, 2013) removes the predictable part. Take a covariate $X$ measured *before* the experiment, typically the same metric over the previous weeks, and analyse

$$Y_{\text{cv}} = Y - \theta\,(X - \bar{X}), \qquad \theta = \frac{\text{Cov}(X, Y)}{\text{Var}(X)}$$

instead of $Y$. With this choice of $\theta$, the variance becomes

$$\text{Var}(Y_{\text{cv}}) = (1 - \rho^2)\,\text{Var}(Y)$$

where $\rho$ is the correlation between $X$ and $Y$. A correlation of 0.7 halves the variance, so the test reaches the same power with half the users, or in half the time.

It stays unbiased because $X$ was measured before randomisation. The treatment can't have affected it, and randomisation makes its average the same in both groups, so subtracting $\theta(X - \bar{X})$ changes the two group means by the same amount on average. A covariate measured *after* the treatment started could absorb part of the effect, so never use one.

CUPED is a form of regression adjustment, and in a randomised experiment, adjusting for pre-treatment covariates is safe and almost always helps. Two practical notes: new users have no pre-period data, so give them the average value (or a separate indicator); and the covariate can be any pre-treatment prediction of $Y$, including the output of a machine learning model, an extension DoorDash called CUPAC.

## Is the experiment broken? Sample ratio mismatch

If you assign users 50/50 and end up with 50,000 in control and 51,000 in treatment, something is wrong. A **sample ratio mismatch (SRM)** test checks the observed counts against the planned split with a chi-squared goodness-of-fit test:

$$\chi^2 = \sum_{\text{groups}} \frac{(\text{observed} - \text{expected})^2}{\text{expected}}$$

with one degree of freedom for two groups. For 50,000 against 51,000, $\chi^2 \approx 9.9$ and $p \approx 0.002$: a split that lopsided would happen by chance about twice in a thousand experiments.

A mismatch means the two groups are no longer comparable, so the results can't be trusted, however good they look. Common causes:

- the treatment crashes or loads slowly for some users, who drop out of the logs;
- bots are filtered differently in each group;
- a redirect in one arm loses users;
- the code that decides who counts as "in the experiment" depends on the treatment.

Microsoft researchers found SRMs in around 6% of experiments on their platform. Run the check on every experiment, with a strict threshold such as $p < 0.001$, since it is applied so often.

Two more habits catch problems early. **Twyman's law** says that any figure that looks interesting or different is usually wrong: a surprisingly large win deserves an audit before a celebration. And **A/A tests**, which compare two identical groups, should come out significant about 5% of the time at the 5% level. If they show more, the platform's statistics are broken.

## Watching a test as it runs

Checking the p-value every day and stopping at the first $p < 0.05$ inflates the false-positive rate far above 5%. The basic lesson's fix was to fix the sample size in advance. Two families of methods allow looking early without the inflation:

- **Group sequential designs** plan a few interim analyses and *spend* the 5% error budget across them. O'Brien–Fleming boundaries demand overwhelming evidence early on and almost the usual threshold at the end, so stopping early is possible for huge effects at little cost to the final analysis.
- **Always-valid inference**, such as the mixture sequential probability ratio test (mSPRT), produces p-values that remain valid however often you look and whenever you stop. Several commercial platforms use it. The price is somewhat less power than a fixed-horizon test of the same size.

Using a Bayesian analysis as a stopping rule does not make the problem go away, if what you care about is the rate of false positives.

## Ratio metrics and the delta method

Click-through rate, total clicks divided by total page views, looks like a proportion, but the randomisation unit is the user, not the page view. Page views from the same user are correlated (some users click on everything), so treating each view as an independent trial underestimates the variance and produces false positives.

The rule is: **analyse at the level you randomised.** For a ratio of two per-user averages $\bar{Y}/\bar{X}$, the **delta method** approximates the variance from per-user quantities. With $R = \mu_Y / \mu_X$,

$$\text{Var}\big(\bar{Y}/\bar{X}\big) \approx \frac{\text{Var}(\bar{Y}) - 2R\,\text{Cov}(\bar{Y}, \bar{X}) + R^2\,\text{Var}(\bar{X})}{\mu_X^2}$$

A bootstrap that resamples whole users gives the same answer with more computation.

## When units interfere

Experiments rely on SUTVA: one user's treatment mustn't affect another user's outcome. Many products break it:

- **Marketplaces.** If treated buyers book more rooms, fewer rooms remain for control buyers. The treatment looks better than it would be if launched, because part of its "win" was taken from the control group.
- **Social networks.** A new messaging feature is worth more when your friends have it too.
- **Advertising.** Advertisers with fixed budgets spend them in whichever arm they reach first.

Designs that respect the interference:

- **Cluster randomisation** assigns whole groups, such as cities or clusters of friends in a social graph, to one arm. Interference stays inside clusters, at the cost of far fewer independent units and so less power.
- **Switchback experiments** switch an entire market between treatment and control over time, for example every hour, and compare the periods. Ride-hailing and delivery companies use them for pricing and dispatch algorithms. Effects that carry over from one period into the next need washout gaps or a model of the carryover.
- **Budget-split** designs for advertising give each advertiser's budget separately to each arm, so both arms compete on equal terms.

## Triggering and dilution

If a change only affects users who open a particular page, analysing everyone mixes those users with many who couldn't possibly respond, diluting the effect and wasting power. A **triggered** analysis includes only users who reached the point where the arms differ, in *both* groups, using the same rule. To report the effect on the whole population, multiply by the share of users who trigger: a 2% lift among the 10% of users who trigger is a 0.2% lift overall.

## Long-term effects

A two-week test measures two weeks of behaviour. Users react to the change itself (**novelty effects**), or take time to learn a new design (**primacy effects**), so short-term results can mislead in either direction. Google found that showing more ads raised revenue in short tests but gradually taught users to ignore and avoid ads, so the long-term effect was worse. Options include:

- **long-running holdouts**: keep a small share of users, such as 1–5%, without a set of launched features for months, and compare;
- **surrogate metrics**: short-term metrics that have been shown to predict a long-term outcome, combined into a surrogate index;
- **cohort analysis**: track how the effect changes as users gain exposure.

## Subgroups

Slicing results by country, device and user type is irresistible, and dangerous. With 20 subgroups, one will probably be "significant" at the 5% level by chance alone. Treat subgroup findings as hypotheses for a new experiment, correct for multiple comparisons (see the multiple testing lesson), or use the methods of the causal machine learning lesson, which estimate how effects vary in a principled way.

## Interleaving

For comparing two ranking models, **interleaving** is far more sensitive than an A/B test. Each user sees one list that mixes results from both rankers, for example by letting them take turns choosing items, and each click is credited to the ranker that contributed the item. Every user compares both rankers directly, which removes differences between users from the comparison. Netflix reported that interleaving reached the same conclusions as A/B tests with a small fraction of the users. The recommender evaluation lesson covers it in more detail. It answers "which ranking do users prefer?" rather than measuring business metrics, so it is used to screen candidates quickly before a full A/B test.

:::exercise
id: cuped-srm
title: CUPED and the sample ratio mismatch test
--- prompt
Write three functions:

- `cuped(y, x)`: return the CUPED-adjusted outcome `y - theta * (x - mean(x))`, with `theta = cov(x, y) / var(x)` (use the same `ddof` for both, for example `np.cov(x, y)[0, 1] / np.var(x, ddof=1)`).
- `cuped_effect(y, x, t)`: the difference in mean CUPED-adjusted outcome between the treated (`t == 1`) and control groups, with `theta` estimated on all users together.
- `srm_pvalue(n_a, n_b, share_a=0.5)`: the p-value of a chi-squared goodness-of-fit test of the counts `n_a` and `n_b` against the planned share `share_a` for group A. With one degree of freedom, the p-value of a statistic `chi2` is `math.erfc(math.sqrt(chi2 / 2))`.
--- starter
import math

import numpy as np


def cuped(y, x):
    return y - (x - np.mean(x))


def cuped_effect(y, x, t):
    return y[t == 1].mean() - y[t == 0].mean()


def srm_pvalue(n_a, n_b, share_a=0.5):
    return 1.0
--- solution
import math

import numpy as np


def cuped(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    theta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean())


def cuped_effect(y, x, t):
    adjusted = cuped(y, x)
    return adjusted[t == 1].mean() - adjusted[t == 0].mean()


def srm_pvalue(n_a, n_b, share_a=0.5):
    total = n_a + n_b
    expected_a = total * share_a
    expected_b = total * (1 - share_a)
    chi2 = (n_a - expected_a) ** 2 / expected_a + (n_b - expected_b) ** 2 / expected_b
    return math.erfc(math.sqrt(chi2 / 2))
--- tests
import numpy as np
from scipy.stats import chisquare

rng = np.random.default_rng(1)
n = 20000
x = rng.gamma(2.0, 10.0, n)
t = rng.integers(0, 2, n)
y = 0.8 * x + rng.normal(0, 8, n) + 1.0 * t

adjusted = np.asarray(cuped(y, x), dtype=float)
assert adjusted.shape == y.shape, f"Expected one adjusted value per user, got shape {adjusted.shape}"
assert abs(adjusted.mean() - y.mean()) < 1e-8, "CUPED subtracts a term centred on zero, so the mean outcome shouldn't change"
rho = np.corrcoef(x, y)[0, 1]
assert abs(adjusted.var() / y.var() - (1 - rho ** 2)) < 0.01, "Use theta = cov(x, y) / var(x): that choice minimises the variance, leaving a share 1 - rho² of it"

estimates, plain = [], []
for _ in range(200):
    xs = rng.gamma(2.0, 10.0, 2000)
    ts = rng.integers(0, 2, 2000)
    ys = 0.8 * xs + rng.normal(0, 8, 2000) + 1.0 * ts
    estimates.append(cuped_effect(ys, xs, ts))
    plain.append(ys[ts == 1].mean() - ys[ts == 0].mean())
assert abs(np.mean(estimates) - 1.0) < 0.1, f"CUPED should stay unbiased for the true effect of 1.0; the average estimate was {np.mean(estimates):.3f}"
assert np.std(estimates) < 0.7 * np.std(plain), "CUPED estimates should vary much less from experiment to experiment than the plain difference in means"

p = srm_pvalue(50000, 51000)
assert abs(p - chisquare([50000, 51000], [50500, 50500]).pvalue) < 1e-9, f"For 50,000 against 51,000, expected p = 0.00165, got {p}"
assert srm_pvalue(50000, 50100) > 0.5, "A difference of 100 users in 100,000 is well within chance"
p90 = srm_pvalue(90300, 9700, share_a=0.9)
assert abs(p90 - chisquare([90300, 9700], [90000, 10000]).pvalue) < 1e-9, "Use the planned share to compute the expected counts"
--- hint
`np.cov(x, y)[0, 1]` is the sample covariance and `np.var(x, ddof=1)` the matching sample variance. For the SRM test, the expected counts are `total * share_a` and `total * (1 - share_a)`.
:::

:::quiz
Q: The pre-experiment covariate has correlation 0.6 with the outcome. By what percentage does CUPED cut the variance?
= 36 ~ 0.5
E: The variance is multiplied by 1 − 0.6² = 0.64, a cut of 36%.

Q: Why must CUPED's covariate be measured before the experiment starts?
+ So that the treatment can't have affected it
- Because older data is more accurate
- So that it has a higher correlation with the outcome
- Because the chi-squared test requires data from an earlier period
E: Randomisation guarantees that pre-treatment covariates have the same distribution in both groups. A covariate measured later could absorb part of the effect and bias the result.

Q: You planned a 50/50 split and got 50,000 users in control and 51,000 in treatment. What should you do?
+ Distrust the results, and check the assignment
- Nothing: a 1% difference is too small to matter here
- Drop 1,000 random treatment users and analyse as usual
- Report the result with a footnote about the difference
E: A split this uneven has a probability of about 0.002 by chance. A sample ratio mismatch means the groups are no longer comparable, and no reweighting can fix an unknown cause.

Q: Why is treating every page view as an independent trial wrong when testing click-through rate with user-level randomisation?
+ Views from one user are correlated, so errors look too small
- Page views are too numerous to analyse, so they have to be sampled before testing
- Click-through rate can't be computed per user
- The delta method only works for page views
E: An underestimated variance multiplies the false positives. Analyse at the level you randomised: use the delta method on per-user totals, or bootstrap over users.

Q: Treated buyers in a marketplace test book more rooms, leaving fewer for control buyers. Which design handles this?
+ Randomising whole markets instead of buyers
- A larger sample of individual buyers, so that the effect averages out
- CUPED
- A stricter significance threshold, such as 0.001
E: The interference crosses individual units, so the units of randomisation must contain it. Switching markets between arms over time, called a switchback, also works.

Q: A change lifts conversion by 2% among the 10% of users who see the affected page. What is the overall lift, in percent?
= 0.2 ~ 0.01
E: Dilute the triggered effect by the trigger rate: 2% × 0.10 = 0.2%.
:::
