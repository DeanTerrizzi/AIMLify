---
id: experiments-ablations
title: Designing Experiments and Ablations
summary: Run experiments that convince sceptics. Clear hypotheses, strong baselines, ablations, seeds and variance, statistical tests, fair tuning budgets, and the habits that make results reproducible.
minutes: 22
xp: 100
tags: research, experiments, ablations, statistics, reproducibility
---

Deep learning results are noisy, compute is expensive, and it's very easy to fool yourself. The difference between an idea that ships or gets published and one that quietly disappears is often not the idea itself but how carefully it was tested. These habits apply equally to research papers and to product decisions such as "should we switch to the new model?"

## Start with a hypothesis

Write down, before running anything, what you expect and why: "Adding rotary embeddings will improve perplexity at 4k context because…". A clear hypothesis tells you which experiment to run, which result would falsify it, and when to stop. Without one it's tempting to run variations until something looks good, which is a form of p-hacking.

## Strong, fair baselines

- Compare against the **strongest reasonable baseline**, not the easiest one to beat.
- Give the baseline the **same tuning budget** as your method. If you tried 50 learning rates for your idea and used the default for the baseline, the comparison is meaningless.
- Match **compute, data and parameters**, or report them so readers can judge.
- Include trivial baselines (majority class, a linear model, a prompt with no tricks): they reveal how hard the task really is.

## Ablations

An **ablation** removes or replaces one component at a time to measure its contribution. If a method has three new parts, show the full method, each part removed in turn, and ideally each part alone. Ablations often reveal that one component does most of the work, or that a part only helps in combination with another. Reviewers and senior colleagues will ask for them, so plan them up front.

## Seeds and variance

Training is stochastic: random initialisation, data order, dropout and non-deterministic GPU kernels all change the result. Two runs of the *same* configuration can differ by more than many published improvements. So:

- Run **several seeds** (3 to 5 at minimum for small experiments) and report the mean with a standard deviation or confidence interval.
- Use a **statistical test** suited to the setup. With seed-level results and unequal variances, **Welch's t-test** is a sound default; with per-example predictions, use a paired bootstrap or McNemar's test.
- Beware the **winner's curse**: picking the best of many seeds or configurations and reporting it as typical overstates performance. Select on validation data, then report test results once.

## Fair hyperparameter search

Tune on a **validation** set, never the test set. Use the same search space size and method (random search, Bayesian optimisation) for every method compared. Report the search space, the budget and the chosen values. When results are sensitive to a hyperparameter, show a sweep rather than a single point.

## Make it reproducible

- **Track every run**: code version (git commit), configuration, data version, seeds, hardware and metrics. Experiment trackers (Weights & Biases, MLflow) make this nearly free.
- **Fix seeds** and record library versions; note that exact bit-level reproducibility on GPUs may need deterministic kernels, which are slower.
- **Start small**: debug the pipeline on a tiny model and dataset where runs take minutes. Look for the trend across scales rather than a single big run.
- **Keep a lab notebook**: what you tried, what you expected and what happened, including failures. It's invaluable when writing up, and it stops you re-running dead ends.

:::exercise
id: research-welch-t
title: Is the improvement real?
--- prompt
Write `welch_t(a, b)` returning `(t, df, p)` for two arrays of per-seed scores: Welch's statistic $t = (\bar a - \bar b)/\sqrt{s_a^2/n_a + s_b^2/n_b}$ using sample variances (`ddof=1`), the Welch–Satterthwaite degrees of freedom

$$\nu = \frac{(s_a^2/n_a + s_b^2/n_b)^2}{\frac{(s_a^2/n_a)^2}{n_a - 1} + \frac{(s_b^2/n_b)^2}{n_b - 1}},$$

and the two-sided p-value `2 * scipy.stats.t.sf(abs(t), df)`. Don't call `scipy.stats.ttest_ind`; the tests use it to check your answer.
--- starter
import numpy as np
from scipy import stats

def welch_t(a, b):
    return 0.0, 1.0, 1.0
--- solution
import numpy as np
from scipy import stats

def welch_t(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    p = 2 * stats.t.sf(abs(t), df)
    return float(t), float(df), float(p)
--- tests
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
a, b = rng.normal(71.0, 0.5, 6), rng.normal(71.6, 1.2, 9)
t, df, p = welch_t(a, b)
ref = stats.ttest_ind(a, b, equal_var=False)
assert np.isclose(t, ref.statistic) and np.isclose(p, ref.pvalue), "t and p should match Welch's test in SciPy"
assert min(len(a), len(b)) - 1 <= df <= len(a) + len(b) - 2, "Welch's degrees of freedom lie between min(n) − 1 and n_a + n_b − 2"
base, new = [71.2, 72.0, 70.5], [72.1, 71.0, 72.9]
assert welch_t(new, base)[2] > 0.05, "A 0.8-point gain over 3 noisy seeds is not significant"
base10, new10 = rng.normal(71.0, 0.3, 10), rng.normal(72.0, 0.3, 10)
assert welch_t(new10, base10)[2] < 0.001, "A 1-point gain with tight seeds is clearly significant"
t, df, _ = welch_t([1, 2, 3], [2, 4, 6, 8])
assert np.isclose(t, -3 / np.sqrt(2)) and np.isclose(df, 216 / 53), "s²/n is 1/3 and 5/3, so df = 2² / ((1/3)²/2 + (5/3)²/3) = 216/53"
--- hint
Compute the per-group squared standard errors `va = var(a, ddof=1) / n_a` and `vb` likewise. Then t = (mean_a − mean_b) / sqrt(va + vb), and df = (va + vb)² / (va²/(n_a − 1) + vb²/(n_b − 1)).
:::

:::quiz
Q: What is an ablation study?
+ Removing or replacing one component at a time to measure how much each contributes
- Training for fewer steps
- Testing on a different dataset
E: Ablations show which parts of a method actually matter.

Q: You tuned your method over 50 configurations but ran the baseline with defaults. What's wrong?
+ The comparison is unfair: the baseline deserves the same tuning budget
- Nothing, as long as you report it
- The baseline should have been tuned on the test set
E: Unequal tuning is one of the most common ways to inflate gains.

Q: Why report results over several random seeds?
+ Run-to-run variation can be as large as the improvement being claimed
- Seeds make training faster
- One seed is always enough for large models
E: Means with error bars show whether a gain exceeds the noise.

Q: Where should hyperparameters be selected?
+ On a validation set, keeping the test set for a single final evaluation
- On the test set, for the most accurate choice
- On the training set
E: Tuning on the test set leaks information and overstates results.
:::
