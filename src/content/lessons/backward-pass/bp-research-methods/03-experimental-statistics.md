---
id: experimental-statistics
title: Statistics for Experiments That Convince
summary: Go beyond a single t-test. The two sources of noise in machine learning results, standard errors for benchmark scores and clustered questions, paired comparisons and the paired bootstrap, how many seeds you need, robust aggregates across tasks, comparisons over many datasets, tuning budgets and expected validation performance, and the garden of forking paths.
minutes: 30
xp: 140
tags: research, statistics, experiments, bootstrap, power analysis, evaluation
added: 0.5.0
---

Designing Experiments and Ablations introduced seeds, fair baselines and Welch's t-test. This lesson goes further, into the statistics that separate a result reviewers believe from one they quietly discount. Much of it comes from a series of papers that re-examined published machine learning results and found many claimed improvements lost in the noise.

## Two sources of noise

A reported score carries two kinds of randomness:

- **Evaluation noise**: the test set is a sample from the distribution you care about, and a different sample of the same size would give a different score.
- **Training noise**: random initialisation, data order, augmentation, dropout and non-deterministic GPU kernels make two training runs of the same configuration differ.

Most papers vary only the random seed of training, if anything. Bouthillier and others (2021) measured many sources of variation across several benchmarks and found that the random choice of which examples land in the training and test sets was a major one, often larger than the weight initialisation. They recommend randomising as many sources of variation as you can across runs, so that error bars reflect the variation a reader would actually see.

## Standard errors for benchmark scores

An accuracy $\hat p$ measured on $n$ independent test examples has standard error

$$\mathrm{SE} = \sqrt{\hat p\,(1-\hat p)/n}$$

On 1,000 examples at 80% accuracy that's 1.3 points, so a 95% interval is about ±2.5 points. Many leaderboard gaps are smaller. On 10,000 examples the standard error shrinks to 0.4 points.

Test questions aren't always independent. Reading-comprehension benchmarks ask several questions about each passage, and coding benchmarks run several tests per problem. Questions about the same passage tend to succeed or fail together, so there's less information than the number of questions suggests. Miller (2024) recommends **clustered standard errors** for evaluations like these. With clusters $c$, scores $x_i$ and their mean $\bar x$:

$$\mathrm{SE}_{\text{cl}} = \frac{1}{n}\sqrt{\sum_c \Big(\sum_{i \in c}(x_i - \bar x)\Big)^2}$$

When every question is its own cluster, this is the usual standard error. When questions within a cluster are correlated, it can be much larger. Miller also suggests reducing evaluation noise for models that sample their answers by averaging several answers per question.

## Paired comparisons

When two models are evaluated on the **same** test set, compare them example by example. Let $d_i$ be the difference between their scores on example $i$; for accuracy it's $+1$, $0$ or $-1$. The standard error of the mean difference is $\mathrm{sd}(d)/\sqrt n$. That's far smaller than the unpaired $\sqrt{\mathrm{SE}_A^2 + \mathrm{SE}_B^2}$ whenever the two models mostly get the same examples right, which they usually do. Pairing can reveal a clear difference that looked insignificant, or the reverse.

For accuracy, only the **discordant** examples carry information: those one model gets right and the other gets wrong. The exact McNemar test asks whether the split of discordant examples is plausible for a fair coin, which is a binomial test. For any metric, including ones like BLEU or F1 that aren't simple averages over examples, the **paired bootstrap** works. Resample test examples with replacement, compute both models' scores on the same resample, and record the difference. The middle 95% of many such differences is a confidence interval (Koehn, 2004; Berg-Kirkpatrick and others, 2012). Dror and others (2018) survey which test suits which metric.

## How many seeds?

Seeds are expensive, so decide how many you need **before** running. To detect a difference $\delta$ between two methods whose per-seed scores have standard deviation $\sigma$, a two-sided test at level $\alpha$ with power $1-\beta$ needs about

$$n \approx \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma^2}{\delta^2}$$

seeds per method. With $\alpha = 0.05$ and 80% power the constant $2(z_{0.975} + z_{0.8})^2$ is about 15.7. Detecting a difference of one standard deviation takes 16 seeds per method, and half a standard deviation takes 63. Three seeds per method can only reliably detect differences larger than about 2.3 standard deviations. With so few seeds the t distribution makes things slightly worse still. If you can't afford enough seeds, say so and present the result as preliminary.

## Aggregating across tasks

Reinforcement learning made these problems vivid. Henderson and others (2018) showed that two sets of five random seeds for the same algorithm could produce learning curves that looked like different algorithms. Agarwal and others (2021) re-examined published results on the Atari 100k benchmark, where papers typically used 3 to 10 runs. They found point estimates so uncertain that some published comparisons didn't hold up, and recommended four tools:

- **Interquartile mean (IQM)**: the mean of the middle 50% of all scores across runs and tasks. It ignores the top and bottom quarters, so it's robust to outliers, but it uses more of the data than the median and so is less noisy.
- **Stratified bootstrap confidence intervals**: resample runs within each task, so every task stays represented, and recompute the aggregate each time.
- **Performance profiles**: the fraction of runs scoring above each threshold, plotted as a curve. They show the whole distribution rather than one number.
- **Probability of improvement**: the chance that a random run of method X beats a random run of method Y on a task, averaged over tasks. It measures how often X wins, not by how much.

To compare methods across many datasets, Demšar (2006) recommends the **Wilcoxon signed-rank test** on per-dataset differences for two methods. For several methods, use the **Friedman test** on average ranks, followed by a post-hoc test. The resulting **critical difference diagrams** are common in papers.

## Tuning budgets

Improvements often come from tuning rather than ideas. Melis and others (2018) found that carefully tuned LSTM language models beat several newer architectures that had been reported as improvements on them. Lucic and others (2018) found that, given enough hyperparameter search and random restarts, most GAN variants reached similar scores. A method that needs 100 tuning trials to beat a baseline given 10 hasn't been shown to be better.

Dodge and others (2019) suggest reporting **expected validation performance**: the expected best validation score from $n$ random hyperparameter trials, plotted against $n$. If $v_{(1)} \le \dots \le v_{(N)}$ are the sorted scores of $N$ trials, and $n$ of them are drawn at random with replacement,

$$\begin{aligned}
\mathbb{E}\big[\max\nolimits_n\big] &= \sum_{i=1}^{N} v_{(i)}\,w_i, \\
w_i &= \Big(\tfrac{i}{N}\Big)^{n} - \Big(\tfrac{i-1}{N}\Big)^{n}
\end{aligned}$$

where $w_i$ is the probability that the best of the $n$ draws is the $i$-th smallest score. Plotting this curve for each method shows which is better at every budget, and where the curves cross.

## The garden of forking paths

Every analysis involves choices: which metric, which subset of the data, which checkpoint, when to stop training, which outliers to drop. Each choice made after seeing the data is another chance to find a "significant" result in noise, even with no intention to cheat. Gelman and Loken (2013) called this the **garden of forking paths**. The defences:

- **Decide the analysis in advance.** Write down the metrics, comparisons and tests before the final experiments. Some venues accept **preregistered** reports, reviewed before the results exist.
- **Keep a held-out test set** for one final evaluation, and report everything you tried, including what didn't work.
- **Report effect sizes with confidence intervals**, not just p-values. A tiny p-value can come with a difference too small to matter, and a large one doesn't show that two methods are equal. The American Statistical Association's short statement on p-values (Wasserstein and Lazar, 2016) is worth reading.
- **Correct for multiple comparisons** when testing many hypotheses, as covered in Multiple Testing and False Discoveries.

:::exercise
id: experiment-stats
title: Error bars that hold up
--- prompt
Implement six tools for analysing experiments:

- `clustered_se(scores, clusters)`: the clustered standard error from the lesson. `clusters[i]` labels the cluster of `scores[i]`.
- `paired_bootstrap(a, b, n_boot=2000, seed=0, level=0.95)`: `a` and `b` are per-example scores of two models on the same examples. Draw `n_boot` resamples of example indices with `np.random.default_rng(seed)`, compute the mean of `a - b` on each, and return the `(low, high)` percentile interval with `np.quantile`.
- `seeds_needed(delta, sigma, alpha=0.05, power=0.8)`: the number of seeds per method from the lesson's formula, rounded up. Use `NormalDist().inv_cdf` for the $z$ values.
- `iqm(scores)`: flatten the scores, sort them, drop `n // 4` values from each end, and average the rest.
- `prob_improvement(x, y)`: `x` and `y` are 2-D arrays of shape (runs, tasks), possibly with different numbers of runs. For each task, compare every run of X with every run of Y, counting a win as 1 and a tie as 0.5, and average. Then average over tasks.
- `expected_max(scores, n)`: the expected best of `n` trials drawn with replacement from `scores`, using the lesson's formula.
--- starter
import math
import numpy as np
from statistics import NormalDist

def clustered_se(scores, clusters):
    x = np.asarray(scores, float)
    return float(x.std() / np.sqrt(len(x)))

def paired_bootstrap(a, b, n_boot=2000, seed=0, level=0.95):
    d = np.mean(a) - np.mean(b)
    return d, d

def seeds_needed(delta, sigma, alpha=0.05, power=0.8):
    return 3

def iqm(scores):
    return float(np.median(scores))

def prob_improvement(x, y):
    return float(np.mean(x) > np.mean(y))

def expected_max(scores, n):
    return float(np.max(scores))
--- solution
import math
import numpy as np
from statistics import NormalDist

def clustered_se(scores, clusters):
    x = np.asarray(scores, float)
    c = np.asarray(clusters)
    dev = x - x.mean()
    total = sum(dev[c == k].sum() ** 2 for k in np.unique(c))
    return float(np.sqrt(total) / len(x))

def paired_bootstrap(a, b, n_boot=2000, seed=0, level=0.95):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    low, high = np.quantile(diffs, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)

def seeds_needed(delta, sigma, alpha=0.05, power=0.8):
    z = NormalDist().inv_cdf
    return math.ceil(2 * (z(1 - alpha / 2) + z(power)) ** 2 * sigma ** 2 / delta ** 2)

def iqm(scores):
    x = np.sort(np.asarray(scores, float).ravel())
    cut = len(x) // 4
    return float(x[cut:len(x) - cut].mean())

def prob_improvement(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    total = 0.0
    for m in range(x.shape[1]):
        xm, ym = x[:, m][:, None], y[:, m][None, :]
        total += ((xm > ym) + 0.5 * (xm == ym)).mean()
    return float(total / x.shape[1])

def expected_max(scores, n):
    v = np.sort(np.asarray(scores, float))
    N = len(v)
    i = np.arange(1, N + 1)
    return float(np.sum(v * ((i / N) ** n - ((i - 1) / N) ** n)))
--- tests
import numpy as np
rng = np.random.default_rng(0)
x = rng.random(50)
assert abs(clustered_se(x, np.arange(50)) - x.std() / np.sqrt(50)) < 1e-12, "With one question per cluster, it's the usual standard error"
P, Q = 100, 5
difficulty = rng.normal(0, 1.5, P)
correct = (difficulty[:, None] + rng.normal(0, 1, (P, Q)) > 0).astype(float).ravel()
groups = np.repeat(np.arange(P), Q)
naive, clustered = correct.std() / np.sqrt(len(correct)), clustered_se(correct, groups)
assert clustered > 1.5 * naive, f"Questions about the same passage move together: {clustered:.3f} vs naive {naive:.3f}"
boot = [correct.reshape(P, Q)[rng.integers(0, P, P)].mean() for _ in range(2000)]
assert abs(np.std(boot) - clustered) < 0.15 * clustered, "A bootstrap over whole passages agrees with the clustered standard error"
a = np.zeros(1000); a[:800] = 1
b = a.copy(); b[:10] = 0; b[800:830] = 1
low, high = paired_bootstrap(b, a)
assert low < 0.02 < high, "The interval should contain the observed gain of 2 points"
assert low > 0, f"Paired: B's 30 wins against 10 losses is a real gain, interval ({low:.3f}, {high:.3f})"
r = np.random.default_rng(1)
unpaired = [b[r.integers(0, 1000, 1000)].mean() - a[r.integers(0, 1000, 1000)].mean() for _ in range(2000)]
assert np.quantile(unpaired, 0.025) < 0, "Ignoring the pairing, the same data looks inconclusive"
assert seeds_needed(1, 1) == 16 and seeds_needed(0.5, 1) == 63 and seeds_needed(0.5, 0.25) == 4, "16 seeds for one standard deviation, 63 for half of one"
assert seeds_needed(1, 1, power=0.9) == 22 and seeds_needed(1, 1, alpha=0.01) == 24, "More power or a stricter test needs more seeds"
assert iqm(range(1, 9)) == 4.5 and iqm([1, 2, 3, 4, 5, 6, 7, 1000]) == 4.5, "The IQM ignores the outlier"
assert iqm(np.arange(12).reshape(3, 4)) == 5.5 and iqm(range(10)) == 4.5, "Flatten first; drop n // 4 from each end"
xs, ys = rng.normal(1, 1, (5, 8)), rng.normal(0, 1, (7, 8))
assert abs(prob_improvement(xs, ys) + prob_improvement(ys, xs) - 1) < 1e-12, "P(X > Y) + P(Y > X) = 1, counting ties as half"
assert prob_improvement(xs, xs) == 0.5 and prob_improvement(np.ones((3, 2)), np.zeros((4, 2))) == 1.0, "Identical methods: 0.5; always better: 1"
assert 0.6 < prob_improvement(xs, ys) < 0.9, "A one-standard-deviation advantage wins about three times in four"
trials = rng.normal(0.7, 0.05, 40)
assert abs(expected_max(trials, 1) - trials.mean()) < 1e-12, "One trial: the average score"
sim = np.mean([trials[rng.integers(0, 40, 5)].max() for _ in range(20000)])
assert abs(expected_max(trials, 5) - sim) < 0.002, "Should match a simulation of the best of 5 trials"
curve = [expected_max(trials, n) for n in range(1, 30)]
assert all(u <= v + 1e-12 for u, v in zip(curve, curve[1:])) and abs(expected_max(trials, 2000) - trials.max()) < 1e-6, "More trials never hurt, and the curve rises to the best score"
spread = np.std(b - a) / np.sqrt(1000)
assert abs(low - (0.02 - 1.96 * spread)) < 0.0015 and abs(high - (0.02 + 1.96 * spread)) < 0.0015, f"A 95% interval leaves 2.5% on each side: about 0.0077 to 0.0323, not ({low:.4f}, {high:.4f})"
assert abs(iqm(np.arange(12) ** 2) - 199 / 6) < 1e-12, "With 12 scores, drop 3 from each end and average the other six"
--- hint
For clustered_se, subtract the overall mean, sum the deviations within each cluster, square those sums, add them up, take the square root and divide by n. For paired_bootstrap, use the same random indices for a and b: that's what makes it paired.
:::

:::quiz
Q: A model scores 80% on a test set of 1,000 independent examples. What is the standard error of its accuracy, in percentage points?
= 1.26 ~ 0.05
E: √(0.8 × 0.2 / 1000) = 0.0126, or 1.26 points.

Q: Why does pairing usually make a comparison between two models more sensitive?
+ Both models face the same examples, so difficulty cancels out
- Pairing doubles the number of test examples, as each one is counted twice
- Paired tests assume the models are independent
E: They mostly get the same examples right. The variance of the per-example difference is much smaller than the sum of the two models' variances.

Q: Per-seed scores have a standard deviation of 1 point. Roughly how many seeds per method do you need to detect a 0.5-point difference with 80% power at the 5% level?
= 63 ~ 2
E: 15.7 × (1 / 0.5)² ≈ 62.8, rounded up to 63.

Q: Why did Agarwal and others recommend the interquartile mean over the mean and the median?
+ It's less noisy than the median, and robust to outliers
- It's always higher than the mean, so improvements are easier to see
- It needs only one run per task, where the others need at least three
E: Trimming a quarter from each end removes outliers while keeping half the data.

Q: Method A beats B after 100 tuning trials, but B was given 10. What does an expected validation performance curve show?
+ Which method is better at each tuning budget
- That A is better at every budget, as it has won with the largest one
- The test-set score of each method
E: Comparing curves at equal budgets removes the advantage that comes from extra tuning.
:::
