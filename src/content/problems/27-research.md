---
topic: research
---

:::problem
id: res-accuracy-se
title: The Noise in a Benchmark Score
difficulty: 1
tags: evaluation, standard error, benchmarks
answer: sqrt(0.8*0.2/500)
tolerance: 2%
source: AIMLify
added: 0.5.0
--- prompt
A model answers 80% of a 500-question benchmark correctly. Treating the questions as a random sample, what is the standard error of that accuracy (as a proportion)?
--- hint
For a proportion, $\mathrm{SE} = \sqrt{p(1-p)/n}$.
--- solution
$\sqrt{0.8 \times 0.2 / 500} \approx 0.018$, so the 95% interval is roughly $80\% \pm 3.5$ points. Two models a point apart on this benchmark can't be told apart from their scores alone; comparing them on the same questions (a paired test) does much better.
:::

:::problem
id: res-paired-why
title: Why Paired Comparisons Win
difficulty: 2
tags: paired tests, evaluation, variance
source: AIMLify
added: 0.5.0
--- prompt
Two models are scored on the same 1,000 questions. Their 95% intervals, computed separately, overlap heavily, yet a paired test on the per-question results finds a clear difference. How can both be true?
--- choices
+ Questions vary a lot in difficulty, and both models tend to get the same ones right; pairing cancels that shared variation, leaving only the questions where they disagree
- The paired test assumes the models are independent, which inflates its power
- Overlapping intervals always mean the difference is not significant
- The paired test uses more questions than the separate intervals
--- hint
What does the variance of a difference $A - B$ depend on, besides the variances of $A$ and $B$?
--- solution
$\mathrm{Var}(A - B) = \mathrm{Var}(A) + \mathrm{Var}(B) - 2\,\mathrm{Cov}(A, B)$. Per-question results of two decent models are strongly correlated, so the covariance term removes most of the noise. Overlapping separate intervals is a weak, conservative check; always compare systems on the same examples when you can.
:::

:::problem
id: res-mcnemar
title: McNemar's Test by Hand
difficulty: 2
tags: mcnemar test, paired tests, significance
answer: 10
tolerance: 0.01
source: Classic
added: 0.5.0
--- prompt
Two models are evaluated on the same 2,000 questions. They disagree on 160: model A is right and B wrong on 100 of them, and B is right and A wrong on the other 60. McNemar's statistic is $(b - c)^2 / (b + c)$, where $b$ and $c$ count the two kinds of disagreement. What is it?
--- hint
The 1,840 questions they agree on don't enter the statistic at all.
--- solution
$(100 - 60)^2 / 160 = 10$. Under the null hypothesis that both models are equally good, it follows roughly a chi-squared distribution with 1 degree of freedom, whose 5% critical value is 3.84, so the 2-point gap is significant (p is about 0.0016). Only disagreements carry information about which model is better.
:::

:::problem
id: res-seeds-needed
title: How Many Seeds?
difficulty: 3
tags: seeds, variance, experiment design
answer: 18
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
Across training seeds, a method's final score has a standard deviation of 0.6 points. You'll run $n$ seeds of each of two methods and compare their means. What is the smallest $n$ that makes the standard error of the difference between the means at most 0.2 points?
--- hint
The standard error of a difference of two independent means is $\sigma\sqrt{2/n}$.
--- solution
$0.6\sqrt{2/n} \le 0.2$ gives $n \ge 18$. Seed variance is often comparable to the improvements papers claim, so a single seed per method, or 3, can't separate them. Run the pilot first, measure the seed spread, and size the experiment from it, as you would for an A/B test.
:::

:::problem
id: res-best-seed
title: The Best of Ten Seeds
difficulty: 2
tags: seeds, reporting, bias
source: AIMLify
added: 0.5.0
--- prompt
A paper reports the best of 10 training runs for its method and a single run for the baseline. What's wrong with the comparison?
--- choices
+ The maximum of 10 noisy runs is biased upwards (by about 1.5 standard deviations for normal noise), so part of the gap is selection, not method; both should report the mean and spread over the same number of seeds
- Nothing, since the best run shows what the method can do
- It's unfair to the method, which deserves 10 runs of the baseline to compare against
- Seeds only matter for reinforcement learning
--- hint
If you draw 10 values from the same distribution, where does the largest one usually fall?
--- solution
The expected maximum of 10 standard normal draws is about 1.54, so "best of 10" adds 1.5 seed standard deviations for free. That can exceed the real difference between methods. Report the mean (or median) and spread across seeds for every method, with the same number of seeds, and say how the seeds were chosen.
:::

:::problem
id: res-tuning-budget
title: Unequal Tuning Budgets
difficulty: 2
tags: baselines, hyperparameter tuning, fairness
source: AIMLify
added: 0.5.0
--- prompt
The new method was tuned with 200 hyperparameter trials. The baseline was run with the defaults from its original paper, which used a different dataset. The new method wins by 2 points. What's the most useful criticism?
--- choices
+ The gain may come from tuning rather than the method; give the baseline the same tuning budget and search space, or show performance against tuning budget for both
- Hyperparameters don't matter for strong methods
- The baseline should have been tuned less, to save compute
- The new method should have been run with the baseline's defaults instead
--- hint
Which method had more chances to get lucky with its settings?
--- solution
Many reported improvements shrink or vanish once the baselines are tuned as carefully as the new method. A fair comparison gives every method the same budget (trials or GPU hours), the same search procedure and the same validation data, and keeps the test set out of tuning entirely.
:::

:::problem
id: res-forking-paths
title: Twenty Analyses, One Result
difficulty: 2
tags: multiple comparisons, forking paths, false positives
answer: 1-0.95^20
tolerance: 1%
source: Classic
added: 0.5.0
--- prompt
A researcher tries 20 independent variants of an analysis, none of which has any real effect, and each has a 5% chance of a false positive. What is the probability that at least one variant comes out "significant"?
--- hint
Find the probability that none of them does, and subtract from 1.
--- solution
$1 - 0.95^{20} \approx 0.64$. Reporting only the variant that "worked" makes a likely fluke look like a finding. Remedies: decide the analysis in advance, report every variant you tried, correct for multiple comparisons (Bonferroni or Holm), and confirm on fresh data.
:::

:::problem
id: res-ablation-interaction
title: An Ablation That Hides Importance
difficulty: 3
tags: ablations, interactions, experiment design
source: AIMLify
added: 0.5.0
--- prompt
A system has components A and B. Removing A from the full system costs 0.2 points, removing B costs 0.3 points, and removing both costs 2.5 points. What's the best reading?
--- choices
+ A and B largely do the same job, so either can compensate for the other; one-at-a-time ablation understates how much each matters, and the paper should report the joint ablation
- Neither component matters, since removing either costs almost nothing
- The numbers must be wrong, since effects of removal always add up
- B is about 12 times as important as A
--- hint
If removals added up, what would removing both cost?
--- solution
Additive effects would predict about 0.5 points. The much larger joint drop means the components are substitutes. "Remove one" and "add one to the baseline" ablations answer different questions, and with interacting parts both are needed for an honest picture.
:::

:::problem
id: res-aggregate-tasks
title: One Big Win Across Ten Tasks
difficulty: 2
tags: aggregation, benchmarks, reporting
source: AIMLify
added: 0.5.0
--- prompt
Method A beats method B by 1 point on average across 10 tasks. Looking closer, A wins one task by 12 points, and B wins each of the other nine by about 0.2 points. How should this be reported?
--- choices
+ Show per-task results and say plainly that the average gain comes from a single task; summaries like the median gain or the number of tasks won tell a different story than the mean
- Report only the mean, since that's the standard
- Drop the outlier task, since it distorts the average
- Report that A is better on all tasks
--- hint
How many tasks does A actually win?
--- solution
A mean across tasks is dominated by tasks with large score ranges or one big change. Per-task tables, win counts, medians and normalised scores each answer different questions; showing them makes the claim honest ("A transforms task 7 and is slightly worse elsewhere"), which is often a more interesting finding anyway.
:::

:::problem
id: res-heilmeier
title: The Question That Exposes a Weak Proposal
difficulty: 1
tags: research questions, heilmeier questions, proposals
source: AIMLify
added: 0.5.0
--- prompt
A student's proposal reads, in full: "We will apply transformers to protein data." Which of the Heilmeier questions exposes its weakness most directly?
--- choices
+ What is new in your approach, and why do you think it will succeed?
- How long will it take?
- How much will it cost?
- Who will be on the team?
--- hint
The proposal names a method and a domain. What does it leave out?
--- solution
It doesn't say what problem is being solved, how it's done today, or why this approach should beat existing ones (many groups already apply transformers to proteins). Answering "what's new, and why will it work?" forces a specific hypothesis, which in turn suggests the first experiment.
:::

:::problem
id: res-kill-criteria
title: A Good Kill Criterion
difficulty: 2
tags: research planning, pilots, kill criteria
source: AIMLify
added: 0.5.0
--- prompt
You're starting a risky six-month project. Which is the best kill criterion to write down before you begin?
--- choices
+ "If, after a two-week pilot, the idea doesn't beat a tuned baseline on the small dataset by at least 1 point across 3 seeds, stop or change direction."
- "Stop if it starts to feel hard."
- "Never stop: persistence is what separates good researchers."
- "Stop if anyone publishes anything related."
--- hint
A good criterion is decided in advance, cheap to test and hard to argue with later.
--- solution
Writing the criterion down early protects you from sunk-cost reasoning, when months of work make it tempting to keep going. Related work appearing is a reason to look closely and differentiate, not an automatic stop.
:::

:::problem
id: res-copied-baselines
title: Baseline Numbers From Other Papers
difficulty: 2
tags: reading papers, baselines, critical reading
source: AIMLify
added: 0.5.0
--- prompt
A paper's main table shows its method beating five baselines. The baseline numbers were copied from the original papers, which used different preprocessing and different train/test splits. What's the main concern?
--- choices
+ The comparison isn't controlled: differences in preprocessing, splits or evaluation code could explain the gap, so the baselines should be rerun in the same pipeline
- Copying numbers is plagiarism
- Older baselines are always weaker, so the comparison is fine
- Five baselines is too many
--- hint
What else changed between the rows of the table, besides the method?
--- solution
Copying numbers is common and sometimes unavoidable, but only valid when the setup matches exactly. When it doesn't, rerun the baselines (ideally with their official code, tuned with the same budget), or clearly mark which numbers aren't comparable.
:::

:::problem
id: res-contamination
title: An Old Benchmark and a New One
difficulty: 2
tags: contamination, benchmarks, evaluation
source: AIMLify
added: 0.5.0
--- prompt
A language model scores 92% on a benchmark released two years before its training data was collected, but only 61% on a freshly written set of questions of the same kind and difficulty. What's the most likely explanation, and what would you check?
--- choices
+ The old benchmark probably leaked into the training data; check for overlap between the test questions and the training corpus, and compare performance on rephrased versions of the questions
- The new questions must be badly written
- The model has become less capable since its release
- Scores always fall by about 30 points on new data
--- hint
The old questions and their answers were on the public web while the training data was collected.
--- solution
A large gap between public and fresh questions of matched difficulty is a warning sign of contamination. Checks include n-gram overlap with the training data, canary strings, prompting the model to complete the test items, and testing on perturbed or newly written versions. Keeping private held-out sets and dating benchmarks against training cut-offs prevents it.
:::

:::problem
id: res-judge-position
title: A Judge That Prefers the First Answer
difficulty: 2
tags: llm judges, evaluation, bias
source: AIMLify
added: 0.5.0
--- prompt
You use a language model to judge which of two answers is better. Testing it on pairs of identical answers, it picks whichever one is shown first 60% of the time. What should you do?
--- choices
+ Judge every pair in both orders and only count a win when both orders agree (otherwise call it a tie), and check the judge against human labels
- Always show your own model's answer first
- Use a larger temperature so the bias averages out
- Nothing, since a 10-point bias is negligible
--- hint
The judge has a position bias. How can you design it out of the comparison?
--- solution
LLM judges have known biases: position, length (preferring longer answers) and self-preference (favouring text like their own). Swapping orders removes position bias from the comparison; controlling for length and validating against a sample of human judgements catches the others.
:::

:::problem
id: res-elo
title: What an Elo Gap Means
difficulty: 2
tags: elo, bradley-terry, preference arenas
answer: 1/(1+10^(-100/400))
tolerance: 1%
source: Classic
added: 0.5.0
--- prompt
A preference arena ranks models on the Elo scale, where a model rated $\Delta$ points above another is expected to win with probability $1 / (1 + 10^{-\Delta/400})$. How often should a model rated 100 points higher win?
--- hint
$10^{-0.25} \approx 0.56$.
--- solution
About 64% of the time. A 100-point gap sounds big but means the weaker model still wins more than a third of comparisons; ratings also carry uncertainty that depends on how many votes each model got, so check the confidence intervals before reading anything into small gaps.
:::

:::problem
id: res-review-lottery
title: Reading a Rejection
difficulty: 1
tags: peer review, noise, careers
source: AIMLify
added: 0.5.0
--- prompt
Experiments in which two separate committees review the same submissions have found that they disagree on a large share of the papers either one accepts. What should a researcher take from this?
--- choices
+ Decisions near the acceptance threshold are partly luck, so a rejection is weak evidence that the work is bad; use the reviews to improve it and resubmit
- Peer review is pure chance and the reviews can be ignored
- Only papers accepted by both committees are worth reading
- Submitting to many venues at once is the best response
--- hint
Clear accepts and clear rejects tend to agree. Where does the disagreement come from?
--- solution
Reviewers agree on the very strong and very weak papers; the noise sits in the large middle band. The reviews still contain useful signal: unclear writing, missing baselines and weak evidence are fixable. Dual submission is against the rules at almost every venue.
:::

:::problem
id: res-rebuttal
title: An Inconvenient Baseline
difficulty: 2
tags: rebuttals, peer review, research integrity
source: AIMLify
added: 0.5.0
--- prompt
A reviewer asks why you didn't compare with method Z. You run it during the rebuttal period: your method wins on 3 of 5 datasets, and Z wins on the other 2. What do you write?
--- choices
+ Report all five results honestly, discuss where and why each method does better, and commit to adding the comparison to the paper
- Report only the three datasets you win
- Argue that Z isn't relevant, without running it
- Say the experiment is still running
--- hint
What would you want an author to do if you were the reviewer?
--- solution
Honest, specific rebuttals persuade reviewers more than spin, and a method that wins on some settings and loses on others is still a contribution if you can explain the pattern. Selective reporting also tends to surface later, when someone reproduces the work.
:::

:::problem
id: res-energy
title: The Energy of a Training Run
difficulty: 1
tags: energy, carbon, open science
answer: 64*0.7*240*1.2
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A training run uses 64 GPUs drawing an average of 0.7 kW each for 240 hours, in a data centre with a power usage effectiveness (PUE) of 1.2. How much energy does it use, in kWh?
--- hint
Energy = devices × power × hours × PUE.
--- solution
$64 \times 0.7 \times 240 \times 1.2 \approx 12{,}900$ kWh, about 12.9 MWh. Multiplying by the local grid's carbon intensity (kg CO2 per kWh, which varies several-fold between regions) gives emissions. Reporting compute and energy lets readers weigh gains against cost, and counting all the tuning and failed runs, not just the final one, gives the honest total.
:::

:::problem
id: res-overclaim
title: A Claim Bigger Than Its Evidence
difficulty: 1
tags: writing, claims, evidence
source: AIMLify
added: 0.5.0
--- prompt
An abstract says "our method generalises to any language". The experiments cover English and German. What's the right fix?
--- choices
+ Scope the claim to the evidence ("on English and German") or add experiments on diverse languages, including ones unlike English
- Keep the claim, since abstracts are meant to be ambitious
- Remove the experiments on German
- Add "we believe" in front of the claim
--- hint
Reviewers check every claim in the abstract against the experiments.
--- solution
Every claim should point to the evidence that supports it. English and German are closely related, so they say little about languages with different scripts, morphology or resources. Overclaiming is one of the most common reasons for rejection, and an easy one to fix.
:::

:::problem
id: res-design-sceptic
title: Convincing a Sceptical Reviewer
difficulty: 3
tags: experiment design, baselines, ablations, statistics
source: Design case
added: 0.5.0
--- prompt
You believe a new way of mixing training data improves small language models. You have 2,000 GPU hours. Plan the experiments that would convince a sceptical reviewer, and say what result would make you abandon the idea.
--- hint
List the alternative explanations a sceptic would raise: tuning, seeds, data quantity, evaluation choice.
--- hint
Budget the compute: pilots first, then the main runs, then ablations.
--- solution
**State the hypothesis precisely.** For example: "At equal tokens and compute, the new mixture improves average downstream accuracy over a tuned standard mixture for models of 100M to 1B parameters."

**Controls.** Hold total tokens, model size, tokenizer, schedule and evaluation fixed, and change only the mixture. Tune the baseline's mixture weights with the same budget as yours.

**Pilot and kill criterion.** Spend about 10% of the budget on the smallest model with 3 seeds each. If the gain is under the seed spread, stop or rethink.

**Main runs.** Two or three model sizes, enough seeds to measure the spread (3 to 5 at the smaller sizes), and a pre-registered set of evaluation tasks and metrics, including held-out tasks you didn't look at during development.

**Ablations.** Remove each ingredient of the mixture rule, and compare with simple alternatives (uniform weights, temperature sampling), to show which part matters.

**Statistics and reporting.** Paired comparisons on the same evaluation items, intervals across seeds, every task reported, and the total compute including failed runs.

**Threats.** Contamination between the mixture's sources and the evaluation sets, and whether the gain holds at larger scale; say what you couldn't test.
:::

:::problem
id: res-code-paired-bootstrap
title: A Paired Bootstrap Interval
difficulty: 3
tags: bootstrap, paired comparisons, confidence intervals, numpy
source: AIMLify
added: 0.5.0
--- prompt
Write `paired_bootstrap_ci(a, b, n_boot=2000, seed=0)`. `a` and `b` are arrays of per-question scores (1 for correct, 0 for wrong) for two systems on the **same** questions. Return a 95% percentile bootstrap interval `(lo, hi)` for the mean difference `a - b`: draw `n_boot` resamples of the question indices with replacement (using `np.random.default_rng(seed)`), compute the mean difference on each, and take the 2.5th and 97.5th percentiles.
--- starter
import numpy as np

def paired_bootstrap_ci(a, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        # TODO: this resamples each system on its own, throwing away the pairing
        ra = a[rng.integers(0, n, n)]
        rb = b[rng.integers(0, n, n)]
        diffs.append(ra.mean() - rb.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)
--- reference
import numpy as np

def paired_bootstrap_ci(a, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)
--- tests
import numpy as np
rng = np.random.default_rng(1)
a = (rng.random(1000) < 0.7).astype(float)
b = a.copy()
flip = rng.random(1000) < 0.05
b[flip] = 1 - b[flip]
d = a - b
lo, hi = paired_bootstrap_ci(a, b)
assert lo <= d.mean() <= hi, "The interval should contain the observed difference"
analytic = 2 * 1.96 * d.std(ddof=1) / np.sqrt(len(d))
assert 0.8 * analytic < hi - lo < 1.25 * analytic, "Resample the question indices once and use them for both systems"
assert paired_bootstrap_ci(a, a, 500, 0) == (0.0, 0.0), "Identical systems should give a zero-width interval"
assert paired_bootstrap_ci(a, b, 500, 3) == paired_bootstrap_ci(a, b, 500, 3), "The same seed should give the same interval"
gap = np.random.default_rng(2).normal(0.1, 1.0, 200)
lo, hi = paired_bootstrap_ci(gap, np.zeros(200), 20000, 4)
se = gap.std() / np.sqrt(200)
assert abs((lo - gap.mean()) / se + 1.96) < 0.09 and abs((hi - gap.mean()) / se - 1.96) < 0.09, f"A 95% interval runs from the 2.5th to the 97.5th percentile, about 1.96 standard errors either side. Got {(lo - gap.mean()) / se:.2f} and {(hi - gap.mean()) / se:.2f}"
assert paired_bootstrap_ci([1, 0], [0, 0]) == (0.0, 1.0), "Every question can be drawn, and more than once: a quarter of these resamples draw the first question twice, and a quarter draw the second twice"
--- hint
Compute the per-question differences `d = a - b` first, then resample `d`.
--- hint
`rng.integers(0, n, size=(n_boot, n))` draws every resample at once; `d[idx].mean(axis=1)` gives all the bootstrap means.
--- solution
Resampling questions, and keeping each question's pair of results together, preserves the correlation between the systems, which is exactly what makes paired comparisons sensitive. Resampling the systems separately treats them as independent, giving an interval about three times too wide here. The bootstrap needs no formula, so the same code works for F1, BLEU or any other metric computed over a test set.
:::

:::problem
id: res-code-holm
title: Holm's Correction
difficulty: 2
tags: multiple comparisons, holm-bonferroni, significance
source: Classic
added: 0.5.0
--- prompt
Write `holm(pvalues, alpha=0.05)`, which applies the Holm–Bonferroni procedure and returns a list of booleans (True means "reject the null"), in the same order as the input.

Sort the p-values from smallest to largest. Compare the $k$-th smallest (counting from 0) with $\alpha / (m - k)$, where $m$ is the number of tests. Reject while the comparisons pass, and stop at the first one that fails: it and all larger p-values are not rejected.
--- starter
def holm(pvalues, alpha=0.05):
    # TODO: this is plain Bonferroni, which is stricter than it needs to be
    m = len(pvalues)
    return [p <= alpha / m for p in pvalues]
--- reference
def holm(pvalues, alpha=0.05):
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    reject = [False] * m
    for k, i in enumerate(order):
        if pvalues[i] <= alpha / (m - k):
            reject[i] = True
        else:
            break
    return reject
--- tests
assert holm([0.01, 0.02, 0.03]) == [True, True, True], "The thresholds loosen as you go: 0.05/3, then 0.05/2, then 0.05/1"
assert holm([0.024, 0.001, 0.02, 0.5]) == [False, True, False, False], "Stop at the first failure: later p-values can't be rejected"
assert holm([0.2, 0.3]) == [False, False]
assert holm([0.04]) == [True]
assert holm([]) == []
assert holm([0.01, 0.02, 0.03], alpha=0.01) == [False, False, False]
assert holm([0.05]) == [True], "A p-value equal to its threshold passes"
--- hint
Sort the indices by p-value with `sorted(range(m), key=lambda i: pvalues[i])`, so you can write the results back in the original order.
--- hint
Use `break` as soon as a comparison fails.
--- solution
Holm controls the family-wise error rate exactly as Bonferroni does, but is never less powerful: only the smallest p-value faces the full $\alpha/m$ threshold, and each later one faces a looser threshold. There's no reason to prefer plain Bonferroni. When you're testing many hypotheses and can tolerate some false discoveries, controlling the false discovery rate (Benjamini–Hochberg) is more powerful still.
:::

:::problem
id: res-assist-seed-ci
title: The Assistant's Interval Over Seeds
difficulty: 2
tags: confidence intervals, t distribution, seeds, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for `seed_ci(scores, level=0.95)`: a confidence interval for a method's mean score from a handful of training seeds (often 3 to 5). It should raise `ValueError` when given fewer than two seeds.

The draft runs, but its intervals are too narrow and the `level` argument does nothing. Find the bugs and fix them.
--- assistant
import numpy as np

def seed_ci(scores, level=0.95):
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    se = scores.std() / np.sqrt(n)
    return scores.mean() - 1.96 * se, scores.mean() + 1.96 * se
--- reference
import numpy as np
from scipy import stats

def seed_ci(scores, level=0.95):
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n < 2:
        raise ValueError("Need at least two seeds to estimate the spread")
    se = scores.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.5 + level / 2, n - 1)
    m = scores.mean()
    return float(m - t * se), float(m + t * se)
--- tests
import numpy as np
from scipy import stats
s = [71.2, 72.0, 70.5, 71.8, 72.4]
lo, hi = seed_ci(s)
ref = stats.t.interval(0.95, len(s) - 1, loc=np.mean(s), scale=stats.sem(s))
assert np.allclose([lo, hi], ref), "With 5 seeds, use the t distribution with 4 degrees of freedom and the sample standard deviation"
lo99, hi99 = seed_ci(s, level=0.99)
assert lo99 < lo and hi99 > hi, "A 99% interval must be wider than a 95% one"
try:
    seed_ci([71.0])
    raise AssertionError("One seed says nothing about the spread: raise ValueError")
except ValueError:
    pass
--- hint
`np.std` divides by $n$ by default. Which divisor gives an unbiased variance estimate from a sample?
--- hint
With 5 seeds, the 97.5% point of the t distribution with 4 degrees of freedom is about 2.78, not 1.96.
--- solution
Four problems, each making the interval look more certain than it is:

1. **`std()` uses `ddof=0`**, dividing by $n$; the sample standard deviation divides by $n - 1$.
2. **1.96 is the normal quantile.** With a handful of seeds, the spread itself is uncertain, and the t distribution with $n - 1$ degrees of freedom accounts for it: 2.78 for 5 seeds, 4.30 for 3.
3. **`level` is ignored**, since 1.96 is hard-coded.
4. **No guard for one seed.** With $n = 1$ the draft returns a zero-width interval, which is the most misleading answer possible.

With 5 seeds, the draft's interval is about 37% narrower than it should be; with 3 seeds, more than half the width is missing.
:::
