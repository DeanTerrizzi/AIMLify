---
id: multiple-testing
title: Multiple Testing and False Discoveries
summary: Run enough tests and something will look significant by chance. Family-wise error, Bonferroni and Holm, the false discovery rate with Benjamini–Hochberg, and how test-set reuse quietly overfits benchmarks.
minutes: 20
xp: 80
tags: statistics, multiple testing, false discovery rate, p-hacking
added: 0.5.0
---

A p-value threshold of 0.05 means that when there is no real effect, you'll wrongly declare one 5% of the time. That's acceptable for one test. But data scientists rarely run one test: an A/B test tracks twenty metrics, a feature-selection script screens a thousand features, a team evaluates fifty model variants on the same test set. Each extra test is another lottery ticket for a false discovery.

## The arithmetic of many tests

Suppose you run $m$ independent tests and *no* effect is real. The chance that at least one comes out "significant" at level $\alpha$ is

$$1 - (1 - \alpha)^m.$$

With $\alpha = 0.05$ and $m = 20$ that's $1 - 0.95^{20} \approx 0.64$. Run twenty metrics on an A/A test (both groups identical) and you'll "find" something nearly two times out of three. With 1,000 features and no signal, expect about 50 to pass.

This is how **p-hacking** happens, often without bad intent: try several analyses, slice the data different ways, report the one that "worked". The garden of forking paths produces false findings at an alarming rate.

## Controlling the family-wise error rate

The **family-wise error rate (FWER)** is the probability of *any* false positive among the $m$ tests.

- **Bonferroni:** test each hypothesis at $\alpha / m$. Simple and always valid, but conservative: with $m = 50$, each test needs $p < 0.001$.
- **Holm's step-down method:** sort the p-values $p_{(1)} \le \dots \le p_{(m)}$. Compare $p_{(1)}$ with $\alpha/m$, $p_{(2)}$ with $\alpha/(m-1)$, and so on, stopping at the first failure. It controls the same error rate as Bonferroni but always rejects at least as many hypotheses. There's little reason to prefer plain Bonferroni beyond its simplicity.

FWER control suits situations where a single false claim is costly: a drug approval, or a launch decision driven by one guardrail metric.

## Controlling the false discovery rate

When you screen many hypotheses and expect several real effects (genes, features, candidate metrics), insisting on *zero* false positives throws away too much. The **false discovery rate (FDR)** is the expected fraction of false positives among the hypotheses you reject. The **Benjamini–Hochberg (BH)** procedure controls it at level $q$:

1. Sort the p-values: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.
2. Find the largest $k$ with $p_{(k)} \le \dfrac{k}{m}\,q$.
3. Reject the hypotheses with the $k$ smallest p-values.

With $q = 0.1$, you accept that about 10% of your discoveries may be false, in exchange for far more power than Bonferroni. Try it below: add some real effects, then compare how many true and false discoveries each method makes.

:::widget multiple-testing
{}
:::

## Where this bites in machine learning

- **Test-set reuse.** Every time you evaluate a model on the test set and use the result to choose what to try next, you're running another test. After hundreds of rounds, a "state of the art" score can partly reflect luck on that particular test set. That's why benchmarks keep hidden test sets, and why you should keep a final holdout you touch once.
- **Hyperparameter searches.** The best of 200 configurations is optimistically biased: its validation score includes the luck of being chosen. Re-evaluate the winner on fresh data.
- **A/B tests with many metrics.** Pre-register one primary metric and a few guardrails. Treat the rest as exploratory, or correct for multiplicity.
- **Feature screening.** Testing thousands of features one by one needs FDR control, or cross-validated selection.

:::callout warning Peeking is multiple testing too
Checking an A/B test's p-value every day and stopping when it dips under 0.05 is a form of multiple testing over time. It inflates false positives badly. Fix the sample size in advance, or use sequential methods designed for continuous monitoring.
:::

:::exercise
id: stats-multiple-testing
title: Bonferroni, Holm and Benjamini–Hochberg
--- prompt
Write three functions that take an array of p-values and return a boolean NumPy array (same order as the input) marking which hypotheses are rejected:

- `bonferroni(p, alpha=0.05)`: reject when $p_i \le \alpha/m$.
- `holm(p, alpha=0.05)`: Holm's step-down procedure. Go through the sorted p-values; the $i$-th smallest (counting from 0) is compared with $\alpha/(m - i)$; stop at the first one that fails.
- `benjamini_hochberg(p, q=0.1)`: find the largest $k$ (counting from 1) with $p_{(k)} \le k q / m$ and reject the $k$ smallest.
--- starter
import numpy as np

def bonferroni(p, alpha=0.05):
    p = np.asarray(p, dtype=float)
    return p <= alpha


def holm(p, alpha=0.05):
    p = np.asarray(p, dtype=float)
    return p <= alpha


def benjamini_hochberg(p, q=0.1):
    p = np.asarray(p, dtype=float)
    return p <= q
--- solution
import numpy as np

def bonferroni(p, alpha=0.05):
    p = np.asarray(p, dtype=float)
    return p <= alpha / len(p)


def holm(p, alpha=0.05):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    reject = np.zeros(m, dtype=bool)
    for i, idx in enumerate(order):
        if p[idx] <= alpha / (m - i):
            reject[idx] = True
        else:
            break
    return reject


def benjamini_hochberg(p, q=0.1):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ok = p[order] <= np.arange(1, m + 1) * q / m
    reject = np.zeros(m, dtype=bool)
    if ok.any():
        k = np.nonzero(ok)[0].max() + 1
        reject[order[:k]] = True
    return reject
--- tests
import numpy as np
p = np.array([0.01, 0.04, 0.03, 0.005])
assert bonferroni(p).tolist() == [True, False, False, True], "With m = 4 the Bonferroni threshold is 0.0125"
assert holm(p).tolist() == [True, False, False, True], "Holm: 0.005 <= 0.0125, 0.01 <= 0.0167, then 0.03 > 0.025 stops"
assert holm([0.01, 0.02, 0.03]).tolist() == [True, True, True], "Holm can reject more than Bonferroni: 0.0167, 0.025, 0.05"
assert bonferroni([0.01, 0.02, 0.03]).tolist() == [True, False, False], "Bonferroni uses 0.05 / 3 for every test"
bh = benjamini_hochberg([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205], q=0.05)
assert bh.tolist() == [True, True, False, False, False, False, False, False], "Only the two smallest pass k q / m here"
bh2 = benjamini_hochberg([0.04, 0.01, 0.03, 0.02], q=0.05)
assert bh2.all(), "The largest p-value, 0.04, is under 4 x 0.05 / 4 = 0.05, so every hypothesis is rejected"
assert not benjamini_hochberg([0.5, 0.9, 0.7]).any(), "Nothing significant, nothing rejected"
--- hint
For both step procedures, work in sorted order with `order = np.argsort(p)` and write the decisions back with `reject[order[...]] = True`, so the output lines up with the input.
:::

:::quiz
Q: You run 20 independent tests at α = 0.05 and no effect is real. What is the probability of at least one false positive? (Two decimal places.)
= 0.64 ~ 0.01
E: 1 − 0.95²⁰ ≈ 0.64.

Q: With m = 50 tests and α = 0.05, what per-test threshold does Bonferroni use?
= 0.001
E: α / m = 0.05 / 50 = 0.001.

Q: What does the Benjamini–Hochberg procedure control?
+ The expected share of false discoveries
- The probability of making any false discovery
- The probability of missing a real effect
- The p-value of the best test after all the others
E: That's the false discovery rate: the expected proportion of false discoveries among the rejected hypotheses. Bonferroni and Holm control the family-wise error rate instead.

Q: A team picks the best of 200 model configurations by validation score. Why is that score optimistic?
+ The winner was selected partly for its lucky noise on that validation set
- Validation sets are always smaller than test sets
- Hyperparameters can't affect the score
- Because 200 is too few configurations
E: Selecting the maximum of many noisy scores biases it upwards. Re-evaluate the winner on untouched data.
:::
