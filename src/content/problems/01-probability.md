---
topic: probability
---

:::problem
id: prob-spam-filter
title: Trusting the Spam Filter
difficulty: 1
tags: bayes, conditional probability
answer: 0.2*0.95/(0.2*0.95 + 0.8*0.04)
tolerance: 0.5%
source: AIMLify
--- prompt
20% of incoming email is spam. A filter flags 95% of spam and, wrongly, 4% of legitimate email. An email is flagged. What is the probability it really is spam?
--- hint
Use Bayes' rule: $P(\text{spam} \mid \text{flag}) = P(\text{flag} \mid \text{spam})P(\text{spam}) / P(\text{flag})$.
--- hint
$P(\text{flag}) = 0.2 \times 0.95 + 0.8 \times 0.04$.
--- solution
$$\begin{aligned} P(\text{spam} \mid \text{flag}) &= \frac{0.2 \times 0.95}{0.2 \times 0.95 + 0.8 \times 0.04} \\[0.8em] &= \frac{0.19}{0.222} \approx 0.856. \end{aligned}$$
About one flagged email in seven is legitimate, even though the filter only misfires on 4% of good mail, because good mail is four times as common as spam.
:::

:::problem
id: prob-rare-disease-precision
title: The 99% Accurate Classifier
difficulty: 2
tags: bayes, precision, base rates
answer: 0.001*0.99/(0.001*0.99 + 0.999*0.01)
tolerance: 1%
source: Classic
--- prompt
A classifier detects a condition with 99% sensitivity (recall) and 99% specificity. The condition affects 0.1% of the people screened. What fraction of positive predictions are correct (the precision)?
--- hint
Imagine 100,000 people. How many have the condition, and how many healthy people are flagged by mistake?
--- solution
Out of 100,000 people, 100 have the condition and 99 are caught. Of the 99,900 healthy people, 1% (999) are flagged. Precision is
$$\frac{99}{99 + 999} \approx 0.090.$$
Only about 9% of positives are real. At very low prevalence, specificity dominates precision, which is why screening systems need follow-up tests and why precision–recall metrics matter for rare classes.
:::

:::problem
id: prob-hash-collisions
title: Collisions in the Hashing Trick
difficulty: 2
tags: birthday problem, expectation, feature hashing
answer: 2000*1999/2/1e6
tolerance: 1%
source: AIMLify
--- prompt
You hash 2,000 distinct feature values into 1,000,000 buckets, each value landing in a uniformly random bucket independently. What is the expected number of **pairs** of values that collide (share a bucket)?
--- hint
Use linearity of expectation over all pairs.
--- solution
There are $\binom{2000}{2} = 1{,}999{,}000$ pairs, and each pair collides with probability $10^{-6}$. By linearity of expectation the expected number of colliding pairs is
$$\frac{1{,}999{,}000}{10^6} \approx 2.0.$$
This is the birthday problem: collisions appear far sooner than intuition suggests, which matters for feature hashing and for ID-based embedding tables.
:::

:::problem
id: prob-coupon-classes
title: Seeing Every Class
difficulty: 2
tags: coupon collector, expectation
answer: 10*(1 + 1/2 + 1/3 + 1/4 + 1/5 + 1/6 + 1/7 + 1/8 + 1/9 + 1/10)
tolerance: 0.5%
source: Classic
--- prompt
A dataset has 10 equally common classes, and you draw examples uniformly at random, one at a time. What is the expected number of draws until you have seen every class at least once?
--- hint
After seeing $k$ classes, each draw shows a new class with probability $(10 - k)/10$. How long does that take on average?
--- solution
Waiting for the $(k+1)$-th new class is geometric with success probability $(10 - k)/10$, taking $10/(10 - k)$ draws on average. Summing:
$$10\left(1 + \tfrac12 + \dots + \tfrac1{10}\right) = 10 H_{10} \approx 29.3.$$
This is the coupon collector problem; for $n$ classes it grows like $n \ln n$.
:::

:::problem
id: prob-dropout-count
title: How Many Units Survive Dropout?
difficulty: 1
tags: binomial, dropout
answer: sqrt(500*0.8*0.2)
tolerance: 0.5%
source: AIMLify
--- prompt
A layer has 500 units and dropout keeps each unit independently with probability 0.8. What is the **standard deviation** of the number of units kept on a forward pass?
--- hint
The count is binomial.
--- solution
The count is $\text{Binomial}(500, 0.8)$ with mean $400$ and variance $np(1 - p) = 500 \times 0.8 \times 0.2 = 80$, so the standard deviation is $\sqrt{80} \approx 8.9$ units.
:::

:::problem
id: prob-multiple-testing
title: A Hundred Useless Features
difficulty: 1
tags: multiple testing, significance
answer: 1 - 0.95^100
tolerance: 0.5%
source: AIMLify
--- prompt
You test 100 candidate features for association with the target, each at significance level 0.05. In truth, none of them is related to the target, and the tests are independent. What is the probability that at least one feature looks significant?
--- hint
Compute the probability that none does.
--- solution
$$1 - 0.95^{100} \approx 0.994.$$
You're almost guaranteed a false discovery. Corrections such as Bonferroni (test each at $0.05/100$) or controlling the false discovery rate (Benjamini–Hochberg) exist for exactly this reason, and the same trap applies to trying many model variants on one test set.
:::

:::problem
id: prob-laplace-smoothing
title: Zero Clicks So Far
difficulty: 1
tags: estimation, smoothing, bayes
answer: 1/7
tolerance: 0.5%
source: AIMLify
--- prompt
A new ad has been shown 5 times with 0 clicks. The maximum-likelihood estimate of its click-through rate is 0, which would stop it ever being shown again. Using Laplace smoothing (equivalently, the posterior mean with a uniform Beta(1, 1) prior), what is the estimate?
--- hint
The posterior after $k$ successes in $n$ trials with a Beta(1, 1) prior is Beta$(1 + k, 1 + n - k)$.
--- solution
The posterior is $\text{Beta}(1, 6)$, whose mean is $\frac{1}{1 + 6} = \frac17 \approx 0.14$. Laplace smoothing $(k + 1)/(n + 2)$ gives the same number. Smoothed estimates keep new items from being written off by a few unlucky impressions.
:::

:::problem
id: prob-bootstrap-coverage
title: Who's in the Bootstrap Sample?
difficulty: 2
tags: bootstrap, limits, random forests
answer: 1 - (1 - 1/1000)^1000
tolerance: 0.5%
source: Classic
--- prompt
A bootstrap sample draws 1,000 examples **with replacement** from a dataset of 1,000. What is the probability that a particular example appears at least once?
--- hint
Each draw misses that example with probability $1 - 1/1000$.
--- solution
$$1 - \left(1 - \tfrac{1}{1000}\right)^{1000} \approx 1 - e^{-1} \approx 0.632.$$
So each bootstrap sample contains about 63% of the distinct examples. In a random forest, the remaining 37% are the "out-of-bag" examples, which give a free validation estimate for each tree.
:::

:::problem
id: prob-random-search
title: Why Random Search Works
difficulty: 2
tags: hyperparameter search, probability
answer: 1 - 0.95^60
tolerance: 0.5%
source: Bergstra and Bengio (2012)
--- prompt
You run random hyperparameter search with 60 independent trials. What is the probability that at least one trial lands in the best 5% of the search space (by validation score)?
--- hint
Each trial misses the top 5% with probability 0.95.
--- solution
$$1 - 0.95^{60} \approx 0.954.$$
Sixty random trials find a top-5% configuration about 95% of the time, regardless of how many hyperparameters there are. This simple argument is why random search is a strong baseline and often beats grid search, which wastes trials on unimportant dimensions.
:::

:::problem
id: prob-ensemble-variance
title: How Much Does an Ensemble Help?
difficulty: 3
tags: variance, correlation, ensembles
answer: 0.5 + 0.5/5
tolerance: 0.5%
source: AIMLify
--- prompt
Five models each make errors with variance $\sigma^2$, and the errors of any two models have correlation $\rho = 0.5$. You average their predictions. What is the variance of the averaged error, as a fraction of $\sigma^2$?
--- hint
$\operatorname{Var}\big(\tfrac1n\sum X_i\big) = \frac{1}{n^2}\Big(\sum_i \operatorname{Var}(X_i) + \sum_{i \ne j}\operatorname{Cov}(X_i, X_j)\Big)$.
--- solution
$$\begin{aligned} \operatorname{Var}(\bar X) &= \frac{1}{n^2}\big(n\sigma^2 + n(n-1)\rho\sigma^2\big) \\[0.8em] &= \rho\sigma^2 + \frac{1-\rho}{n}\sigma^2. \end{aligned}$$
With $\rho = 0.5$ and $n = 5$: $0.5 + 0.1 = 0.6$. However many models you add, the variance never falls below $\rho\sigma^2$, which is why ensembles work best when their members are diverse (low correlation), as random forests achieve with bootstrapping and feature subsampling.
:::

:::problem
id: prob-p-value-meaning
title: What a p-value Says
difficulty: 1
tags: hypothesis testing, interpretation
source: Classic
--- prompt
An A/B test of a new ranking model reports $p = 0.03$ for the difference in click-through rate. Which statement is correct?
--- choices
- There is a 3% probability that the new model is no better.
- There is a 97% probability that the new model is better.
+ If the models truly performed the same, a difference at least this large would appear about 3% of the time.
- The new model improves click-through by 3%.
--- hint
A p-value is computed assuming the null hypothesis is true.
--- solution
The p-value is the probability, **under the null hypothesis** of no difference, of observing a result at least as extreme as the one seen. It is not the probability that the null is true, and it says nothing about the size of the effect. Report the effect size with a confidence interval alongside it.
:::

:::problem
id: prob-distinct-classes-batch
title: Classes in a Mini-Batch
difficulty: 3
tags: expectation, indicators, batching
answer: 10*(1 - 0.9^32)
tolerance: 0.5%
source: AIMLify
--- prompt
A mini-batch of 32 examples is drawn uniformly at random, with replacement, from a dataset with 10 equally common classes. What is the expected number of **distinct** classes in the batch?
--- hint
Use an indicator for each class: what's the probability a given class is missing from the batch?
--- solution
A given class is missing with probability $0.9^{32} \approx 0.034$, so it appears with probability $1 - 0.9^{32}$. By linearity of expectation, the expected number of distinct classes is
$$10\left(1 - 0.9^{32}\right) \approx 9.66.$$
Most batches contain nearly every class, but about one batch in three misses at least one, which matters for losses or metrics computed per batch.
:::
