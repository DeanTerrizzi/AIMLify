---
id: probability-stats
title: Probability & Statistics for ML
description: Bayes, distributions, estimation and testing: the statistics interviewers expect you to know cold.
icon: Dices
---

Q: State Bayes' theorem.
A: $$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$ Posterior equals likelihood times prior, normalised by the evidence.

Q: Linearity of expectation
A: $\E[X + Y] = \E[X] + \E[Y]$, always, **even when $X$ and $Y$ are dependent**. Combined with indicator variables it solves many counting puzzles.

Q: Variance of a sum
A: $\Var(X + Y) = \Var(X) + \Var(Y) + 2\Cov(X, Y)$. For independent variables the covariance term vanishes.

Q: Variance of the average of $n$ variables, each with variance $\sigma^2$ and pairwise correlation $\rho$
A: $\rho\sigma^2 + \frac{1 - \rho}{n}\sigma^2$. Averaging can never push it below $\rho\sigma^2$: why diverse ensembles help.

Q: Mean and variance of a Bernoulli($p$) and a Binomial($n, p$)
A: Bernoulli: mean $p$, variance $p(1 - p)$. Binomial: mean $np$, variance $np(1 - p)$.

Q: What does the central limit theorem say?
A: The average of many independent, finite-variance variables is approximately normal, with standard error $\sigma/\sqrt n$, whatever the original distribution.

Q: Maximum likelihood estimation
A: Choose the parameters that make the observed data most probable: maximise $\sum_i \log p(x_i \mid \theta)$. Minimising cross-entropy loss is MLE for a classifier.

Q: MLE versus MAP
A: MAP adds a log-prior: maximise $\log p(D \mid \theta) + \log p(\theta)$. A Gaussian prior gives L2 regularisation; a Laplace prior gives L1.

Q: Beta–Binomial update
A: Prior $\text{Beta}(\alpha, \beta)$ plus $k$ successes in $n$ trials gives posterior $\text{Beta}(\alpha + k, \beta + n - k)$, with mean $\frac{\alpha + k}{\alpha + \beta + n}$.

Q: What is a p-value?
A: The probability, **assuming the null hypothesis is true**, of a result at least as extreme as the one observed. Not the probability that the null is true.

Q: Type I and type II errors
A: Type I: a false positive (rejecting a true null), rate $\alpha$. Type II: a false negative (missing a real effect), rate $\beta$. Power is $1 - \beta$.

Q: Standard error of a proportion
A: $\sqrt{p(1 - p)/n}$. At $p = 0.5$ with $n = 400$ it's 2.5 percentage points.

Q: Rule-of-thumb sample size per A/B variant (80% power, 5% significance)
A: $n \approx 16\,\sigma^2/\delta^2$; for a conversion rate, $16\,p(1-p)/\delta^2$. Halving the detectable effect $\delta$ quadruples $n$.

Q: The multiple comparisons problem
A: Testing many hypotheses at $\alpha = 0.05$ produces false positives by chance: with 100 null tests, $1 - 0.95^{100} \approx 99\%$ chance of at least one. Use Bonferroni or false-discovery-rate control.

Q: Simpson's paradox
A: A trend that holds within every subgroup reverses when the groups are combined, because group sizes differ between the things compared. Randomisation, or comparing within strata, avoids it.

Q: Bootstrap
A: Resample the data with replacement many times and recompute a statistic to estimate its sampling distribution, giving confidence intervals without formulas. Each resample contains about 63% of the distinct points.
