---
id: statistical-learning
title: Statistical Learning
description: GLMs, discriminant analysis, model selection, splines, survival and missing data: the statistician's side of ML.
icon: ChartSpline
---

Q: Generalised linear model in one line
A: A linear predictor $\eta = x^\top\beta$, a link function $g$ with $g(\E[y \mid x]) = \eta$, and a response distribution from the exponential family. Linear, logistic and Poisson regression are all GLMs.

Q: Interpreting a logistic regression coefficient
A: A one-unit increase in $x_j$ multiplies the **odds** by $e^{\beta_j}$, holding the other features fixed. The change in probability depends on where you start.

Q: Poisson regression with an exposure offset
A: Use a log link and add $\log(\text{exposure})$ as a fixed term, so $\E[y] = \text{exposure} \times e^{x^\top\beta}$ and the coefficients act on the rate, not the raw count.

Q: Overdispersion
A: Count data whose variance exceeds its mean, breaking the Poisson assumption. Standard errors come out too small; use a negative binomial or quasi-Poisson model.

Q: Deviance
A: Twice the gap in log-likelihood between the saturated model and yours. For nested GLMs, the drop in deviance is roughly chi-squared, with degrees of freedom equal to the number of added parameters.

Q: LDA versus logistic regression
A: LDA models each class as a Gaussian with a shared covariance, giving a linear boundary; it's efficient when that holds and samples are small. Logistic regression models $P(y \mid x)$ directly and is more robust when the classes aren't Gaussian.

Q: QDA
A: Like LDA, but each class gets its own covariance, so boundaries are quadratic. It needs $K \cdot d(d + 1)/2$ covariance parameters for $K$ classes, so it overfits in high dimensions.

Q: AIC versus BIC
A: Both penalise the log-likelihood by the number of parameters $k$: AIC $= 2k - 2\ln L$ and BIC $= k\ln n - 2\ln L$. BIC's penalty grows with $n$, so it picks smaller models; AIC targets prediction.

Q: Effective degrees of freedom of ridge regression
A: $\sum_j d_j^2 / (d_j^2 + \lambda)$, where $d_j$ are the singular values of $X$. It falls smoothly from $p$ at $\lambda = 0$ towards 0 as $\lambda$ grows.

Q: Lasso with correlated features
A: It tends to keep one feature of a correlated group, somewhat arbitrarily, and zero the rest. Elastic net adds an L2 term that spreads the weight across the group.

Q: The one-standard-error rule
A: Pick the simplest model whose cross-validated error is within one standard error of the best. It trades a little estimated accuracy for stability and interpretability.

Q: Cubic regression spline with $K$ knots
A: A piecewise cubic with continuous first and second derivatives at the knots, using $K + 4$ basis functions (intercept included). Natural splines are linear beyond the boundary knots, which tames the ends.

Q: Smoothing spline
A: The $f$ minimising $\sum_i (y_i - f(x_i))^2 + \lambda \int f''(t)^2\,dt$. $\lambda = 0$ interpolates and $\lambda \to \infty$ gives the least-squares line. The solution is a natural cubic spline with knots at the data points.

Q: Generalised additive model (GAM)
A: $g(\E[y]) = \beta_0 + \sum_j f_j(x_j)$, with each $f_j$ a smooth function. Flexible shapes per feature that you can still plot and read, but no interactions unless you add them.

Q: Censoring in survival data
A: For some subjects we only know the event hadn't happened by the end of follow-up. Dropping them, or treating their last time as an event time, biases the estimates; survival methods use them correctly.

Q: Kaplan–Meier estimator
A: $\hat S(t) = \prod_{t_i \le t} (1 - d_i / n_i)$, where $d_i$ events happen among the $n_i$ subjects still at risk at time $t_i$. Censored subjects leave the risk set without counting as events.

Q: Cox proportional hazards model
A: $h(t \mid x) = h_0(t)\,e^{x^\top\beta}$: an unspecified baseline hazard times a covariate effect that's constant over time. $e^{\beta_j}$ is a hazard ratio; check that the hazards really are proportional.

Q: Concordance index (C-index)
A: The share of comparable pairs whose predicted risks are ordered the same way as their observed survival times. 0.5 is random and 1 is perfect: the AUC idea adapted to censored data.

Q: MCAR, MAR and MNAR
A: Missing completely at random (unrelated to anything), at random (explained by observed variables), and not at random (depends on the missing value itself). Multiple imputation handles MAR; MNAR needs assumptions about why values are missing.

Q: Why add a missingness indicator?
A: Whether a value is missing can itself predict the target (a skipped income field, a test that wasn't ordered). An indicator lets the model use that, alongside the imputed value.
