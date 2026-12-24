---
topic: stat-learning
---

:::problem
id: sl-odds-ratio
title: Reading a Logistic Coefficient
difficulty: 1
tags: logistic regression, odds ratio
answer: exp(0.405)
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
In a logistic regression for subscription renewal, the coefficient on "has the annual plan" is 0.405. Holding everything else fixed, by what factor does having the annual plan multiply the odds of renewing?
--- hint
Coefficients add to the log odds.
--- solution
$e^{0.405} \approx 1.5$, so the odds are 50% higher. That's not the same as a 50% higher probability: going from odds of 1 (probability 0.5) to odds of 1.5 gives probability 0.6.
:::

:::problem
id: sl-odds-to-probability
title: From Odds Back to a Probability
difficulty: 2
tags: logistic regression, odds
answer: 1/3
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A customer's predicted probability of buying is 0.2. A feature with coefficient $\ln 2$ switches on for them, everything else unchanged. What is their new predicted probability?
--- hint
Convert 0.2 to odds, double them, and convert back.
--- solution
The odds are $0.2 / 0.8 = 0.25$; doubling gives 0.5; the probability is $0.5 / 1.5 = 1/3$. The same coefficient moves probabilities by different amounts depending on where they start, which is why logistic effects are best reported as odds ratios or as changes for specific customers.
:::

:::problem
id: sl-poisson-exposure
title: Counts with Different Exposure
difficulty: 2
tags: glm, poisson regression, offset
source: AIMLify
added: 0.5.0
--- prompt
You model the number of support tickets per customer account. Some accounts have been open for a month, others for three years. How should the model account for that?
--- choices
+ Use Poisson (or negative binomial) regression with a log link and the log of the months open as an offset, so the model describes tickets per month
- Add the months open as an ordinary feature in a linear regression on the counts
- Drop accounts open for less than a year
- Divide the counts by the months open and fit a logistic regression
--- hint
An account open three times as long should expect three times as many tickets, all else equal.
--- solution
With a log link, $\log E[\text{tickets}] = \log(\text{months}) + x^\top\beta$, so the expected count is proportional to exposure with a coefficient fixed at 1. Including months as an ordinary feature lets the model learn some other relationship, and linear regression on counts can predict negative numbers.
:::

:::problem
id: sl-overdispersion
title: Too Much Variance for Poisson
difficulty: 2
tags: glm, overdispersion, negative binomial
source: AIMLify
added: 0.5.0
--- prompt
After fitting a Poisson regression, the residual deviance is about four times the residual degrees of freedom. What's the problem, and what is a standard fix?
--- choices
+ The data are overdispersed (variance much larger than the mean), so the Poisson standard errors are too small; use a negative binomial or quasi-Poisson model
- The model is underfitting, so add more features until the deviance matches
- The counts must be log-transformed and fitted with linear regression
- Nothing: deviance is always larger than the degrees of freedom
--- hint
A Poisson model forces the variance to equal the mean.
--- solution
Under a well-specified Poisson model the residual deviance is roughly the residual degrees of freedom. A ratio of 4 means much more spread than Poisson allows, usually because of unmeasured differences between units. The coefficients may still be reasonable, but their standard errors are about $\sqrt{4} = 2$ times too small, so p-values are badly overconfident.
:::

:::problem
id: sl-deviance-test
title: Comparing Nested GLMs
difficulty: 3
tags: glm, deviance, likelihood ratio test
answer: exp(-4)
tolerance: 2%
source: AIMLify
added: 0.5.0
--- prompt
Adding two features to a logistic regression lowers its deviance from 120 to 112. Using the likelihood ratio test, what is the p-value? For a chi-square variable with 2 degrees of freedom, $P(X > x) = e^{-x/2}$.
--- hint
The drop in deviance is chi-square distributed with as many degrees of freedom as parameters added.
--- solution
The statistic is $120 - 112 = 8$ with 2 degrees of freedom, so $p = e^{-4} \approx 0.018$. The two features together improve the fit more than chance would explain. The deviance difference is twice the difference in log-likelihoods, which is why it follows a chi-square distribution for nested models.
:::

:::problem
id: sl-lda-or-logistic
title: LDA or Logistic Regression?
difficulty: 3
tags: lda, logistic regression, generative classifiers
source: AIMLify
added: 0.5.0
--- prompt
Both LDA and logistic regression produce a linear decision boundary. When does LDA tend to do better, and when is logistic regression the safer choice?
--- choices
+ LDA does better with little data when each class really is roughly Gaussian with a shared covariance, because it uses that assumption; logistic regression is safer when the assumption fails, for example with skewed or binary features or outliers
- LDA is always better, because it models more
- Logistic regression is always better, because it is discriminative
- They always give identical boundaries
--- hint
LDA models how each class generates its features; logistic regression only models the boundary.
--- solution
When the Gaussian assumption holds, LDA's estimates are more efficient: it needs less data for the same accuracy. When it doesn't, LDA can place the boundary badly, while logistic regression makes no assumption about the features' distribution. With plenty of data the difference usually shrinks, and logistic regression is the common default.
:::

:::problem
id: sl-qda-parameters
title: Counting QDA's Parameters
difficulty: 2
tags: qda, lda, parameter counting
answer: 3*10*11/2
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
QDA fits a separate covariance matrix for each class. With 10 features and 3 classes, how many covariance parameters does it estimate in total?
--- hint
A symmetric $p \times p$ matrix has $p(p+1)/2$ free entries.
--- solution
Each covariance matrix has $10 \times 11 / 2 = 55$ free entries, so QDA estimates $3 \times 55 = 165$, against 55 for LDA's single shared matrix. The count grows with the square of the number of features, which is why QDA needs much more data and why regularised versions shrink each class's covariance towards the shared one.
:::

:::problem
id: sl-aic-bic-disagree
title: When AIC and BIC Disagree
difficulty: 3
tags: model selection, aic, bic
source: AIMLify
added: 0.5.0
--- prompt
On 1,000 observations, model A has log-likelihood $-1000$ with 5 parameters and model B has $-995$ with 9 parameters. Using $\text{AIC} = 2k - 2\ln L$ and $\text{BIC} = k \ln n - 2\ln L$ (lower is better), which models do they choose?
--- choices
+ AIC prefers B and BIC prefers A
- Both prefer A
- Both prefer B
- AIC prefers A and BIC prefers B
--- hint
$\ln 1000 \approx 6.91$.
--- solution
AIC: A $= 10 + 2000 = 2010$, B $= 18 + 1990 = 2008$, so B. BIC: A $= 5 \times 6.91 + 2000 \approx 2034.5$, B $= 9 \times 6.91 + 1990 \approx 2052.2$, so A. The 4 extra parameters improve the log-likelihood by 5: enough for AIC, which charges 1 per parameter in log-likelihood terms, but not for BIC, which charges about 3.45 per parameter at this sample size.
:::

:::problem
id: sl-ridge-dof
title: Effective Degrees of Freedom of Ridge
difficulty: 3
tags: ridge regression, degrees of freedom, svd
answer: 16/20 + 4/8
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
The effective degrees of freedom of ridge regression are $\sum_j d_j^2 / (d_j^2 + \lambda)$, where $d_j$ are the singular values of the (centred) design matrix. With $d_1^2 = 16$, $d_2^2 = 4$ and $\lambda = 4$, what is it?
--- hint
Each direction contributes a number between 0 and 1.
--- solution
$16/20 + 4/8 = 0.8 + 0.5 = 1.3$. The strong direction keeps 80% of a full degree of freedom, while the weak one is shrunk to half. Ridge shrinks most in the directions where the data say least, and the effective degrees of freedom fall smoothly from 2 (at $\lambda = 0$) towards 0 as $\lambda$ grows.
:::

:::problem
id: sl-lasso-twins
title: Lasso with Twin Features
difficulty: 3
tags: lasso, elastic net, correlated features
source: AIMLify
added: 0.5.0
--- prompt
Two features are almost identical copies of each other, and both are related to the target. What does the lasso tend to do with them, and what is the usual alternative?
--- choices
+ It tends to keep one and set the other to zero, somewhat arbitrarily; the elastic net, which adds a ridge penalty, tends to share the weight between them
- It always keeps both with equal weights
- It always drops both
- It fails to converge
--- hint
For the lasso, putting all the weight on one twin costs the same L1 penalty as splitting it.
--- solution
With an L1 penalty, any split of the weight between identical features has the same penalty and the same fit, so which one survives depends on small differences in the data. The choice can flip between resamples, which matters if you interpret the selected features. Adding an L2 term makes equal splitting strictly cheaper, so the elastic net keeps groups of correlated features together.
:::

:::problem
id: sl-one-se-choice
title: Applying the One-Standard-Error Rule
difficulty: 2
tags: cross-validation, model selection, regularisation
source: AIMLify
added: 0.5.0
--- prompt
Cross-validated error for four penalty strengths (larger $\lambda$ means a simpler model): $\lambda = 0.01$: 0.200 (standard error 0.010); $\lambda = 0.1$: 0.195 (0.010); $\lambda = 1$: 0.203 (0.011); $\lambda = 10$: 0.240 (0.012). Which $\lambda$ does the one-standard-error rule choose?
--- choices
+ $\lambda = 1$
- $\lambda = 0.1$
- $\lambda = 0.01$
- $\lambda = 10$
--- hint
Find the best error, add its standard error, and pick the simplest model under that line.
--- solution
The best error is 0.195 with standard error 0.010, so the line is 0.205. The simplest model under it is $\lambda = 1$ at 0.203. Its error is statistically indistinguishable from the best, and a simpler model is usually more stable and easier to explain.
:::

:::problem
id: sl-spline-basis
title: How Many Parameters in a Cubic Spline?
difficulty: 2
tags: splines, basis functions
answer: 4 + 4
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
A cubic regression spline has 4 interior knots. At each knot, the two pieces that meet must agree in value, slope and second derivative. Including the intercept, how many parameters does it have?
--- hint
Count the parameters of 5 separate cubics, then subtract 3 constraints per knot.
--- solution
Five cubic pieces have $5 \times 4 = 20$ parameters, and each of the 4 knots imposes 3 constraints, leaving $20 - 12 = 8$. The same count for any number of knots $K$ gives $4(K + 1) - 3K = K + 4$. A natural spline, which is linear beyond the boundary knots, has 4 fewer.
:::

:::problem
id: sl-smoothing-extremes
title: The Two Extremes of a Smoothing Spline
difficulty: 2
tags: smoothing splines, regularisation
source: AIMLify
added: 0.5.0
--- prompt
A smoothing spline minimises $\sum_i (y_i - f(x_i))^2 + \lambda \int f''(x)^2\,dx$. What does it become as $\lambda \to 0$ and as $\lambda \to \infty$?
--- choices
+ As $\lambda \to 0$ it interpolates the data; as $\lambda \to \infty$ it becomes the least-squares straight line
- As $\lambda \to 0$ it becomes a straight line; as $\lambda \to \infty$ it interpolates
- It becomes a constant in both cases
- It doesn't depend on $\lambda$
--- hint
Which functions have zero second derivative?
--- solution
With no penalty, the best fit passes through every point. With an infinite penalty, any curvature costs infinitely much, so only straight lines are allowed, and the best one is the least-squares line. Cross-validation, or the generalised version that's cheap to compute, picks a $\lambda$ in between.
:::

:::problem
id: sl-gam-why
title: Why Choose a GAM?
difficulty: 2
tags: gam, interpretability
source: AIMLify
added: 0.5.0
--- prompt
A credit team needs a model that regulators can inspect, but the relationships between features and risk are clearly not straight lines. Why is a generalised additive model a good fit?
--- choices
+ Each feature gets its own smooth curve, which can be plotted and checked, while the model stays additive and easy to explain
- It captures every interaction automatically
- It's always more accurate than gradient boosting
- It needs no tuning
--- hint
What can you show a regulator about each feature?
--- solution
A GAM models the log odds as a sum of smooth functions, one per feature, so each feature's effect is a curve you can plot, check for sense (risk should rise with missed payments) and constrain if needed. Interactions aren't included unless you add them, which keeps the model readable at some cost in accuracy.
:::

:::problem
id: sl-cox-hazard-ratio
title: A Hazard Ratio from a Cox Model
difficulty: 2
tags: survival analysis, cox model, hazard ratio
answer: exp(0.693)
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A Cox proportional hazards model for churn gives a coefficient of 0.693 for "pays monthly rather than yearly". What does that mean?
--- hint
The hazard ratio is $e^\beta$.
--- solution
$e^{0.693} \approx 2$: at any moment, a monthly payer who hasn't churned yet is about twice as likely to churn soon as a comparable yearly payer. The model assumes this ratio is constant over time (proportional hazards). Plot the scaled Schoenfeld residuals, or compare Kaplan–Meier curves, to check.
:::

:::problem
id: sl-censoring-bias
title: The Average Lifetime of Churned Customers
difficulty: 2
tags: survival analysis, censoring, bias
source: AIMLify
added: 0.5.0
--- prompt
To estimate how long customers stay, an analyst averages the tenure of every customer who has churned so far. What is wrong with that?
--- choices
+ It ignores customers who haven't churned yet, who are the longer-lived ones, so the estimate is biased low
- Nothing: churned customers give the true lifetime
- It's biased high, because long-lived customers churn more
- It should use the median instead, which fixes the problem
--- hint
Which customers are missing from the average?
--- solution
Customers still active are censored: their lifetimes are at least as long as their current tenure, and they're disproportionately the loyal ones. Leaving them out biases the estimate low, especially for a young business where most customers haven't had time to churn. Kaplan–Meier estimates use the censored customers' partial information correctly.
:::

:::problem
id: sl-mnar-income
title: Missing Incomes
difficulty: 2
tags: missing data, mnar, imputation
source: AIMLify
added: 0.5.0
--- prompt
In a survey, people with very high incomes are much more likely to leave the income question blank. Which kind of missingness is this, and what does it mean for imputation?
--- choices
+ Missing not at random: whether income is missing depends on the income itself, so imputing from the observed data will underestimate high incomes
- Missing completely at random, so dropping incomplete rows is fine
- Missing at random, so imputation from other variables removes all bias
- It isn't missing data, because the question was optional
--- hint
Does the chance of a blank depend on the value that's missing?
--- solution
When missingness depends on the missing value itself, no method using only the observed data can fully correct it. Imputation fills blanks with values typical of those who answered, which are lower. The options are to collect extra information about non-responders, model the missingness explicitly with assumptions, and report how sensitive the conclusions are to those assumptions.
:::

:::problem
id: sl-missingness-signal
title: When Missingness Is a Feature
difficulty: 3
tags: missing data, missing indicators, production
source: AIMLify
added: 0.5.0
--- prompt
In a loan dataset, applicants who left "employer" blank default far more often. You add a missing-value indicator and the model improves. What should you watch out for in production?
--- choices
+ The indicator learns how data happened to be collected; if a form change or a broken pipeline changes which values are missing, predictions shift, so monitor missingness rates
- Nothing: the indicator is a stable feature
- Missing indicators always cause leakage
- The indicator should be removed, because missingness never carries information
--- hint
What would happen if a new app version made the field optional?
--- solution
Informative missingness is real signal, but it depends on the collection process. A pipeline bug that blanks the field for everyone, or a redesigned form, makes the model treat good applicants as risky. Track missingness rates per feature alongside other drift metrics, and alert when they move.
:::

:::problem
id: sl-code-kaplan-meier
title: The Kaplan–Meier Estimator
difficulty: 3
tags: survival analysis, kaplan-meier, numpy
source: AIMLify
added: 0.5.0
--- prompt
Write `kaplan_meier(times, events)`. `times` holds each customer's tenure and `events` is 1 if they churned at that time and 0 if they were still active (censored). Return two lists: the distinct times at which at least one churn happened, in increasing order, and the estimated survival just after each of those times,
$$\hat S(t) = \prod_{t_i \le t} \left(1 - \frac{d_i}{n_i}\right),$$
where $d_i$ is the number of churns at $t_i$ and $n_i$ the number of customers still at risk just before $t_i$ (tenure at least $t_i$).
--- starter
import numpy as np

def kaplan_meier(times, events):
    # TODO: this ignores censoring
    times = np.asarray(times)
    events = np.asarray(events)
    ts = sorted(set(times[events == 1].tolist()))
    n = len(times)
    surv = [float(np.mean(times > t)) for t in ts]
    return ts, surv
--- reference
import numpy as np

def kaplan_meier(times, events):
    times = np.asarray(times, dtype=float)
    events = np.asarray(events)
    ts, surv, s = [], [], 1.0
    for t in sorted(set(times[events == 1].tolist())):
        at_risk = int(np.sum(times >= t))
        d = int(np.sum((times == t) & (events == 1)))
        s *= 1 - d / at_risk
        ts.append(t)
        surv.append(s)
    return ts, surv
--- tests
import numpy as np
ts, s = kaplan_meier([1, 2, 2, 3, 4, 5], [1, 1, 0, 1, 0, 1])
assert ts == [1, 2, 3, 5], "Only times with at least one churn"
expected = [5 / 6, 5 / 6 * 4 / 5, 5 / 6 * 4 / 5 * 2 / 3, 0.0]
assert np.allclose(s, expected), "Customers censored at time 2 are still at risk at time 2, then leave the risk set"
ts, s = kaplan_meier([3, 3, 3], [0, 0, 0])
assert ts == [] and s == [], "No churns, no steps"
ts, s = kaplan_meier([1, 1, 2, 2], [1, 1, 1, 1])
assert np.allclose(s, [0.5, 0.0]), "Without censoring it is the empirical survival function"
ts, s = kaplan_meier([33, 16, 9, 20], [1, 1, 1, 0])
assert ts == [9, 16, 33] and np.allclose(s, [3 / 4, 1 / 2, 0]), "Return the times in increasing order, whatever order the customers come in"
--- hint
At each churn time, the number at risk counts every customer whose tenure is at least that time, including those censored at exactly that time.
--- hint
Multiply the running survival by $1 - d/n$ at each churn time.
--- solution
The estimator only steps down at churn times, and censored customers count in the risk set up to their censoring time, then drop out without causing a step. That's how it uses partial information: a customer censored at 2 tells us they survived past 1 and 2. The naive "share of customers whose tenure exceeds $t$" treats censored customers as churned and is biased low.
:::

:::problem
id: sl-code-ridge-intercept
title: Ridge Without Penalising the Intercept
difficulty: 3
tags: ridge regression, numpy, linear models
source: AIMLify
added: 0.5.0
--- prompt
Write `ridge_fit(X, y, lam)`, which returns `(w, b)` minimising $\lVert y - Xw - b \rVert^2 + \lambda \lVert w \rVert^2$. The intercept $b$ must **not** be penalised. Centre `X` and `y`, solve $(X_c^\top X_c + \lambda I) w = X_c^\top y_c$, then recover $b = \bar y - \bar x^\top w$.
--- starter
import numpy as np

def ridge_fit(X, y, lam):
    # TODO: this penalises the intercept too
    Xb = np.column_stack([X, np.ones(len(X))])
    coef = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ y)
    return coef[:-1], float(coef[-1])
--- reference
import numpy as np

def ridge_fit(X, y, lam):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc)
    return w, float(ym - xm @ w)
--- tests
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(50, 3))
y = X @ np.array([1.0, -2.0, 0.5]) + 7.0 + rng.normal(scale=0.1, size=50)
w, b = ridge_fit(X, y, 0.0)
coef = np.linalg.lstsq(np.column_stack([X, np.ones(50)]), y, rcond=None)[0]
assert np.allclose(w, coef[:3]) and abs(b - coef[3]) < 1e-9, "With lam = 0 it is ordinary least squares"
w1, b1 = ridge_fit(X, y, 5.0)
w2, b2 = ridge_fit(X, y + 100.0, 5.0)
assert np.allclose(w1, w2) and abs((b2 - b1) - 100.0) < 1e-9, "Shifting y must only shift the intercept"
w, b = ridge_fit(X, y, 1e9)
assert np.allclose(w, 0, atol=1e-6) and abs(b - y.mean()) < 1e-6, "A huge penalty leaves only the mean"
from sklearn.linear_model import Ridge
model = Ridge(alpha=5.0).fit(X + 3, y)
w, b = ridge_fit(X + 3, y, 5.0)
assert np.allclose(w, model.coef_) and abs(b - model.intercept_) < 1e-8, "Should match scikit-learn's Ridge, even when the features aren't centred"
--- hint
Penalising $b$ pulls predictions towards 0, which depends on where the target's zero happens to be.
--- solution
Centring removes the intercept from the penalised problem: after centring, the best intercept is 0, and the original one is recovered from the means. If the intercept is penalised, the fit depends on where the target's zero is (measuring temperature in Kelvin instead of Celsius would change the slopes), which is almost never wanted. Libraries such as scikit-learn handle this for you with `fit_intercept=True`.
:::

:::problem
id: sl-assist-cindex
title: The Assistant's Concordance Index
difficulty: 3
tags: survival analysis, concordance, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for `concordance_index(times, events, risk)`, Harrell's C for a churn model. A pair of customers $(i, j)$ is comparable when customer $i$ churned (`events[i] == 1`) and customer $j$'s tenure is longer than $i$'s. The pair is concordant when the model gave $i$ the higher risk; ties in risk count as half. C is the share of comparable pairs that are concordant.

The draft runs, but it has two bugs. Find and fix them.
--- assistant
def concordance_index(times, events, risk):
    num, den = 0.0, 0
    n = len(times)
    for i in range(n):
        for j in range(n):
            if times[j] > times[i]:
                den += 1
                if risk[i] > risk[j]:
                    num += 1
    return num / den
--- reference
def concordance_index(times, events, risk):
    num, den = 0.0, 0
    n = len(times)
    for i in range(n):
        if not events[i]:
            continue
        for j in range(n):
            if times[j] > times[i]:
                den += 1
                if risk[i] > risk[j]:
                    num += 1
                elif risk[i] == risk[j]:
                    num += 0.5
    return num / den
--- tests
times = [2, 4, 6, 8]
events = [1, 0, 1, 1]
assert concordance_index(times, events, [0.9, 0.1, 0.5, 0.2]) == 1.0, "A censored customer can't anchor a pair: we don't know when they churn"
assert concordance_index(times, events, [0.5, 0.5, 0.5, 0.5]) == 0.5, "Ties in risk count as half"
assert concordance_index([1, 2, 3], [1, 1, 1], [0.1, 0.2, 0.3]) == 0.0, "A model that ranks backwards scores 0"
--- hint
If customer $i$ was censored at time 4, do we know whether they churned before customer $j$ did at time 6?
--- hint
A model that gives everyone the same score should get 0.5, like a coin flip.
--- solution
Two bugs:

1. **Censored customers anchor pairs.** If $i$ was still active when observed, we don't know that they churn before $j$, so the pair says nothing about the ranking. Including it penalises the model for "wrong" orderings that may be right. Skip $i$ unless `events[i]` is 1.
2. **Ties count as zero.** A constant model would score 0 instead of 0.5. Counting ties as half makes 0.5 the score of an uninformative model.

C is the survival analogue of the area under the ROC curve: the probability that the model ranks a random comparable pair correctly.
:::
