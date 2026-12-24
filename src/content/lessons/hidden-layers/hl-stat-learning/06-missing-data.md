---
id: missing-data
title: Missing Data
summary: Why values are missing matters more than how many. MCAR, MAR and MNAR; complete-case analysis; mean, regression and multiple imputation; missing indicators; and missing data in production.
minutes: 22
xp: 85
tags: statistical learning, missing data, imputation, data quality
added: 0.5.0
---

Real datasets have holes: survey questions skipped, sensors offline, fields added to a form halfway through the year. The tempting fixes, deleting incomplete rows or filling in the average, are sometimes fine and sometimes badly wrong. Which one you're in depends on **why** the values are missing.

## Three kinds of missingness

Statisticians use three categories, from most to least benign:

- **Missing completely at random (MCAR).** Missingness has nothing to do with any value, observed or not. A sensor drops readings because of random radio interference. The complete rows are a random sample of all rows.
- **Missing at random (MAR).** Missingness depends only on things you *observe*. Older patients miss a blood test more often, and you know everyone's age. Within each age, the missing values look like the observed ones.
- **Missing not at random (MNAR).** Missingness depends on the missing value itself, even after accounting for everything you observe. High earners skip the income question *because* their income is high. The data alone can't tell you what you're missing.

The name "MAR" is confusing (it isn't random in everyday terms), so remember it as **"missing, but explainable by observed data"**.

You can't prove MAR from the data, because the evidence you'd need is the missing values themselves. You argue for it from how the data was collected, and you test how sensitive your conclusions are to the assumption.

## Deleting incomplete rows

**Complete-case analysis** (listwise deletion) is the default in many tools.

- Under **MCAR** it's unbiased, but it wastes data. With 20 features each missing 5% of values independently, only about 36% of rows are complete.
- Under **MAR** or **MNAR** it can be biased, because the complete rows are no longer representative. In the examples above, the remaining rows contain too few older patients, or too few high earners.

## Simple imputation and its side effects

**Mean or median imputation** fills each gap with the column's average. It keeps every row, but it:

- shrinks the variance, because many values are now identical;
- weakens correlations, because the filled values ignore everything else about the row;
- is biased under MAR: in the blood-test example, the observed average comes mostly from younger patients, so it's wrong for exactly the people whose values are missing.

**Regression imputation** predicts each missing value from the other features. Under MAR that removes the bias in the mean, and it preserves relationships between features. But every imputed point sits exactly on the regression line, with none of the real scatter around it. The imputed column's variance is *understated*, its correlations with the other features are *overstated*, and any standard error computed afterwards is too small: the analysis treats guesses as if they were measurements. **Stochastic regression imputation** adds random noise of the right size to each prediction to fix the spread.

## Multiple imputation

The principled answer to "my imputed values are guesses" is to **impute several times**:

1. Create $m$ completed datasets (often 5 to 20), each with imputations drawn randomly from a model of the missing values given the observed ones.
2. Fit your analysis on each one.
3. Pool the results with **Rubin's rules**: the estimate is the average of the $m$ estimates, and the total variance is

$$T = \bar W + \left(1 + \frac{1}{m}\right) B,$$

where $\bar W$ is the average within-imputation variance and $B$ the variance of the estimates between imputations.

The between-imputation part $B$ is exactly the uncertainty that single imputation ignores. **MICE** (multiple imputation by chained equations) is the common way to generate the imputations: it cycles through the features, modelling each one from all the others.

## Missingness in machine learning

For prediction rather than inference, the priorities shift: you want accuracy and robustness, not unbiased coefficients.

- **Add missing indicators**: a 0/1 column per feature saying "this was missing". When missingness carries information (a blank "previous employer" field, an unreported income), the indicator lets the model use it.
- **Use models that handle gaps natively.** Gradient-boosted trees such as XGBoost, LightGBM and scikit-learn's histogram-based boosting learn which branch to send missing values down.
- **Iterative and k-nearest-neighbour imputers** are often better than the mean for models that need complete inputs.
- **Fit imputers on training data only**, inside the cross-validation pipeline, as with any preprocessing. Fitting on everything leaks information from validation and test data.

:::callout warning Missing data in production
Missingness patterns change. An upstream service fails and a feature that was 2% missing becomes 100% missing; a form changes and a field stops being collected. A model that quietly imputes the training mean will keep producing confident nonsense. Monitor the missing rate of every input feature, alert on jumps, and decide in advance what the system should do when key inputs disappear.
:::

:::callout interview "How would you handle missing values?"
Start with *why* they're missing: talk to whoever owns the data, then look at missingness against other features and the target. Then match the method to the goal. For prediction: indicators plus an imputer or a model that handles missing values natively, fitted inside cross-validation. For inference: multiple imputation under a defended MAR assumption, plus a sensitivity analysis for MNAR. And never forget to monitor missingness in production.
:::

:::exercise
id: stat-missing
title: Missing indicators and regression imputation
--- prompt
`X` is a NumPy array in which some entries are `np.nan`. Write two functions:

- `missing_indicators(X)` returns a 0/1 array with one column for each column of `X` that has any missing value (in their original order), with 1 marking the missing entries.
- `regression_impute(X, col)` returns a copy of `X` in which the missing values of column `col` are replaced by predictions from a least-squares fit (with an intercept) of that column on the other columns, fitted on the rows where `col` is observed. Assume the other columns are complete, and don't modify `X` itself.
--- starter
import numpy as np

def missing_indicators(X):
    return np.isnan(X).astype(int)


def regression_impute(X, col):
    X = X.copy()
    miss = np.isnan(X[:, col])
    X[miss, col] = np.nanmean(X[:, col])
    return X
--- solution
import numpy as np

def missing_indicators(X):
    miss = np.isnan(X)
    return miss[:, miss.any(axis=0)].astype(int)


def regression_impute(X, col):
    X = np.array(X, dtype=float)
    miss = np.isnan(X[:, col])
    A = np.column_stack([np.ones(len(X)), np.delete(X, col, axis=1)])
    beta, *_ = np.linalg.lstsq(A[~miss], X[~miss, col], rcond=None)
    X[miss, col] = A[miss] @ beta
    return X
--- tests
import numpy as np
M = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, np.nan]])
ind = missing_indicators(M)
assert ind.shape == (3, 2), "Only add indicator columns for columns that have missing values"
assert (ind == [[1, 0], [0, 0], [0, 1]]).all(), "Mark 1 where the value was missing"
rng = np.random.default_rng(4)
n = 5000
age = rng.normal(50, 10, n)
income = 20 + 0.8 * age + rng.normal(0, 5, n)
Xm = np.column_stack([age, income])
Xm[rng.uniform(size=n) < 1 / (1 + np.exp(-(age - 55) / 4)), 1] = np.nan
filled = regression_impute(Xm, 1)
assert np.isnan(Xm[:, 1]).any(), "Don't modify the input array: work on a copy"
assert not np.isnan(filled).any(), "Every missing value should be filled"
observed = ~np.isnan(Xm[:, 1])
assert np.allclose(filled[observed, 1], Xm[observed, 1]), "Leave the observed values unchanged"
assert abs(filled[:, 1].mean() - income.mean()) < 0.3, f"Imputed mean {filled[:, 1].mean():.2f}, true mean {income.mean():.2f}. Older people skip the income question more often, so predict from age rather than using the observed average"
--- hint
`np.isnan(X)` gives the mask; keep the columns where `mask.any(axis=0)`. For the imputation, build `A = [1, other columns]` with `np.delete(X, col, axis=1)`, fit on the observed rows with `np.linalg.lstsq`, and fill the missing rows with `A[miss] @ beta`. Start from `np.array(X, dtype=float)` so you work on a copy.
:::

:::quiz
Q: High earners skip the income question more often than others, even after accounting for everything else you know about them. Which kind of missingness is this?
+ Missing not at random (MNAR)
- Missing completely at random (MCAR)
- Missing at random (MAR)
E: The chance of being missing depends on the missing value itself.

Q: A sensor drops readings at random moments because of radio interference. Which kind of missingness is this?
+ MCAR
- MAR
- MNAR
E: Missingness unrelated to anything, observed or not, is MCAR.

Q: Older patients miss a blood test more often, and you know every patient's age. Which kind of missingness is this?
+ MAR
- MCAR
- MNAR
E: Missingness depends on something observed (age), so within each age the missing values look like the observed ones.

Q: Multiple imputation with m = 5 datasets gives an average within-imputation variance of 4 and a between-imputation variance of 2. What is the total variance by Rubin's rules?
= 6.4
E: T = W + (1 + 1/m)B = 4 + 1.2 × 2 = 6.4.

Q: Where should you fit an imputer?
+ On the training data only
- On all the data, before splitting
- On the test set, which has the most gaps
- It doesn't matter
E: Then apply it to the validation and test data, and refit it inside each cross-validation fold. Fitting it on everything leaks information from the evaluation data into training.
:::
