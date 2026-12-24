---
id: backtesting
title: Backtesting and Evaluating Forecasts
summary: How to know whether a forecast deserves trust before it goes live. Rolling-origin evaluation, gaps and horizons, choosing error metrics (and why MAPE misleads), MASE for comparing across series, scoring intervals and distributions, keeping hierarchies consistent, and monitoring forecasts in production.
minutes: 24
xp: 90
tags: forecasting, backtesting, time-series-cross-validation, mase, metrics, monitoring
added: 0.5.0
---

A forecasting model is only as good as the evidence that it works. Evaluating forecasts has its own traps: the order of time matters, the choice of metric quietly changes which model wins, and a model can look excellent on one holdout period and fail on the next. This lesson is about building that evidence properly.

## Why ordinary cross-validation fails

Standard k-fold cross-validation shuffles the rows into folds. For time series, that means training on next month to predict last month. The model gets to see the future, through the values themselves and through patterns, such as a new trend, that it could not have known at the time. Scores come out too good.

The rule is simple: **evaluate exactly the way you will forecast.** Train only on the past, forecast the future, and repeat.

## Rolling-origin evaluation

A single train/test split depends heavily on which period happens to be in the test set. **Rolling-origin evaluation** (also called time-series cross-validation or backtesting) repeats the split at many forecast origins:

1. Train on the data up to an origin, and forecast the next $h$ steps.
2. Move the origin forward by a step, and repeat.
3. Average the errors over all the origins, separately for each horizon.

There are two choices to make:

- **Expanding window:** each training set includes everything up to the origin. It uses all the history.
- **Sliding window:** each training set has a fixed length. It adapts to change and mimics a model that is retrained on recent data only.

Refitting at every origin can be expensive. A common compromise refits every few origins, or only on the schedule you'll use in production.

### Gaps and horizons

- **Add a gap** between the end of the training data and the first forecast when production works that way. If data arrives two days late, or the forecast is made on Monday for the following week, the backtest must leave out those same days.
- **Report errors by horizon.** Forecasting tomorrow is far easier than forecasting a month ahead, and the business may care about one horizon much more than another.

## Point forecast metrics

Write $e_t = y_t - \hat{y}_t$ for each forecast error.

| Metric | Formula | Notes |
|---|---|---|
| MAE | mean of $\lvert e_t\rvert$ | Same units as the data; minimised by the median |
| RMSE | $\sqrt{\text{mean of } e_t^2}$ | Penalises big misses; minimised by the mean |
| MAPE | mean of $\lvert e_t / y_t\rvert$ | Scale-free, but breaks near zero |
| WAPE | $\sum \lvert e_t\rvert / \sum \lvert y_t\rvert$ | Total error over total volume; common in retail |
| MASE | MAE / in-sample naive MAE | Scale-free, works with zeros |

**MAPE is popular and misleading.** It is undefined when an actual value is zero and explodes when actual values are small, so one quiet day can dominate the average. It is also asymmetric: a forecast can be off by at most 100% on the low side, but by any amount on the high side, so minimising MAPE favours forecasts that run low.

**MASE** (mean absolute scaled error) divides the forecast's MAE by the MAE of the naive forecast, or the seasonal naive one, computed on the training data:

$$\text{MASE} = \frac{\text{MAE}}{\frac{1}{n-m} \sum_{t=m+1}^{n} \lvert y_t - y_{t-m}\rvert}$$

A MASE below 1 means the forecast beats the in-sample naive method. Because it is scale-free, you can average it across thousands of series measured in different units. The M5 competition used a squared-error version of the same idea.

### The metric chooses the forecast

Different metrics are minimised by different summaries of the predictive distribution: MAE by its median, RMSE by its mean, and the pinball loss by a quantile. For **intermittent demand** (mostly zeros, with occasional sales), the median is often zero. A model trained or chosen on MAE will then forecast zero everywhere and score well while being useless for stocking shelves. Choose the metric that matches the decision the forecast feeds.

## Evaluating intervals and distributions

Probabilistic forecasts need probabilistic scores:

- **Coverage (calibration):** an 80% interval should contain the truth about 80% of the time over many forecasts.
- **Width (sharpness):** among calibrated intervals, narrower is better. An interval from zero to infinity has perfect coverage and no use.
- **The interval (Winkler) score** combines the two: the interval's width, plus a penalty proportional to how far the truth falls outside it.
- **The pinball loss** averaged over many quantiles scores a whole set of quantile forecasts. With a fine grid of quantiles, it approximates the **CRPS** (continuous ranked probability score), the standard score for full predictive distributions.

## Hierarchies must add up

Forecasts often form a hierarchy: products within stores within regions within the total. Forecasts made independently at each level won't add up, which confuses planners. **Reconciliation** makes them consistent:

- **Bottom-up:** forecast the lowest level and add up.
- **Top-down:** forecast the total and split it by historical proportions.
- **Optimal reconciliation:** forecast every level, then adjust them all so they add up, weighting by how reliable each forecast is (the MinT method).

Reconciled forecasts are coherent, and are often more accurate than the forecasts they started from.

## Forecasts in production

- **Track error over time against a baseline.** A model's advantage over seasonal naive can vanish when behaviour changes.
- **Watch the bias**, the average of the errors. Forecasts that are consistently too high or too low cost money even when MAE looks fine.
- **Measure forecast value added.** Planners often adjust forecasts by hand. Compare the error before and after each adjustment and each step in the process, and keep only the steps that help.
- **Backtest with the production pipeline.** Use the same feature code, data delays and retraining schedule, so that what you tested is what you run.

:::exercise
id: ts-backtest
title: Rolling-origin splits and scaled errors
--- prompt
Write three functions:

- `rolling_origin_splits(n, initial, horizon, step=1, gap=0)`: for a series of length `n`, return a list of `(train_idx, test_idx)` pairs of NumPy arrays. The first origin is `initial`, and later origins move forward by `step`. For origin `o`, the training indices are `0 … o - 1` and the test indices are the `horizon` indices starting at `o + gap`. Include only splits whose test indices all fit in the series.
- `mase(y_train, y_true, y_pred, m=1)`: the MAE of the forecasts divided by the in-sample MAE of the lag-`m` naive forecast on `y_train`.
- `wape(y_true, y_pred)`: the total absolute error divided by the total absolute actual values.
--- starter
import numpy as np


def rolling_origin_splits(n, initial, horizon, step=1, gap=0):
    idx = np.arange(n)
    return [(idx[:initial], idx[initial:])]


def mase(y_train, y_true, y_pred, m=1):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def wape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred) / np.abs(y_true)))
--- solution
import numpy as np


def rolling_origin_splits(n, initial, horizon, step=1, gap=0):
    splits = []
    for origin in range(initial, n - gap - horizon + 1, step):
        splits.append((np.arange(origin), np.arange(origin + gap, origin + gap + horizon)))
    return splits


def mase(y_train, y_true, y_pred, m=1):
    y_train = np.asarray(y_train, dtype=float)
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))) / scale)


def wape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)))
--- tests
import numpy as np

s = rolling_origin_splits(10, 6, 2)
assert len(s) == 3, f"Origins 6, 7 and 8 give three splits; got {len(s)}"
assert list(s[0][0]) == [0, 1, 2, 3, 4, 5] and list(s[0][1]) == [6, 7]
assert list(s[2][0]) == list(range(8)) and list(s[2][1]) == [8, 9], "The last split ends exactly at the end of the series"
g = rolling_origin_splits(10, 6, 2, gap=1)
assert [list(t) for _, t in g] == [[7, 8], [8, 9]], "A gap of 1 skips one step between training and testing"
assert all(len(tr) == o for (tr, _), o in zip(g, [6, 7])), "The gap does not shrink the training set"
st = rolling_origin_splits(20, 10, 3, step=4)
assert [len(tr) for tr, _ in st] == [10, 14], "With step 4, the origins are 10 and 14 (18 would run past the end)"

y_train = [10, 12, 11, 15, 14]
assert abs(mase(y_train, [16, 15], [15, 17]) - 1.5 / 2) < 1e-12, "Divide the MAE (1.5) by the in-sample naive MAE: (2 + 1 + 4 + 1) / 4 = 2"
season = [1, 5, 9, 2, 6, 10, 3, 7, 11]
assert abs(mase(season, [4, 8], [5, 8], m=3) - 0.5) < 1e-12, "With m = 3 the scale is the seasonal naive MAE, which is 1 here"
assert abs(wape([10, 0, 30], [12, 1, 27]) - 6 / 40) < 1e-12, "WAPE works even when some actual values are zero"
assert abs(mase([0, 1], [0, 0, 0], [0, 0, 3]) - 1) < 1e-12, "Average the absolute errors: (0 + 0 + 3) / 3 = 1"
--- hint
Loop the origin over `range(initial, n - gap - horizon + 1, step)`. For MASE, the scale is `np.mean(np.abs(y_train[m:] - y_train[:-m]))`.
:::

:::quiz
Q: Why is shuffled k-fold cross-validation inappropriate for forecasting models?
+ It trains on data from after the test period
- It uses too little data for training in each of the folds
- It can't compute MAE when the rows are out of order
- Time series have too few rows to be split into five folds
E: Evaluate the way you'll forecast: train on the past, test on what came after.

Q: A series has length 100. A rolling-origin backtest starts with 80 training points, forecasts 5 steps ahead, and moves the origin forward 1 step at a time with no gap. How many splits are there?
= 16
E: Origins run from 80 to 95, so that each 5-step test window ends by index 99: 16 origins.

Q: A forecast has MAE 30. On the training data, the seasonal naive forecast had MAE 40. What is the MASE?
= 0.75
E: 30 / 40 = 0.75. Below 1 means the forecast beats the in-sample seasonal naive method.

Q: Why is MAPE a poor choice for a product that often sells zero or one unit a day?
+ It's undefined at zero, and explodes for small values
- It ignores large errors, so that a product which is badly forecast still scores well
- It can only be used for yearly data
- It always favours over-forecasting
E: A few quiet days then dominate the score. Scale-free alternatives such as MASE or WAPE behave sensibly with zeros.

Q: For intermittent demand that is zero on most days, what point forecast does minimising MAE tend to pick?
+ Zero, the median demand
- The mean demand over all the days
- The maximum demand
- The 90th percentile of demand
E: MAE is minimised by the median, which is why the metric must match the decision.

Q: An 80% prediction interval contained the truth only 55% of the time in a long backtest. What does that indicate?
+ The intervals are too narrow: the forecasts are overconfident
- The intervals are too wide
- The point forecasts must be biased upwards
- The backtest used too many origins
E: Calibrated 80% intervals should cover about 80% of outcomes.
:::
