---
topic: time-series
---

:::problem
id: ts-random-walk
title: Making a Random Walk Stationary
difficulty: 1
tags: stationarity, differencing
source: Classic
added: 0.5.0
--- prompt
A series behaves like a random walk: each value is the previous one plus independent noise. Which transformation makes it stationary?
--- choices
+ Taking first differences, $y_t - y_{t-1}$
- Taking logarithms
- Subtracting the overall mean
- Smoothing with a moving average
--- hint
What is left when you subtract the previous value?
--- solution
The differences are exactly the noise, which is stationary. A random walk's variance grows over time, so subtracting a constant mean doesn't help, and logarithms only stabilise multiplicative growth. Series that need one round of differencing are called integrated of order 1, the "I" in ARIMA.
:::

:::problem
id: ts-acf-seasonal
title: Spikes at Lags 12 and 24
difficulty: 1
tags: autocorrelation, seasonality
source: AIMLify
added: 0.5.0
--- prompt
The autocorrelation function of a monthly sales series has large spikes at lags 12, 24 and 36. What does that indicate?
--- choices
+ A yearly seasonal pattern: each month resembles the same month in earlier years
- A trend that grows every 12 months
- Random noise
- A data error every 12 months
--- hint
What is 12 months apart?
--- solution
Autocorrelation at multiples of the seasonal period is the signature of seasonality. Seasonal differencing ($y_t - y_{t-12}$), seasonal terms in the model, or calendar features in a machine learning model can capture it, and a seasonal naive forecast is the baseline to beat.
:::

:::problem
id: ts-unit-root-tests
title: What the Tests' Null Hypotheses Say
difficulty: 3
tags: stationarity, hypothesis testing, adf, kpss
source: AIMLify
added: 0.5.0
--- prompt
The augmented Dickey–Fuller test gives $p = 0.4$ and the KPSS test gives $p = 0.01$ for the same series. What do they suggest together?
--- choices
+ The series is probably non-stationary: ADF can't reject its null of a unit root, and KPSS rejects its null of stationarity
- The series is stationary according to both tests
- The tests contradict each other, so neither is informative
- The series is white noise
--- hint
The two tests have opposite null hypotheses.
--- solution
ADF's null is a unit root (non-stationary), so failing to reject it is weak evidence of non-stationarity. KPSS's null is stationarity, so rejecting it is evidence against stationarity. Here they agree: difference the series and test again. When they disagree, the series may be stationary around a trend, or the tests may lack power.
:::

:::problem
id: ts-ses-weights
title: How Far Back Simple Exponential Smoothing Looks
difficulty: 2
tags: exponential smoothing, weights
answer: 0.3*(1-0.3)^2
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
Simple exponential smoothing with $\alpha = 0.3$ gives weight $\alpha(1-\alpha)^j$ to the observation $j$ steps before the latest. What weight does the observation 2 steps back get?
--- hint
$j = 2$.
--- solution
$0.3 \times 0.7^2 = 0.147$. The weights decay geometrically: 0.3 on the latest value, 0.21 on the one before, 0.147 on the next. A larger $\alpha$ reacts faster to changes but passes on more noise.
:::

:::problem
id: ts-ses-update
title: One Step of Exponential Smoothing
difficulty: 1
tags: exponential smoothing, forecasting
answer: 0.2*110 + 0.8*100
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
A simple exponential smoothing model has level 100. The next observation is 110 and $\alpha = 0.2$. What is the new level, which is also the forecast for every future step?
--- hint
New level $= \alpha y + (1 - \alpha) \times \text{old level}$.
--- solution
$0.2 \times 110 + 0.8 \times 100 = 102$. Simple exponential smoothing forecasts a flat line at the current level, so it suits series without trend or seasonality; Holt's method adds a trend and Holt–Winters a season.
:::

:::problem
id: ts-arima-orders
title: Reading ARIMA(1,1,1)
difficulty: 1
tags: arima, notation
source: Classic
added: 0.5.0
--- prompt
What does ARIMA(1,1,1) mean?
--- choices
+ Difference the series once, then model it with one autoregressive term and one moving-average term
- One autoregressive term, one seasonal term and one trend term
- Fit an AR model, an MA model and an integrated model separately and average them
- Use one lag, one hidden layer and one output
--- hint
ARIMA($p$, $d$, $q$).
--- solution
$p = 1$ is the number of lagged values, $d = 1$ the number of differences, and $q = 1$ the number of lagged errors. Seasonal ARIMA adds a second set of orders at the seasonal lag. Automatic selection by information criteria is the usual way to pick the orders.
:::

:::problem
id: ts-ar1-forecast
title: Forecasting an AR(1) Process
difficulty: 2
tags: autoregressive models, forecasting
answer: 10*0.8^3
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
A series follows $x_t = 0.8\,x_{t-1} + \varepsilon_t$, with mean 0. The latest value is 10. What is the forecast 3 steps ahead?
--- hint
Each step multiplies the expected value by 0.8.
--- solution
$10 \times 0.8^3 = 5.12$. Forecasts from a stationary AR model decay towards the mean as the horizon grows, and the prediction intervals widen towards the series's unconditional spread.
:::

:::problem
id: ts-ar1-variance
title: The Spread of an AR(1) Process
difficulty: 3
tags: autoregressive models, variance, stationarity
answer: 1/(1-0.8^2)
tolerance: 0.5%
source: AIMLify
added: 0.5.0
--- prompt
For the stationary process $x_t = 0.8\,x_{t-1} + \varepsilon_t$ with noise variance 1, what is the variance of $x_t$?
--- hint
In a stationary process, $\text{Var}(x_t) = \text{Var}(x_{t-1})$. Use $\text{Var}(x_t) = 0.64\,\text{Var}(x_{t-1}) + 1$.
--- solution
$\sigma^2 / (1 - \phi^2) = 1 / 0.36 \approx 2.78$. As $\phi$ approaches 1 the variance blows up, and at $\phi = 1$ the process is a random walk with no stationary variance at all.
:::

:::problem
id: ts-wape
title: Weighted Absolute Percentage Error
difficulty: 2
tags: forecast metrics, wape, mape
answer: (10+5+5)/(100+10+0)
tolerance: 0.003
source: AIMLify
added: 0.5.0
--- prompt
Three products have actual sales 100, 10 and 0, and forecasts 90, 15 and 5. MAPE can't be computed because of the zero. What is the weighted absolute percentage error, $\sum |y - \hat y| / \sum |y|$?
--- hint
Sum the absolute errors and divide by total sales.
--- solution
$(10 + 5 + 5) / 110 \approx 0.18$. WAPE weights each product by its volume, so it reflects errors in units that matter to the business, and it's defined whenever total sales are positive. Unlike MAPE, it isn't dominated by small items with huge percentage errors.
:::

:::problem
id: ts-mase-value
title: Reading a MASE
difficulty: 1
tags: forecast metrics, mase
answer: 6/8
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
A model's mean absolute error on the test period is 6. The mean absolute error of a one-step naive forecast within the training data is 8. What is the MASE, and does the model beat the naive benchmark?
--- hint
MASE is the model's MAE divided by the naive in-sample MAE.
--- solution
$6 / 8 = 0.75$: below 1, so the model's errors are a quarter smaller than those of the naive benchmark's in-sample errors. Because it's scaled, MASE can be averaged across series of very different sizes.
:::

:::problem
id: ts-reconciliation
title: Forecasts That Don't Add Up
difficulty: 3
tags: hierarchical forecasting, reconciliation
source: AIMLify
added: 0.5.0
--- prompt
A retailer forecasts sales for each store and, separately, for the whole country. The store forecasts add up to 8% more than the national forecast. What is the standard way to handle this?
--- choices
+ Reconcile the forecasts so they add up, for example bottom-up, top-down, or by an optimal combination that adjusts every level using their error variances
- Use the store forecasts and ignore the national one
- Use the national forecast and scale each store to the same total without checking accuracy
- Leave them inconsistent, since each was produced by a good model
--- hint
Planners need numbers that add up across the hierarchy.
--- solution
Independent forecasts at different levels rarely add up. Bottom-up keeps store detail but sums store-level noise; top-down uses the more stable total but needs a way to split it. Optimal reconciliation (such as the MinT method) combines all levels and often improves accuracy at every level as well as making them consistent.
:::

:::problem
id: ts-global-model
title: One Model for Ten Thousand Series
difficulty: 2
tags: global models, gradient boosting, forecasting
source: AIMLify
added: 0.5.0
--- prompt
A company has 10,000 product sales series, most only two years long. Why might a single "global" gradient-boosted model trained on all of them beat 10,000 separate ARIMA models?
--- choices
+ It learns shared patterns (seasonality, promotion effects, price responses) from all products at once and can use extra features, which helps short series that couldn't support a model of their own
- Gradient boosting is always better than ARIMA
- It ignores seasonality, which makes it more robust
- ARIMA can't be fitted to more than 100 series
--- hint
How much can you learn about promotions from two years of one product?
--- solution
Pooling data across series lets the model learn effects that each short series shows only a few times. Global models won several recent forecasting competitions. Their weakness is series that behave unlike the rest, which per-series models or series-level features can handle.
:::

:::problem
id: ts-intermittent
title: Mostly Zeros
difficulty: 3
tags: intermittent demand, croston, metrics
source: AIMLify
added: 0.5.0
--- prompt
A spare part sells on about one day in ten, in quantities of 1 to 3. A model that always forecasts 0 gets the lowest mean absolute error. What should you do instead?
--- choices
+ Forecast what the decision needs: the distribution of demand over the replenishment period, using methods for intermittent demand such as Croston's, and evaluate with quantile or service-level metrics
- Use the zero forecast, since it has the lowest error
- Use MAPE instead
- Remove the zero days from the data
--- hint
The median of daily demand is 0, so MAE rewards forecasting 0.
--- solution
MAE is minimised by the median, which is zero for intermittent demand, but stocking zero would mean never having the part. Croston-style methods forecast the size of the next sale and the interval between sales separately; for inventory, the useful output is a high quantile of demand over the lead time.
:::

:::problem
id: ts-interval-coverage
title: Checking Prediction Intervals
difficulty: 2
tags: prediction intervals, calibration, backtesting
source: AIMLify
added: 0.5.0
--- prompt
A model's 80% prediction intervals contain the actual value 55% of the time in a backtest. What does that mean?
--- choices
+ The intervals are too narrow: the model is overconfident about its forecasts
- The intervals are too wide
- The intervals are well calibrated
- Coverage doesn't say anything about interval quality
--- hint
How often should an 80% interval contain the truth?
--- solution
Well-calibrated 80% intervals contain about 80% of outcomes. Too-narrow intervals are common because they ignore uncertainty in the model's parameters and structure, not just the noise. Conformal methods, which widen intervals based on past errors, can fix the coverage.
:::

:::problem
id: ts-scaling-leak
title: Scaling the Whole Series First
difficulty: 2
tags: leakage, preprocessing, backtesting
source: AIMLify
added: 0.5.0
--- prompt
Before backtesting, a notebook standardises the whole series using its overall mean and standard deviation. Why is that a problem?
--- choices
+ The statistics include future values, so every training window carries information about the period it's tested on
- Standardising makes forecasting impossible
- It's only a problem for neural networks
- There's no problem, since standardising is a linear transformation
--- hint
What does the mean of the whole series know?
--- solution
If the series trends upwards, the overall mean tells the model roughly where the future will be. Any statistic used for preprocessing must be computed from the training window alone, and recomputed for each backtest fold, as it would be in production.
:::

:::problem
id: ts-pinball
title: Pinball Loss by Hand
difficulty: 2
tags: quantile forecasting, pinball loss
answer: 0.9*(120-100)
tolerance: 0.001
source: AIMLify
added: 0.5.0
--- prompt
A 90th-percentile forecast is 100 and the actual value is 120. The pinball loss is $\tau(y - \hat y)$ if $y \ge \hat y$ and $(1 - \tau)(\hat y - y)$ otherwise. What is the loss at $\tau = 0.9$?
--- hint
The actual is above the forecast.
--- solution
$0.9 \times 20 = 18$. Had the actual been 80, the loss would have been $0.1 \times 20 = 2$. Under-forecasting a high quantile is expensive, which pushes the forecast up until only about 10% of outcomes land above it.
:::

:::problem
id: ts-design-replenishment
title: Forecasting for Store Replenishment
difficulty: 4
tags: system design, demand forecasting, inventory
source: Design case
added: 0.5.0
--- prompt
A grocery chain needs daily demand forecasts for 10,000 products in 200 stores, to decide each evening how much to order for delivery two days later. Fresh products spoil within days. Design the forecasting system: data, model, outputs, evaluation and how forecasts become orders.
--- hint
The order decision depends on a quantile, and the right quantile depends on the product.
--- hint
Sales are not demand when a product sells out.
--- solution
**Data.** Daily sales by product and store, prices and promotions (planned in advance, so usable as future inputs), holidays and local events, weather forecasts, stock levels. Sales on days a product sold out understate demand: flag them and treat them as censored.

**Model.** A global gradient-boosted model (or a neural forecaster) across all product–store series, with lag and rolling features computed only from data available on the evening the order is placed, predicting quantiles for demand two and three days ahead. Seasonal naive and exponential smoothing as baselines.

**Outputs to orders.** The order covers the period until the next delivery: target stock is a quantile of demand over that period. The quantile comes from the costs: for fresh food, spoilage is expensive, so a lower quantile; for long-life products, a stock-out loses the sale and annoys customers, so a higher one.

**Evaluation.** Rolling-origin backtests with the real decision timing; pinball loss at the quantiles used, WAPE, bias, and interval coverage, by product category and store. Ultimately, simulate ordering on historical data and measure waste and stock-outs.

**Operations.** Monitor bias by category, retrain regularly, and let store managers override forecasts for events the model can't know about, logging overrides to learn from them.
:::

:::problem
id: ts-code-mase
title: MASE from Scratch
difficulty: 2
tags: forecast metrics, mase, numpy
source: AIMLify
added: 0.5.0
--- prompt
Write `mase(y_train, y_test, y_pred, m=1)`. Scale the mean absolute error of `y_pred` against `y_test` by the mean absolute error of the seasonal naive forecast **within the training data**, $\frac{1}{n - m}\sum_{t=m}^{n-1} |y_t - y_{t-m}|$, where $m$ is the season length (1 for the plain naive forecast).
--- starter
import numpy as np

def mase(y_train, y_test, y_pred, m=1):
    # TODO: this scales by the naive forecast on the test set, and ignores m
    y_test, y_pred = np.asarray(y_test, float), np.asarray(y_pred, float)
    scale = np.mean(np.abs(np.diff(y_test)))
    return float(np.mean(np.abs(y_test - y_pred)) / scale)
--- reference
import numpy as np

def mase(y_train, y_test, y_pred, m=1):
    y_train = np.asarray(y_train, float)
    y_test, y_pred = np.asarray(y_test, float), np.asarray(y_pred, float)
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return float(np.mean(np.abs(y_test - y_pred)) / scale)
--- tests
import numpy as np
train = [10, 12, 11, 13, 12]
assert abs(mase(train, [14, 13], [13, 13]) - 0.5 / 1.5) < 1e-12, "Naive in-sample MAE is (2+1+2+1)/4 = 1.5"
season = [10, 20, 30, 12, 22, 33]
assert abs(mase(season, [14, 24], [13, 26], m=3) - 1.5 / (7 / 3)) < 1e-12, "With m = 3, compare each value with the one 3 steps earlier"
assert abs(mase(train, [14, 13, 12], [13, 14, 8]) - 4 / 3) < 1e-12, "The errors 1, 1 and 4 average 2, and 2 / 1.5 = 4/3"
--- hint
The scale comes from `y_train`, not `y_test`: the test set may be too short, and using it would leak.
--- hint
`y_train[m:] - y_train[:-m]` gives the seasonal naive errors.
--- solution
MASE divides by a scale computed once from the training data, so the metric doesn't depend on the test period's own behaviour, and a MASE below 1 means the forecasts beat the naive benchmark's typical in-sample error. With seasonal data, use the seasonal naive forecast as the scale, otherwise a model can look good merely by capturing the season.
:::

:::problem
id: ts-code-holt
title: Holt's Linear Trend Method
difficulty: 3
tags: exponential smoothing, trend, forecasting
source: AIMLify
added: 0.5.0
--- prompt
Write `holt(y, alpha, beta, h)`, which returns forecasts for the next `h` steps from Holt's linear trend method. Start with level $\ell_0 = y_0$ and trend $b_0 = y_1 - y_0$. Then for $t = 1, \dots, n-1$:
$$\begin{aligned} \ell_t &= \alpha y_t + (1 - \alpha)(\ell_{t-1} + b_{t-1}), \\ b_t &= \beta(\ell_t - \ell_{t-1}) + (1 - \beta) b_{t-1}. \end{aligned}$$
The forecast $k$ steps ahead is $\ell_{n-1} + k\,b_{n-1}$. Return a list of `h` floats.
--- starter
def holt(y, alpha, beta, h):
    # TODO: this is simple exponential smoothing, with no trend
    level = y[0]
    for t in range(1, len(y)):
        level = alpha * y[t] + (1 - alpha) * level
    return [float(level)] * h
--- reference
def holt(y, alpha, beta, h):
    level, trend = y[0], y[1] - y[0]
    for t in range(1, len(y)):
        prev = level
        level = alpha * y[t] + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
    return [float(level + k * trend) for k in range(1, h + 1)]
--- tests
line = [5 + 2 * t for t in range(10)]
assert all(abs(a - b) < 1e-9 for a, b in zip(holt(line, 0.5, 0.3, 3), [25.0, 27.0, 29.0])), "A perfectly linear series is extrapolated exactly"
assert all(abs(a - 7.0) < 1e-9 for a in holt([7.0] * 6, 0.4, 0.4, 2)), "A constant series has zero trend"
y = [10, 12, 15, 15, 18]
lvl, tr = 10, 2
for t in range(1, 5):
    prev = lvl
    lvl = 0.6 * y[t] + 0.4 * (lvl + tr)
    tr = 0.2 * (lvl - prev) + 0.8 * tr
f = holt(y, 0.6, 0.2, 2)
assert abs(f[0] - (lvl + tr)) < 1e-12 and abs(f[1] - (lvl + 2 * tr)) < 1e-12
assert len(holt(line, 0.5, 0.3, 3)) == 3 and len(f) == 2, "Return h forecasts"
--- hint
Update the level first, then the trend, using the level before and after the update.
--- solution
Holt's method keeps two smoothed quantities: where the series is (level) and how fast it's moving (trend). Each update blends the new evidence with the previous estimate. Forecasts extrapolate the trend linearly, which can overshoot over long horizons, so a damped version that shrinks the trend for later steps often forecasts better in practice.
:::

:::problem
id: ts-assist-rolling-origin
title: The Assistant's Backtest Splitter
difficulty: 2
tags: backtesting, rolling origin, leakage, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for `rolling_origin(n, initial, horizon, step)`, which returns backtest folds for a series of length `n` as a list of `(train_idx, test_idx)` pairs of index lists. The first fold trains on indices `0 .. initial-1` and tests on the next `horizon` indices. Each later fold moves the end of training forward by `step`. Every test window must have exactly `horizon` points, and no fold may use test points in training.

The draft has two bugs. Find and fix them.
--- assistant
def rolling_origin(n, initial, horizon, step):
    folds = []
    end = initial
    while end < n:
        train = list(range(0, end + 1))
        test = list(range(end, min(end + horizon, n)))
        folds.append((train, test))
        end += step
    return folds
--- reference
def rolling_origin(n, initial, horizon, step):
    folds = []
    end = initial
    while end + horizon <= n:
        train = list(range(0, end))
        test = list(range(end, end + horizon))
        folds.append((train, test))
        end += step
    return folds
--- tests
folds = rolling_origin(10, 5, 2, 2)
assert [f[1] for f in folds] == [[5, 6], [7, 8]], "Only full test windows"
for train, test in folds:
    assert not set(train) & set(test), "Training must stop before the test window"
    assert train == list(range(test[0])), "Train on everything before the test window"
assert len(rolling_origin(10, 8, 3, 1)) == 0, "No room for a full window"
assert len(rolling_origin(12, 4, 4, 4)) == 2
--- hint
What is the last index in `range(0, end + 1)`, and what is the first index of the test window?
--- hint
What happens to the last fold when fewer than `horizon` points are left?
--- solution
Two bugs:

1. **Off by one into the test window.** `range(0, end + 1)` includes index `end`, the first test point, so every fold trains on a point it is then tested on. Train on `range(0, end)`.
2. **Short final windows.** Looping while `end < n` and clipping with `min` produces final folds with fewer than `horizon` points, whose errors aren't comparable with the others (shorter horizons are easier). Loop only while a full window fits.

Rolling-origin evaluation mimics how a forecast is used: train on the past, predict the next period, move on. Off-by-one leaks like this one are easy to miss, because the scores only look slightly too good.
:::
