---
id: time-series
title: Time Series & Forecasting
description: Stationarity, ARIMA and smoothing, forecast metrics, intervals and honest backtests.
icon: ChartLine
---

Q: Stationarity
A: The mean, variance and autocorrelation don't change over time. Many classical models assume it, so trends are removed by differencing and seasonality by seasonal differencing.

Q: Random walk
A: $y_t = y_{t-1} + \varepsilon_t$. Not stationary: its variance grows with time. The best forecast is the last value, and that naive forecast is a strong baseline for prices.

Q: Autocorrelation function (ACF)
A: The correlation between a series and its own lagged copy, at each lag. Spikes at multiples of 12 in monthly data point to yearly seasonality; a slow decay suggests a trend.

Q: AR(1) process
A: $y_t = \phi y_{t-1} + \varepsilon_t$, stationary when $|\phi| < 1$, with variance $\sigma^2 / (1 - \phi^2)$. The $h$-step forecast decays towards the mean like $\phi^h$.

Q: ARIMA($p, d, q$)
A: $p$ autoregressive terms, $d$ differences to remove trends, and $q$ moving-average terms on past errors. The ACF and partial ACF suggest the orders.

Q: Augmented Dickey–Fuller versus KPSS
A: ADF's null hypothesis is a unit root (non-stationary); KPSS's null is stationarity. Running both helps: agreement is reassuring, and disagreement suggests a borderline series.

Q: Simple exponential smoothing
A: Level $\ell_t = \alpha y_t + (1 - \alpha)\ell_{t-1}$: a weighted average whose weights decay geometrically into the past. Holt's method adds a trend; Holt–Winters adds seasonality.

Q: Seasonal naive forecast
A: Predict the value from the same point in the last cycle, such as the same weekday last week. The baseline to beat for seasonal data.

Q: What's wrong with MAPE?
A: It's undefined when an actual is zero, explodes near zero, and penalises over-forecasts more than under-forecasts. WAPE or MASE are safer.

Q: WAPE
A: $\sum_t |y_t - \hat y_t| / \sum_t |y_t|$: total absolute error relative to total volume. Stable with zeros, and easy for a business to read.

Q: MASE
A: The mean absolute error divided by the in-sample MAE of a naive (or seasonal naive) forecast. Below 1 beats the naive method, and it's comparable across series of different scales.

Q: Rolling-origin evaluation
A: Repeatedly train on data up to a cut-off and forecast the next horizon, moving the cut-off forward each time. It mimics real use and gives many test windows. Never shuffle a time series.

Q: Pinball (quantile) loss
A: For quantile $\tau$: $\tau(y - q)$ when $y \ge q$, and $(1 - \tau)(q - y)$ otherwise. Minimising it gives the $\tau$ quantile, which is how models learn forecast intervals.

Q: Interval coverage
A: The share of actuals that land inside the forecast intervals. A nominal 90% interval that covers 70% is overconfident; check coverage in backtests, not just point accuracy.

Q: Global versus local forecasting models
A: Local models fit each series separately (classic ARIMA). Global models (gradient boosting, neural nets) learn across thousands of series at once and share patterns, which helps short histories.

Q: Hierarchical reconciliation
A: Forecasts for stores, regions and the total should add up. Reconciliation adjusts them to be coherent; bottom-up, top-down and optimal combinations (MinT) are the main options.

Q: Intermittent demand
A: Mostly zeros with occasional sales. Croston-style methods forecast the size of a sale and the gap between sales separately; evaluate with metrics that don't break at zero.

Q: Leakage in time-series features
A: Scaling, imputing or computing rolling features with future data. Fit every transformation on the training window only, and build lags from data you'd have at forecast time.

Q: Exogenous variables
A: External drivers, such as price, promotions, holidays or weather, added as features. Only use ones you'll know at forecast time, or forecast them too.
