---
id: classical-forecasting
title: "Classical Forecasting: Smoothing and ARIMA"
summary: The methods that still win many forecasting contests. Baselines you must always try, exponential smoothing from simple to Holt-Winters, the ETS framework and its prediction intervals, ARIMA and how to choose its orders, seasonal ARIMA, and how to pick between them.
minutes: 28
xp: 95
tags: forecasting, exponential-smoothing, holt-winters, arima, ets, prediction-intervals
added: 0.5.0
---

Before reaching for gradient boosting or transformers, every forecaster should know the classical toolkit. These methods are fast, need little data, come with honest uncertainty estimates, and are remarkably hard to beat on a single series. In the large M forecasting competitions, simple statistical methods and combinations of them beat many sophisticated approaches for decades.

## Baselines first

Four forecasts take no effort and set the bar:

- **Mean:** every future value equals the historical average.
- **Naive:** every future value equals the last observation. This is the best possible forecast for a random walk.
- **Seasonal naive:** each future value equals the value one season earlier, such as the same month last year.
- **Drift:** extend the straight line from the first observation to the last.

Always report how much better your model is than the best of these. A complicated model that can't beat seasonal naive is not worth deploying, and the comparison often embarrasses more methods than you'd expect.

## Exponential smoothing

### Simple exponential smoothing

The naive forecast trusts only the last observation, and the mean trusts all of them equally. **Simple exponential smoothing (SES)** sits in between. It keeps a running **level** $\ell_t$ that moves part of the way towards each new observation:

$$\ell_t = \alpha y_t + (1 - \alpha)\,\ell_{t-1}$$

Unrolling the recursion shows that the forecast is a weighted average of past observations, with weights $\alpha, \alpha(1-\alpha), \alpha(1-\alpha)^2, \dots$ that shrink exponentially with age. A large $\alpha$ reacts quickly (at $\alpha = 1$ it becomes the naive forecast), and a small $\alpha$ averages over a long history. Every SES forecast is flat: the current level, repeated.

### Trend and seasonality

**Holt's method** adds a trend term $b_t$ with its own smoothing weight $\beta$. The level is updated towards the new observation, and the trend towards the latest change in level:

$$\begin{aligned} \ell_t &= \alpha y_t + (1 - \alpha)(\ell_{t-1} + b_{t-1}) \\ b_t &= \beta(\ell_t - \ell_{t-1}) + (1 - \beta)\, b_{t-1} \end{aligned}$$

The forecast $h$ steps ahead is $\ell_t + h\,b_t$, a straight line. Straight lines over long horizons tend to overshoot, because trends rarely continue for ever. A **damped trend** multiplies the trend by a factor $\phi$ slightly below 1 at each step, so the forecast flattens out. Damped trends are among the most reliable methods in forecasting competitions.

**Holt-Winters** adds a seasonal component with weight $\gamma$: one value per season position (each month, for example), updated each time that position comes round. Seasonality can be **additive** (a fixed amount above or below the level) or **multiplicative** (a percentage of the level).

:::widget forecasting
:::

## The ETS framework

Each exponential smoothing method corresponds to a statistical model with a specific kind of **E**rror, **T**rend and **S**easonality: additive, multiplicative, damped or none. For example, ETS(A,A,N) is Holt's method with additive errors. Writing the methods as models gives three benefits:

- **Fitting by maximum likelihood**: the weights and starting values are estimated from the data rather than guessed.
- **Model selection**: an information criterion such as AIC chooses among the variants automatically.
- **Prediction intervals** with a proper derivation.

Intervals widen with the horizon, because errors accumulate. For SES with one-step error variance $\sigma^2$, the variance $h$ steps ahead is

$$\sigma_h^2 = \sigma^2 \big(1 + (h - 1)\,\alpha^2\big)$$

For the naive forecast it is $\sigma^2 h$, which grows much faster. Real intervals are often too narrow, because they ignore uncertainty in the weights and in the choice of model. It is worth checking how often they actually contain the truth.

## ARIMA

Exponential smoothing describes trend and seasonality. **ARIMA** models describe autocorrelation, how each value relates to recent values and recent errors. It combines three parts.

**AR(p), autoregression.** The value depends linearly on the last $p$ values:

$$y_t = c + \phi_1 y_{t-1} + \dots + \phi_p y_{t-p} + \varepsilon_t$$

**MA(q), moving average.** The value depends on the last $q$ forecast errors. (Despite the name, this is unrelated to moving-average smoothing.)

$$y_t = c + \varepsilon_t + \theta_1 \varepsilon_{t-1} + \dots + \theta_q \varepsilon_{t-q}$$

**I(d), integration.** The model is fitted to the series after differencing it $d$ times, to make it stationary.

An ARIMA(p, d, q) model combines all three. ARIMA(0, 1, 0) is the random walk, whose forecast is naive. ARIMA(0, 1, 1) gives exactly the same forecasts as simple exponential smoothing.

### Choosing the orders

The classical **Box–Jenkins** approach reads the orders off the ACF and PACF of the differenced series:

| Pattern | ACF | PACF |
|---|---|---|
| AR(p) | Decays gradually | Cuts off after lag p |
| MA(q) | Cuts off after lag q | Decays gradually |

Real series rarely look this tidy. In practice, **automatic ARIMA** picks $d$ with unit-root tests, then searches over $p$ and $q$ for the lowest AICc. Afterwards, check that the residuals look like white noise (with the Ljung–Box test from the previous lesson).

**Seasonal ARIMA**, written ARIMA(p,d,q)(P,D,Q)$_m$, adds the same three ingredients at seasonal lags: values and errors one season back, and seasonal differencing. **Regression with ARIMA errors** adds external predictors, such as price or temperature, while the ARIMA part captures the autocorrelation that the predictors leave behind.

## Which to use

- **Exponential smoothing** suits series with clear trend and seasonal structure, and is very robust.
- **ARIMA** suits series with rich short-term autocorrelation, and handles external regressors well.
- **Combining** forecasts, for example averaging ETS, ARIMA and a damped trend, is one of the most reliable ways to improve accuracy. It has won forecasting competitions repeatedly.
- **Decomposition-based tools** such as Prophet fit a trend with changepoints plus seasonal and holiday effects. They are easy to use and explain, but studies often find them less accurate than well-tuned ETS or ARIMA.

All of these are **local** models: one model per series, using only that series' history. They struggle when you have thousands of related series, many external drivers or complex non-linear effects. That is where machine learning comes in, in the next lesson.

:::exercise
id: ts-smoothing
title: Exponential smoothing from scratch
--- prompt
Write three forecasters:

- `seasonal_naive(y, m, h)`: an array of `h` forecasts, each equal to the observation one season (`m` steps) before it. Beyond one season ahead, the pattern of the last season repeats.
- `ses(y, alpha, h)`: simple exponential smoothing. Before the first observation the level is `y[0]`. For each `y[t]` in turn, record the one-step forecast (the current level), then update the level to `alpha * y[t] + (1 - alpha) * level`. Return `(fitted, forecasts)`: the array of one-step forecasts, one per observation, and an array of `h` copies of the final level.
- `holt(y, alpha, beta, h)`: Holt's method. Before the first observation the level is `y[0]` and the trend is `y[1] - y[0]`. For each `y[t]`, update the level and then the trend with the equations from the lesson. Return the `h` forecasts `level + k * trend` for `k = 1 … h`.
--- starter
import numpy as np


def seasonal_naive(y, m, h):
    return np.full(h, y[-1], dtype=float)


def ses(y, alpha, h):
    y = np.asarray(y, dtype=float)
    return np.full(len(y), y.mean()), np.full(h, y.mean())


def holt(y, alpha, beta, h):
    return np.full(h, float(y[-1]))
--- solution
import numpy as np


def seasonal_naive(y, m, h):
    y = np.asarray(y, dtype=float)
    return np.array([y[len(y) - m + (k % m)] for k in range(h)])


def ses(y, alpha, h):
    y = np.asarray(y, dtype=float)
    level = y[0]
    fitted = np.empty(len(y))
    for t, value in enumerate(y):
        fitted[t] = level
        level = alpha * value + (1 - alpha) * level
    return fitted, np.full(h, level)


def holt(y, alpha, beta, h):
    y = np.asarray(y, dtype=float)
    level, trend = y[0], y[1] - y[0]
    for value in y:
        new_level = alpha * value + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    return level + trend * np.arange(1, h + 1)
--- tests
import numpy as np
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing

y = np.array([10, 12, 15, 11, 13, 17, 12, 14, 18], dtype=float)
assert np.allclose(seasonal_naive(y, 3, 5), [12, 14, 18, 12, 14]), "Repeat the last season"

fitted, fc = ses(y, 0.5, 3)
assert np.allclose(fitted[:3], [10, 10, 11]), "fitted[t] is the level before seeing y[t]"
assert np.allclose(fc, fc[0]) and len(fc) == 3, "SES forecasts are flat"
sm = SimpleExpSmoothing(y, initialization_method="known", initial_level=y[0]).fit(smoothing_level=0.5, optimized=False)
assert np.allclose(fitted, sm.fittedvalues), "One-step forecasts should match statsmodels"
assert np.allclose(fc, sm.forecast(3))
_, naive = ses(y, 1.0, 2)
assert np.allclose(naive, y[-1]), "With alpha = 1, SES is the naive forecast"

z = np.array([3.0, 5.2, 6.9, 9.1, 11.0, 12.8, 15.1, 17.0])
f = holt(z, 0.6, 0.3, 4)
smh = Holt(z, initialization_method="known", initial_level=z[0], initial_trend=z[1] - z[0]).fit(smoothing_level=0.6, smoothing_trend=0.3, optimized=False)
assert np.allclose(f, smh.forecast(4)), f"Holt forecasts should match statsmodels: {np.round(smh.forecast(4), 3)}"
assert np.allclose(np.diff(f), f[1] - f[0]), "Holt's forecasts lie on a straight line: level + k * trend"
--- hint
Loop through the observations, keeping the level (and for Holt the trend) in variables. In Holt's method, compute the new level from the old level and trend first, then update the trend using the change between the new and old levels.
:::

:::quiz
Q: What does simple exponential smoothing with α = 1 reduce to?
+ The naive forecast: the last observation
- The mean of all observations
- The seasonal naive forecast
- A straight-line trend
E: With α = 1 the level jumps all the way to each new observation.

Q: Exponential smoothing with α = 0.3: what weight does the observation from two steps before the latest one get in the forecast?
= 0.147 ~ 1%
E: The weights are α, α(1 − α), α(1 − α)², …, so the third most recent gets 0.3 × 0.7² = 0.147.

Q: Why do damped trends often forecast better than Holt's straight line over long horizons?
+ Real trends rarely continue for ever
- Damping removes seasonality, which is the main source of error in a long forecast
- Damping makes intervals narrower
- Damped models need no parameters
E: Damping flattens the forecast instead of extrapolating the line. Damped trends are consistently among the strongest performers in forecasting competitions.

Q: For simple exponential smoothing with α = 0.5, how many times larger is the forecast variance 5 steps ahead than 1 step ahead?
= 2
E: σ²(1 + (h − 1)α²) = σ²(1 + 4 × 0.25) = 2σ².

Q: The PACF of a differenced series cuts off sharply after lag 2, while its ACF decays gradually. Which model does that suggest?
+ AR(2)
- MA(2)
- White noise
- A seasonal random walk
E: An AR(p) process has a PACF that cuts off after lag p.

Q: Which ARIMA model gives the same forecasts as simple exponential smoothing?
+ ARIMA(0, 1, 1)
- ARIMA(1, 0, 0)
- ARIMA(0, 0, 0)
- ARIMA(2, 2, 2)
E: Differencing once plus one moving-average term reproduces SES, and ARIMA(0, 1, 0) is the random walk.
:::
