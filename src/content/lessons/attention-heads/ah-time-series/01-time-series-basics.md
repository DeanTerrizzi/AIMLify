---
id: time-series-basics
title: Time Series Fundamentals
summary: What makes data ordered in time different. Trend, seasonality and noise, decomposition, stationarity and why models need it, differencing and transformations, autocorrelation and partial autocorrelation, testing residuals for white noise, and the trap of spurious correlation between trending series.
minutes: 26
xp: 90
tags: time-series, stationarity, autocorrelation, decomposition, differencing
added: 0.5.0
---

Sales per day, energy demand per hour, heart rate per second, server latency per minute: a huge share of real-world data arrives as a **time series**, a sequence of measurements in time order. Forecasting such series drives inventory, staffing, energy trading and capacity planning, and many ML systems quietly depend on it.

Time series break an assumption most of machine learning relies on. The rows are **not independent**: today's value depends on yesterday's. You can't shuffle them, and any evaluation that ignores the order will lie to you. This module covers the tools built for that.

## The parts of a series

Most series can be described as a combination of a few components:

- **Trend:** the long-run direction, such as a business growing.
- **Seasonality:** a pattern that repeats with a fixed period, such as daily, weekly or yearly. Hourly electricity demand has all three at once.
- **Cycles:** rises and falls without a fixed period, such as business cycles lasting several years.
- **Remainder:** whatever is left, ideally unpredictable noise.

The components can combine in two ways:

- **Additive:** $y_t = T_t + S_t + R_t$. The seasonal swings stay the same size as the level changes.
- **Multiplicative:** $y_t = T_t \times S_t \times R_t$. The swings grow with the level, as when December sales are always 30% above average. Taking logs turns a multiplicative series into an additive one.

### Decomposition

**Decomposition** estimates the components separately. The classical method uses a moving average over one full season to estimate the trend, then averages the detrended values for each season position (every January, for example) to get the seasonal pattern. **STL** (seasonal-trend decomposition using LOESS) does the same job more flexibly: the seasonal pattern can change slowly over time, and outliers do less damage.

Statistics offices use decomposition to publish *seasonally adjusted* figures, such as unemployment with the usual summer rise removed, so that real changes stand out.

## Stationarity

A series is **(weakly) stationary** if its statistical behaviour doesn't change over time:

- a constant mean;
- a constant variance;
- a correlation between $y_t$ and $y_{t-k}$ that depends only on the lag $k$, not on $t$.

Stationarity matters because many models (ARMA in particular) assume it, and because statistics computed over a stretch of time only describe the future if the process stays the same. A series with a trend, seasonality, or variance that grows over time is not stationary.

### Making a series stationary

- **Transformations** stabilise the variance. A log turns growth into differences and makes multiplicative patterns additive. The Box–Cox family generalises it.
- **Differencing** removes trends. The first difference is $y'_t = y_t - y_{t-1}$: the change from one step to the next. Differencing a second time removes a trend that is itself changing, which is rarely needed.
- **Seasonal differencing**, $y_t - y_{t-m}$ for a season of length $m$, removes a stable seasonal pattern: this January compared with last January.

Unit-root tests help decide how much to difference. The **ADF test** takes "needs differencing" as its null hypothesis, while the **KPSS test** takes "already stationary" as its null. Using both, and looking at plots, is safer than trusting either alone. Differencing too much adds noise and makes forecasts worse.

## Autocorrelation

The **autocorrelation function (ACF)** measures how strongly a series is correlated with itself at each lag $k$:

$$r_k = \frac{\sum_{t=k+1}^{n} (y_t - \bar{y})(y_{t-k} - \bar{y})}{\sum_{t=1}^{n} (y_t - \bar{y})^2}$$

A plot of $r_k$ against $k$, the **correlogram**, is the most useful single picture of a series:

- **A slow, steady decay** means a trend or a random walk: the series needs differencing.
- **Spikes at lags 12, 24, 36** in monthly data mean yearly seasonality.
- **Values inside the band** $\pm 1.96/\sqrt{n}$ are consistent with no correlation at that lag.

The **partial autocorrelation function (PACF)** measures the correlation at lag $k$ after removing the effect of all the shorter lags. If today depends only on yesterday, the ACF still shows correlation at lag 2, passed along through lag 1, but the PACF at lag 2 is near zero. The ACF and PACF together are the classic tools for choosing ARIMA orders (next lesson).

## White noise and residual checks

**White noise** is a series of uncorrelated values with zero mean and constant variance. It is completely unpredictable from its own past. A good forecasting model leaves residuals that look like white noise. Any remaining autocorrelation is a pattern the model failed to use.

The **Ljung–Box test** checks the first $h$ autocorrelations of the residuals together:

$$Q = n(n+2) \sum_{k=1}^{h} \frac{r_k^2}{n-k}$$

Under white noise, $Q$ roughly follows a chi-squared distribution with $h$ degrees of freedom, minus the number of fitted parameters when applied to a model's residuals. A small p-value means the residuals still contain structure.

## Random walks and spurious correlation

A **random walk** adds a random step to the previous value: $y_t = y_{t-1} + \varepsilon_t$. Stock prices and exchange rates behave much like this. Its best forecast is simply the last value, and its uncertainty grows without limit: after $h$ steps, the variance is $h$ times that of one step.

Random walks set a famous trap. Generate two completely independent random walks and regress one on the other: you will often find a large R² and a "highly significant" slope. Both wander, and wandering series line up by chance. This is **spurious regression**, and it is why you should difference trending series, or test properly for a genuine long-run relationship (*cointegration*), before reading anything into the correlation between them. A strong correlation between two series that both grew over the last decade, such as a company's revenue and the number of electric cars sold, says almost nothing.

:::exercise
id: ts-acf
title: Autocorrelation, differencing and the Ljung–Box test
--- prompt
Write three functions with NumPy:

- `acf(x, nlags)`: return an array of the autocorrelations $r_0, r_1, \dots, r_{nlags}$, using the formula in the lesson. The mean and the denominator use the whole series, and $r_0 = 1$.
- `difference(x, lag=1)`: return the array of `x[t] - x[t - lag]` for every `t` from `lag` onward.
- `ljung_box(x, h)`: return `(Q, p)`, the Ljung–Box statistic over lags 1 to `h` and its p-value from a chi-squared distribution with `h` degrees of freedom (`scipy.stats.chi2.sf`).
--- starter
import numpy as np
from scipy import stats


def acf(x, nlags):
    x = np.asarray(x, dtype=float)
    return np.array([np.corrcoef(x[k:], x[:len(x) - k])[0, 1] if k else 1.0 for k in range(nlags + 1)])


def difference(x, lag=1):
    return np.asarray(x, dtype=float)


def ljung_box(x, h):
    return 0.0, 1.0
--- solution
import numpy as np
from scipy import stats


def acf(x, nlags):
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    denom = np.sum(d ** 2)
    return np.array([np.sum(d[k:] * d[:len(d) - k]) / denom for k in range(nlags + 1)])


def difference(x, lag=1):
    x = np.asarray(x, dtype=float)
    return x[lag:] - x[:-lag]


def ljung_box(x, h):
    n = len(x)
    r = acf(x, h)[1:]
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, h + 1)))
    return float(q), float(stats.chi2.sf(q, h))
--- tests
import numpy as np
from statsmodels.tsa.stattools import acf as sm_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

rng = np.random.default_rng(0)
t = np.arange(120)
x = 0.5 * t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(size=120)
r = np.asarray(acf(x, 24))
assert r.shape == (25,), f"Return lags 0 to nlags; got shape {r.shape}"
assert abs(r[0] - 1) < 1e-12, "r_0 is always 1"
assert np.allclose(r, sm_acf(x, nlags=24, fft=False)), "Use the full-series mean and the full-series sum of squares as the denominator"

assert np.array_equal(difference([1, 4, 9, 16], 1), [3, 5, 7])
assert np.array_equal(difference([1, 2, 3, 4, 5, 6], 3), [3, 3, 3]), "A seasonal difference subtracts the value one season back"

noise = rng.normal(size=200)
q, p = ljung_box(noise, 10)
ref = acorr_ljungbox(noise, lags=[10])
assert abs(q - float(ref["lb_stat"].iloc[0])) < 1e-8, "Q should match statsmodels"
assert abs(p - float(ref["lb_pvalue"].iloc[0])) < 1e-8
q2, p2 = ljung_box(x, 10)
assert p2 < 1e-6, "A trending, seasonal series is far from white noise"
--- hint
Subtract the mean once, then for each lag `k` multiply the centred series with itself shifted by `k`: `d[k:] * d[:len(d) - k]`. For Ljung–Box, reuse `acf` and divide each squared autocorrelation by `n - k`.
:::

:::quiz
Q: A monthly sales series rises steadily and peaks every December. What would its ACF show?
+ A slow decay, with bumps at lags 12, 24 and 36
- Values all inside the ±1.96/√n band, because the trend and the season cancel out
- A single spike at lag 1 and nothing after
- Negative values at every lag
E: Trends make autocorrelations decay slowly, and seasonality adds peaks at multiples of the period.

Q: Which transformation turns a series whose seasonal swings grow in proportion to its level into one with constant swings?
+ Taking logarithms
- First differencing
- Adding a constant
- Seasonal differencing
E: Logs turn multiplicative patterns into additive ones.

Q: A random walk has steps with standard deviation 2. What is the standard deviation of its value 9 steps ahead, given today's value?
= 6
E: The variance grows linearly: 9 × 2² = 36, so the standard deviation is 6.

Q: What does a small p-value from a Ljung–Box test on a model's residuals tell you?
+ The model has missed some structure
- The model fits the training data perfectly
- The series has no trend left to remove
- The forecasts are unbiased
E: The residuals are still autocorrelated. Good residuals look like white noise, so a good model should pass this test.

Q: You regress one random walk on another, completely independent one, and get R² = 0.7 with a tiny p-value. What is the best explanation?
+ Spurious regression: two wandering series often line up by chance
- The two series are causally linked
- The sample is too small to detect anything
- Random walks are always stationary
E: Difference the series, or test for cointegration, before trusting such a relationship.

Q: Which statement about the ADF and KPSS tests is correct?
+ Their null hypotheses are opposite
- Both take stationarity as the null hypothesis
- Both test for seasonality of any period
- They can only be used on white noise
E: ADF's null is that the series needs differencing, and KPSS's null is that it's already stationary. Using both gives a fuller picture.
:::
