---
id: ml-forecasting
title: Machine Learning for Forecasting
summary: Turning forecasting into supervised learning. Lag, window and calendar features built without leakage, known and unknown future inputs, global models across thousands of series, strategies for forecasting many steps ahead, probabilistic forecasts with the pinball loss, deep forecasting models and time-series foundation models.
minutes: 28
xp: 100
tags: forecasting, feature-engineering, lightgbm, quantile-regression, deepar, foundation-models
added: 0.5.0
---

Classical methods model one series at a time from its own history. Real forecasting problems are often bigger and messier. A retailer must forecast 30,000 products in 1,000 stores every day, with prices, promotions, holidays and weather all pushing demand around. Here machine learning shines: one model can learn from all the series at once and use any input you can compute.

The evidence from competitions is instructive. In the M4 competition (100,000 series of many kinds, mostly without extra inputs), pure ML methods did poorly, and the winner was a hybrid of exponential smoothing and a neural network. In the M5 competition (Walmart sales, with prices, promotions and calendar events), the top entries were dominated by **gradient-boosted trees trained across all series**. With many related series and informative external inputs, ML wins. With a few short series and no extra information, classical methods are hard to beat.

## Forecasting as supervised learning

The trick is to build a table. Each row is one series at one point in time $t$, called the *forecast origin*. The features are things you could have known at time $t$, and the target is the value $h$ steps later, $y_{t+h}$. Any regression model can then learn the mapping.

### Features

- **Lags:** past values of the target, such as $y_{t-1}$, $y_{t-7}$ (same day last week) and $y_{t-364}$ (same day last year).
- **Window statistics:** the mean, standard deviation, minimum or maximum over a recent window, such as the last 7 or 28 days.
- **Calendar:** day of week, month, holidays, days until the next holiday, paydays.
- **Known future inputs:** things decided in advance, such as planned prices, promotions and opening hours. These can be used for the forecast period itself.
- **Unknown future inputs:** things like weather or competitors' prices. Their future values must themselves be forecast, or replaced by values known at time $t$.
- **Static features:** store, product category, region. These let one model treat different series differently.

Many series vary hugely in scale: one product sells 3 units a day and another 3,000. Models usually work better on **scaled or transformed targets**, for example dividing each series by its recent average, or taking $\log(1 + y)$, and converting back afterwards.

### Leakage, the cardinal sin

Leakage happens whenever a feature uses information that would not be available when the forecast is made. In time series it is easy to do by accident:

- **A window that includes the present.** A "7-day mean" that includes $y_t$ itself, when $y_t$ is what you are predicting. Compute window statistics on the series shifted by one step (or by $h$ steps).
- **Lags that cross series.** Shifting a stacked table without grouping by series puts the last value of product A into the first row of product B.
- **Statistics over the full dataset.** Scaling, target encoding or imputation computed on all the data, including the future.
- **Using actual values of unknown inputs.** Training on the weather that actually happened, when at forecast time you would only have a weather forecast. The model will look brilliant in testing and disappoint in production.
- **Random cross-validation.** Shuffling rows lets the model train on the future. The backtesting lesson covers how to evaluate properly.

## Global models

A **global model** is one model trained on all the series together, as opposed to one model per series. It has several advantages:

- It learns shared patterns, such as weekend peaks or holiday effects, from many series at once.
- It can forecast new or short series (the *cold-start* problem) using what similar series did.
- There is one model to train and monitor instead of 30,000.

Gradient-boosted trees such as LightGBM, with lag, window, calendar and price features, are the strong default here. They train quickly, handle missing values and categorical features, and are hard to beat.

## Forecasting many steps ahead

Forecasting 28 days ahead raises a problem: the lag-1 feature for day 28 is day 27, which you don't know yet. There are several strategies:

- **Recursive:** forecast one step, feed the forecast back in as a lag, and repeat. One model is enough, but errors compound.
- **Direct:** train a separate model for each horizon (1 day, 2 days, …, 28 days), each using only lags available at the origin. There are no compounding errors, but there are many models.
- **Multi-output:** one model predicts the whole horizon at once, which neural networks do naturally.
- **Horizon-aware features:** a single model where every lag is at least $h$ steps old, with the horizon as a feature.

## Probabilistic forecasts

A single number hides the most important question: how sure are we? Decisions about inventory, staffing and capacity depend on the *spread*. A shop deciding how much to stock needs a high quantile of demand, not the mean.

**Quantile regression** trains a model to predict a chosen quantile $q$ by minimising the **pinball loss**:

$$L_q(y, \hat{y}) = \max\big(q\,(y - \hat{y}),\; (q - 1)(y - \hat{y})\big)$$

For $q = 0.9$, under-forecasting costs 0.9 per unit and over-forecasting only 0.1. The model therefore aims high, and on average 90% of actual values fall below its forecast. Training models (or one multi-output model) for $q = 0.1$ and $q = 0.9$ gives an 80% prediction interval. LightGBM supports this directly with its quantile objective.

Check the result: the interval should contain the truth about 80% of the time on held-out data. **Conformal prediction** can adjust intervals to reach the stated coverage. Time series violate its usual assumption that observations are exchangeable, so use calibration windows that roll forward in time.

The quantile you need comes from the costs. If each unsold item costs £2 and each missed sale costs £8, the best stock level is the $8 / (8 + 2) = 0.8$ quantile of demand, the classic **newsvendor** result.

## Deep learning for forecasting

- **DeepAR** (2017) is a recurrent network trained globally across series. At each step it outputs the parameters of a probability distribution, so it produces forecasts with uncertainty.
- **N-BEATS** (2019) stacks fully connected blocks that each produce part of the forecast and remove what they explain from the input. A variant splits the forecast into interpretable trend and seasonal parts. It beat the M4 winner on the M4 data.
- **The Temporal Fusion Transformer** (2019) combines recurrent layers, attention and gating, handles static, known and unknown inputs separately, and outputs quantiles.
- **PatchTST** (2022) cuts each series into patches that serve as tokens, much like a vision transformer.

Keep a healthy scepticism. A 2022 study showed that a simple linear model beat several published transformer forecasters on popular long-horizon benchmarks. Strong baselines and careful backtests matter more than architecture.

### Foundation models for time series

Following LLMs, several groups have pretrained large models on enormous collections of time series:

- **Chronos** (2024) scales each series, rounds its values into a fixed set of bins, and trains a language-model architecture on the resulting tokens. **Chronos-2** (2025) reads patches instead, and can use external inputs, including ones known in advance such as planned prices.
- **TimesFM** and **Moirai** also use patches, and are trained on billions of time points from many domains.

They produce **zero-shot** forecasts for series they have never seen, often matching models trained on the series itself. They are an excellent quick baseline. But not all of them can use external inputs, and on rich business data a well-built LightGBM model with good features often wins. As always, test on your own data.

:::exercise
id: ts-lag-features
title: Leak-free features and the pinball loss
--- prompt
Write three functions:

- `make_features(df, lags, windows)`: `df` is a pandas DataFrame with columns `series`, `t` and `y`, sorted by series and then by time. Return a copy with these columns added:
  - for each `k` in `lags`, a column `lag_k` holding the value `k` steps earlier **in the same series** (missing values where there is no such step);
  - for each `w` in `windows`, a column `roll_mean_w` holding the mean of the previous `w` values in the same series, **not including the current one** (missing until `w` previous values exist).
- `pinball_loss(y, pred, q)`: the mean pinball loss for quantile `q`.
- `coverage(y, lower, upper)`: the fraction of values with `lower <= y <= upper`.
--- starter
import numpy as np
import pandas as pd


def make_features(df, lags, windows):
    out = df.copy()
    for k in lags:
        out[f"lag_{k}"] = out["y"].shift(k)
    for w in windows:
        out[f"roll_mean_{w}"] = out["y"].rolling(w).mean()
    return out


def pinball_loss(y, pred, q):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))


def coverage(y, lower, upper):
    return 0.0
--- solution
import numpy as np
import pandas as pd


def make_features(df, lags, windows):
    out = df.copy()
    grouped = out.groupby("series")["y"]
    for k in lags:
        out[f"lag_{k}"] = grouped.shift(k)
    for w in windows:
        out[f"roll_mean_{w}"] = grouped.transform(lambda s: s.shift(1).rolling(w).mean())
    return out


def pinball_loss(y, pred, q):
    diff = np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def coverage(y, lower, upper):
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))
--- tests
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "series": ["a"] * 5 + ["b"] * 5,
    "t": list(range(5)) * 2,
    "y": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0],
})
out = make_features(df, lags=[1, 2], windows=[2])
assert len(out) == len(df) and "y" in out, "Return the original rows with new columns added"
a = out[out.series == "a"]
b = out[out.series == "b"]
assert np.allclose(a.lag_1.iloc[1:], [1, 2, 3, 4]) and np.isnan(a.lag_1.iloc[0])
assert np.isnan(b.lag_1.iloc[0]), "Lags must not cross from one series into the next"
assert np.isnan(b.lag_2.iloc[1]) and np.allclose(b.lag_2.iloc[2:], [10, 20, 30])
assert np.isnan(a.roll_mean_2.iloc[1]), "A 2-step window needs two previous values"
assert np.allclose(a.roll_mean_2.iloc[2:], [1.5, 2.5, 3.5]), "The window must end at the previous value: it can't include y at time t"
assert np.isnan(b.roll_mean_2.iloc[0]) and np.isnan(b.roll_mean_2.iloc[1]), "Windows must not reach into another series"
assert np.allclose(b.roll_mean_2.iloc[2:], [15, 25, 35])

assert abs(pinball_loss([10, 10], [8, 12], 0.9) - 1.0) < 1e-12, "Under-forecasting by 2 costs 1.8 at q = 0.9; over-forecasting by 2 costs 0.2"
assert abs(pinball_loss([10, 10], [8, 12], 0.5) - 1.0) < 1e-12, "At q = 0.5 the pinball loss is half the absolute error"
assert abs(pinball_loss([5.0], [5.0], 0.3)) < 1e-12
assert abs(coverage([1, 5, 3, 4], [0, 0, 4, 4], [2, 4, 6, 4]) - 0.5) < 1e-12, "Interval ends count as inside"
uneven = make_features(pd.DataFrame({"series": ["c"] * 4, "t": range(4), "y": [1.0, 2.0, 9.0, 5.0]}), lags=[1], windows=[3])
assert np.isclose(uneven.roll_mean_3.iloc[3], 4.0), "The mean of 1, 2 and 9 is 4"
assert abs(pinball_loss([10], [8], 0.9) - 1.8) < 1e-12 and abs(pinball_loss([10], [12], 0.9) - 0.2) < 1e-12, "Check each side on its own: 0.9 × 2 for forecasting too low, 0.1 × 2 for too high"
assert abs(pinball_loss([10, 10, 10], [10, 10, 8], 0.5) - 1 / 3) < 1e-12 and abs(coverage([1, 5, 9], [0, 0, 0], [2, 4, 6]) - 1 / 3) < 1e-12, "Average over all the points"
--- hint
`df.groupby("series")["y"].shift(k)` shifts within each series. For the windows, use `transform` with a function that shifts each series by one step before taking `rolling(w).mean()`.
:::

:::quiz
Q: A feature called "mean of the last 7 days" is computed with `y.rolling(7).mean()` and used to predict `y` on the same day. What is wrong?
+ The window includes the value being predicted
- Rolling means can't be used as inputs to tree-based models
- Seven days is too short a window
- Nothing, as long as the data is sorted by time
E: The feature leaks the target. Shift the series by at least one step (or by the forecast horizon) before computing window statistics.

Q: Why did gradient-boosted trees trained across all series dominate the M5 competition but not M4?
+ M5's series were related, and came with useful inputs
- M5 had fewer series, so each of them got more of the training
- Trees can't model seasonality, and M4's series all had some
- M4 banned machine learning, so only statistical models entered
E: M5 had prices, promotions and calendar events to learn from, and M4 didn't. Global ML models shine when they can share patterns across series and use informative external inputs.

Q: A model is trained with the pinball loss at q = 0.9. Roughly what fraction of actual values should fall below its forecasts on new data?
= 0.9
E: Under-forecasting costs nine times as much as over-forecasting, which pushes the forecast up to the 90th percentile.

Q: Each unsold item costs £2 and each missed sale costs £8. Which quantile of demand should you stock to?
= 0.8
E: The newsvendor rule: missed-sale cost / (missed-sale cost + unsold cost) = 8 / 10.

Q: What is the main drawback of the recursive multi-step strategy?
+ Each forecast is fed back in, so errors compound
- It needs a separate model for every horizon, which takes far longer to train and maintain
- It can't use lag features
- It only works for one-step forecasts
E: Direct and multi-output strategies avoid compounding, at the cost of more models or a more complex model.

Q: You train a demand model using the actual daily temperature as a feature. Why might it disappoint in production?
+ It won't have the actual temperature in advance
- Temperature is never related to demand once the season is known
- Tree models can't use continuous features such as temperature
- Temperature data contains no seasonality
E: At forecast time only a temperature forecast is available. Train on the values you will actually have when forecasting, such as historical weather forecasts.
:::
