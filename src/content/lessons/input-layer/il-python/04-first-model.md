---
id: first-model
title: Your First Model from Scratch
summary: Fit a straight line to data with nothing but NumPy, measure its error, and predict, the whole ML loop in thirty lines.
minutes: 20
xp: 70
tags: linear regression, numpy, first model
---

Time to build a model end to end. The task: predict a house's price from its size. The model is a straight line, $\hat y = wx + b$, with two parameters, the slope $w$ and the intercept $b$.

## Step 1: the loss

We need a number that says how wrong a line is. The **mean squared error** averages the squared gaps between predictions and the truth:

$$\text{MSE}(w, b) = \frac{1}{n}\sum_{i=1}^{n} \big(y_i - (w x_i + b)\big)^2$$

Squaring makes every error positive and punishes big misses much more than small ones.

## Step 2: find the best parameters

For a straight line, the minimum of the MSE has a closed form. Setting the derivatives with respect to $w$ and $b$ to zero gives

$$w = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sum_i (x_i - \bar x)^2}, \qquad b = \bar y - w\bar x.$$

The slope is the covariance of $x$ and $y$ divided by the variance of $x$; the intercept makes the line pass through the point of averages $(\bar x, \bar y)$. You'll derive it properly in the Calculus module. For now, notice that "training" here is just arithmetic.

:::widget linear-regression
:::

## Step 3: predict and evaluate

```python
import numpy as np

rng = np.random.default_rng(42)
size = rng.uniform(50, 250, 200)                     # square metres
price = 1500 * size + 40_000 + rng.normal(0, 30_000, 200)

# Hold out 25% of the data for testing.
idx = rng.permutation(200)
train, test = idx[:150], idx[150:]

xm, ym = size[train].mean(), price[train].mean()
w = np.sum((size[train] - xm) * (price[train] - ym)) / np.sum((size[train] - xm) ** 2)
b = ym - w * xm

pred = w * size[test] + b
rmse = np.sqrt(np.mean((price[test] - pred) ** 2))
print(f"price ≈ {w:.0f} × size + {b:.0f}; test RMSE ≈ {rmse:,.0f}")
```

The square root of the MSE (**RMSE**) is back in the units of the target, so you can say "the model is typically off by about 30,000". That's the noise we added, which is the best any model could do here.

:::callout key The whole loop, in miniature
Data → model family → loss → fit on training data → evaluate on held-out data. Every model in this app, up to a transformer with billions of parameters, follows the same loop. The only differences are the size of the model family and the method used to search it.
:::

:::exercise
id: first-model-fit-line
title: Fit and use a line
--- prompt
Write `fit_line(x, y)` that returns the least-squares `(w, b)` for the model $\hat y = wx + b$, using the closed-form formulas above. Then write `rmse(y_true, y_pred)` that returns the root mean squared error.
--- starter
import numpy as np

def fit_line(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return 0.0, 0.0

def rmse(y_true, y_pred):
    return 0.0
--- solution
import numpy as np

def fit_line(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xm, ym = x.mean(), y.mean()
    w = np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2)
    return w, ym - w * xm

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
--- tests
import numpy as np
w, b = fit_line([0, 1, 2, 3], [1, 3, 5, 7])
assert abs(w - 2) < 1e-9 and abs(b - 1) < 1e-9, "On y = 2x + 1 exactly, the fit should recover w = 2 and b = 1"
rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 500)
y = 3 * x - 4 + rng.normal(0, 1, 500)
w, b = fit_line(x, y)
w_ref, b_ref = np.polyfit(x, y, 1)
assert abs(w - w_ref) < 1e-8 and abs(b - b_ref) < 1e-8, "Should match NumPy's least-squares fit"
assert abs(rmse([1, 2, 3], [1, 2, 3])) < 1e-12, "Perfect predictions have RMSE 0"
assert abs(rmse([0, 0], [3, 4]) - np.sqrt(12.5)) < 1e-12, "RMSE of errors 3 and 4 is sqrt((9 + 16) / 2)"
assert abs(rmse([0, 0, 0], [0, 0, 3]) - np.sqrt(3)) < 1e-12, "Average the squared errors over all the examples"
--- hint
Center `x` and `y` by subtracting their means, then use the covariance-over-variance formula for `w`.
:::

:::quiz
Q: The least-squares line always passes through which point?
- The origin (0, 0)
+ The point of averages (x̄, ȳ)
- The first data point
E: The intercept is b = ȳ − w x̄, so x = x̄ gives a prediction of exactly ȳ.

Q: Why do we report RMSE rather than MSE to a non-technical audience?
+ RMSE is in the same units as the target, so it reads as a typical error
- RMSE is always smaller, so the model looks better
- MSE cannot be computed on test data
E: Squaring changes the units (dollars squared); the square root brings them back.

Q: A model's errors on four test houses are 10, −10, 20 and −20 (thousands). What is the RMSE, in thousands?
= sqrt(250)
E: The squared errors are 100, 100, 400 and 400; their mean is 250, and √250 ≈ 15.8.
:::
