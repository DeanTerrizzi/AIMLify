---
id: feature-engineering
title: Feature Engineering
summary: Turn raw columns into signals a model can use. Scaling and transforms, encoding categories (one-hot, target encoding, hashing), time and cyclical features, text, and pipelines that keep it all leak-free.
minutes: 22
xp: 85
tags: ml projects, feature engineering, encoding, pipelines
added: 0.5.0
---

On tabular data, good features usually matter more than the choice of algorithm. Feature engineering means expressing what you know about the problem in a form the model can use: a ratio it would struggle to discover, a date broken into the parts that matter, a category turned into numbers without losing its meaning.

## Numeric features

- **Scaling.** Models that use distances or gradients (k-NN, SVMs, linear models with regularisation, neural networks) need features on comparable scales. **Standardise** (subtract the mean, divide by the standard deviation) or **min–max scale** to $[0, 1]$. Tree-based models split on thresholds and don't care about scale.
- **Skew.** Incomes, prices and counts are often heavily right-skewed. A $\log(1 + x)$ transform tames the long tail and often makes relationships closer to linear.
- **Outliers.** Clip extreme values at chosen percentiles (*winsorise*) when a few wild values would otherwise dominate.
- **Ratios and interactions.** Price per square metre, spend per visit, clicks divided by impressions. A tree needs many splits to approximate a ratio that you can simply hand it.
- **Binning** turns a number into ranges (age groups). It's occasionally useful for interpretability, but it throws away information, so don't do it by default.

## Categorical features

| Method | How it works | Good for | Watch out for |
|---|---|---|---|
| **One-hot** | one 0/1 column per category | few categories | explodes with many categories |
| **Ordinal** | categories mapped to 1, 2, 3, … | genuinely ordered levels (S < M < L), and trees | invents an order for unordered categories |
| **Target encoding** | replace a category by the average target within it | high cardinality (thousands of ZIP codes) | leakage, unless computed carefully |
| **Hashing** | hash each category into one of $k$ buckets | huge or open-ended vocabularies | collisions, and the result isn't interpretable |
| **Learned embeddings** | a trainable vector per category | neural networks with lots of data | needs plenty of data per category |

**Target encoding** needs two safeguards. First, **smoothing**: a category seen twice shouldn't get an extreme average, so blend it with the global mean,

$$\text{enc}(c) = \frac{n_c\,\bar{y}_c + m\,\bar{y}}{n_c + m},$$

where $n_c$ is the category's count, $\bar{y}_c$ its target mean, $\bar{y}$ the global mean, and $m$ a smoothing strength. Second, **out-of-fold computation**: encode each training row using statistics from the *other* folds only, otherwise the row's own label leaks into its feature.

Group rare categories into an "other" bucket, and decide in advance what happens to categories that first appear in production.

## Time features

From a timestamp you can extract the hour, day of week, month, holiday flags, and "time since" features (days since last purchase, account age). Hours and months are **cyclical**: 23:00 is close to 00:00, but as numbers they're 23 apart. Encode them as a point on a circle:

$$\big(\sin(2\pi\,h / 24),\ \cos(2\pi\,h / 24)\big).$$

**Lags and rolling windows** (sales yesterday, average over the last seven days) are powerful, and they're the easiest place to leak the future. Always compute them from data strictly before the moment of prediction.

## Text and missingness

For text, start with bag-of-words or TF-IDF features, then move to embeddings from a pretrained language model (covered in later tracks). Missing values can be informative: a **missing indicator** column ("income was not provided") lets the model use that signal.

## Pipelines: fit on training data only

Every transformation that *learns* something (the mean for scaling, the categories for one-hot, target averages, imputation values) must be fitted on the training data and then applied unchanged to validation and test data. Bundle the steps into a pipeline object so this happens automatically, including inside cross-validation:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

prep = ColumnTransformer([
    ("num", StandardScaler(), ["age", "spend"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan", "country"]),
])
model = make_pipeline(prep, LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)          # every step is fitted on training data only
```

The same pipeline object is what you deploy, so the production code can't drift from the code you evaluated.

:::exercise
id: proj-features
title: Cyclical time and smoothed target encoding
--- prompt
Write two feature transformers:

- `cyclical(values, period)` returns a NumPy array of shape `(n, 2)`: the sine and cosine of $2\pi \cdot \text{value} / \text{period}$.
- `target_encode(train_cats, train_y, test_cats, m=10.0)` returns a NumPy array with one encoding per **test** category, using the smoothed formula from the lesson with statistics from the training data only. Categories never seen in training get the global training mean.
--- starter
import numpy as np

def cyclical(values, period):
    v = np.asarray(values, dtype=float)
    return np.column_stack([v, v])


def target_encode(train_cats, train_y, test_cats, m=10.0):
    return np.zeros(len(test_cats))
--- solution
import numpy as np

def cyclical(values, period):
    angle = 2 * np.pi * np.asarray(values, dtype=float) / period
    return np.column_stack([np.sin(angle), np.cos(angle)])


def target_encode(train_cats, train_y, test_cats, m=10.0):
    train_y = np.asarray(train_y, dtype=float)
    global_mean = train_y.mean()
    sums, counts = {}, {}
    for c, y in zip(train_cats, train_y):
        sums[c] = sums.get(c, 0.0) + y
        counts[c] = counts.get(c, 0) + 1
    out = []
    for c in test_cats:
        n = counts.get(c, 0)
        out.append((sums.get(c, 0.0) + m * global_mean) / (n + m))
    return np.array(out)
--- tests
import numpy as np
h = cyclical([0, 6, 23], 24)
assert h.shape == (3, 2), "Return an (n, 2) array of sine and cosine"
assert np.allclose(h[1], [1, 0], atol=1e-12), "06:00 is a quarter of the way round the clock"
assert np.linalg.norm(h[2] - h[0]) < 0.3, "23:00 and 00:00 should be close together"
assert np.linalg.norm(cyclical([12], 24)[0] - h[0]) > 1.9, "Noon is opposite midnight"
enc = target_encode(["a", "a", "b", "c", "c", "c"], [1, 1, 0, 1, 0, 0], ["a", "b", "z"], m=2.0)
g = 0.5
assert np.allclose(enc, [(2 + 2 * g) / 4, (0 + 2 * g) / 3, g]), "Blend each category's mean with the global mean 0.5; unseen 'z' gets the global mean"
--- hint
For target encoding, first add up the target and count the rows for each training category in two dictionaries. Then each test category's encoding is `(sum + m * global_mean) / (count + m)`, with sum and count both 0 for unseen categories.
:::

:::quiz
Q: Which model needs feature scaling least?
+ A random forest
- k-nearest neighbours
- Logistic regression with L2 regularisation
- A neural network
E: Trees split on thresholds, which aren't affected by rescaling a feature.

Q: Why encode the hour of day as a sine and cosine pair?
+ So that 23:00 and 00:00 end up close together
- Because models can't read integers
- To make the feature positive
- To reduce the number of features
E: On a circle, the end of the day wraps round to the start.

Q: What goes wrong if you target-encode using each row's own label?
+ The feature leaks the label into the inputs
- Nothing, it's the standard method for categories
- Training becomes slower
- Categories can no longer be compared with each other
E: Validation scores then look far better than real performance. Use out-of-fold statistics, and smoothing for rare categories.

Q: Why put preprocessing steps inside a pipeline with the model?
+ So they're fitted on the training data only
- Pipelines make models more accurate by themselves
- scikit-learn refuses to fit a model outside one
- So preprocessing runs on the GPU with the model
E: Fitting a scaler or encoder on all the data before splitting leaks information from the test set. A pipeline also refits them within each cross-validation fold, and deploys them exactly as evaluated.
:::
