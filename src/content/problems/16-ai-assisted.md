---
topic: ai-assisted
---

:::problem
id: assist-kfold
title: The Assistant's K-Fold Splitter
difficulty: 2
tags: cross-validation, numpy, code review
added: 0.5.0
--- prompt
You asked an AI assistant for `kfold_indices(n, k, seed=0)`. It should return a list of `k` pairs `(train_idx, val_idx)`:

- shuffle `0 … n-1` once using `np.random.default_rng(seed)`;
- split the shuffled indices into `k` folds whose sizes differ by at most one;
- use each fold once as the validation set, with all the other indices as training.

The draft runs without errors, but it is wrong in more than one way. Find the bugs and fix them.
--- assistant
import numpy as np

def kfold_indices(n, k, seed=0):
    idx = np.arange(n)
    np.random.shuffle(idx)
    size = n // k
    folds = []
    for i in range(k):
        val = idx[i * size:(i + 1) * size]
        train = np.concatenate([idx[:i * size], idx[(i + 1) * size + 1:]])
        folds.append((train, val))
    return folds
--- reference
import numpy as np

def kfold_indices(n, k, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        out.append((train, folds[i]))
    return out
--- tests
import numpy as np
f = kfold_indices(10, 3, seed=1)
assert len(f) == 3, "Return k folds"
vals = np.concatenate([v for _, v in f])
assert sorted(vals.tolist()) == list(range(10)), "Every sample must be validated exactly once, including the leftovers when k doesn't divide n"
sizes = sorted(len(v) for _, v in f)
assert sizes[-1] - sizes[0] <= 1, "Fold sizes should differ by at most one"
for tr, va in f:
    assert not set(tr.tolist()) & set(va.tolist()), "Training and validation must not overlap"
    assert len(tr) + len(va) == 10, "Every sample outside the validation fold belongs in training"
a = kfold_indices(12, 4, seed=7)
b = kfold_indices(12, 4, seed=7)
assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b)), "The same seed must give the same split"
c = kfold_indices(12, 4, seed=8)
assert not all(np.array_equal(x[1], y[1]) for x, y in zip(a, c)), "A different seed should give a different split"
--- hint
Read the draft line by line and ask of each one: does this use the `seed`? What happens to the last `n % k` indices? Which index does the training slice skip?
--- hint
`np.array_split` makes folds whose sizes differ by at most one, and `np.random.default_rng(seed).permutation(n)` is a reproducible shuffle.
--- solution
The draft has three bugs, and none of them crashes:

1. **It ignores the seed.** `np.random.shuffle` uses the global generator, so two runs give different splits and results can't be reproduced. Use `np.random.default_rng(seed).permutation(n)`.
2. **It drops the remainder.** `n // k` folds of equal size cover only `k * (n // k)` indices, so up to `k - 1` samples are never validated. `np.array_split` spreads the leftovers across the first folds.
3. **It loses a training sample.** The `+ 1` in `idx[(i + 1) * size + 1:]` skips one index in every fold.

The lesson is about reviewing, not typing: AI drafts often look idiomatic and pass a quick glance. Check every line against the specification, and write tests for the edge cases (here, `n` not divisible by `k`, and reproducibility).
:::

:::problem
id: assist-auc
title: The Assistant's ROC AUC
difficulty: 2
tags: metrics, auc, ranking, code review
added: 0.5.0
--- prompt
Write `roc_auc(y_true, scores)`: the probability that a randomly chosen positive gets a higher score than a randomly chosen negative, with ties counting as one half. Labels are 0 and 1.

The assistant used the rank-sum trick (the Mann–Whitney statistic), which is the right idea and runs in $O(n \log n)$. But its answers disagree with the definition. Fix it.
--- assistant
import numpy as np

def roc_auc(y_true, scores):
    y = np.asarray(y_true)
    ranks = np.empty(len(y))
    ranks[np.argsort(scores)] = np.arange(len(y))
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
--- reference
import numpy as np

def roc_auc(y_true, scores):
    y = np.asarray(y_true).astype(bool)
    _, inv, counts = np.unique(np.asarray(scores, dtype=float), return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2   # 1-based average rank of each distinct score
    ranks = avg_rank[inv]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
--- tests
import numpy as np
def brute(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    return np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
assert abs(roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) - 0.75) < 1e-12, "The classic example has AUC 0.75"
assert abs(roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) - 1.0) < 1e-12, "A perfect ranking gives 1"
assert abs(roc_auc([0, 1], [0.5, 0.5]) - 0.5) < 1e-12, "A tie between a positive and a negative counts as one half"
rng = np.random.default_rng(0)
y = rng.integers(0, 2, 300)
s = np.round(rng.normal(size=300) + y, 1)
assert abs(roc_auc(y, s) - brute(y, s)) < 1e-12, "Must match the pairwise definition, ties included"
--- hint
Work the first example by hand. The textbook formula $U = R_+ - n_+(n_+ + 1)/2$ assumes ranks start at 1. Where do the draft's ranks start?
--- hint
Tied scores must share their average rank. `np.unique(..., return_inverse=True, return_counts=True)` gives you each distinct score's count; the average 1-based rank of a group is its cumulative count minus `(count - 1) / 2`.
--- solution
AUC equals the Mann–Whitney statistic: with $R_+$ the sum of the positives' ranks (smallest score = rank 1),

$$\text{AUC} = \frac{R_+ - n_+(n_+ + 1)/2}{n_+ n_-}.$$

The draft has two bugs:

1. **Off-by-one ranks.** `np.arange` gives ranks starting at 0, but the formula assumes they start at 1. Every positive's rank is one too small, so the result is biased low (0.25 instead of 0.75 on the first test).
2. **Ties broken arbitrarily.** `argsort` gives tied scores different ranks, so a tie counts as a win or a loss rather than a half. Rounded scores and probability outputs tie often. Give each tied group its average rank.

A brute-force check over all pairs, as in the tests, is the fastest way to catch both bugs. It's worth writing one whenever you accept a clever formula from an assistant.
:::

:::problem
id: assist-minibatches
title: The Assistant's Minibatch Loader
difficulty: 1
tags: training loop, numpy, code review
added: 0.5.0
--- prompt
`minibatches(X, y, batch_size, rng)` should yield `(X_batch, y_batch)` pairs that:

- cover every row exactly once per call (one epoch);
- come in a fresh random order drawn from `rng`, a NumPy `Generator`;
- keep each row of `X` with its own label;
- include a final, smaller batch when `batch_size` doesn't divide the number of rows.

The assistant's generator runs and the batches have the right shapes. A model trained with it would quietly learn nothing. Fix it.
--- assistant
import numpy as np

def minibatches(X, y, batch_size, rng):
    X = X[rng.permutation(len(X))]
    y = y[rng.permutation(len(y))]
    for start in range(0, len(X) - batch_size + 1, batch_size):
        yield X[start:start + batch_size], y[start:start + batch_size]
--- reference
import numpy as np

def minibatches(X, y, batch_size, rng):
    order = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        idx = order[start:start + batch_size]
        yield X[idx], y[idx]
--- tests
import numpy as np
X = np.arange(10).reshape(10, 1) * 1.0
y = np.arange(10) * 10
batches = list(minibatches(X, y, 4, np.random.default_rng(0)))
assert all(np.array_equal(xb[:, 0] * 10, yb) for xb, yb in batches), "Each row of X must stay with its own label: use one permutation for both"
assert [len(yb) for _, yb in batches] == [4, 4, 2], "Keep the final smaller batch so no row is skipped"
seen = np.concatenate([yb for _, yb in batches])
assert sorted(seen.tolist()) == list(range(0, 100, 10)), "Every row appears exactly once per epoch"
rng = np.random.default_rng(1)
e1 = np.concatenate([yb for _, yb in minibatches(X, y, 4, rng)])
e2 = np.concatenate([yb for _, yb in minibatches(X, y, 4, rng)])
assert not np.array_equal(e1, e2), "Each epoch should use a fresh order from the generator"
--- hint
Two calls to `rng.permutation` return two *different* orders. What does that do to the pairing of rows and labels?
--- solution
Two bugs, and the first is serious:

1. **Labels are shuffled separately from the rows.** Two calls to `rng.permutation` give two different orders, so every row is paired with a random label. Training "works" (the loss goes down a little, by memorising noise) but the model learns nothing real. Draw one permutation and index both arrays with it.
2. **The last partial batch is dropped.** `range(0, len(X) - batch_size + 1, batch_size)` stops before the leftovers, so some rows are never trained on in that epoch. Loop `range(0, len(X), batch_size)` and let the last slice be short.

When a model trains but won't beat a trivial baseline, check the data pipeline before the model: shuffled labels are a classic cause.
:::

:::problem
id: assist-rolling-feature
title: The Assistant's Rolling Sales Feature
difficulty: 3
tags: pandas, leakage, time series, code review
added: 0.5.0
--- prompt
A forecasting model needs a feature `avg_7d`: for each store and day, the mean of that store's sales over the **previous** seven days. It must not include the day itself, because you won't know that day's sales when you predict it. Use fewer days if fewer exist, and NaN if there are none.

`df` has columns `store`, `date` and `sales`, one row per store per day, in any order. `add_avg_7d(df)` should return a new DataFrame with the extra column, without modifying `df`.

The assistant's draft is short and tidy. It also leaks the future and mixes stores together. Fix it.
--- assistant
import pandas as pd

def add_avg_7d(df):
    df = df.sort_values("date")
    df["avg_7d"] = df["sales"].rolling(7, min_periods=1).mean()
    return df
--- reference
import pandas as pd

def add_avg_7d(df):
    out = df.sort_values(["store", "date"]).copy()
    out["avg_7d"] = out.groupby("store")["sales"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    return out
--- tests
import numpy as np
import pandas as pd
dates = pd.date_range("2026-01-01", periods=10)
df = pd.DataFrame({"store": ["A"] * 10 + ["B"] * 10, "date": list(dates) * 2, "sales": [float(v) for v in range(1, 11)] + [100.0] * 10})
df = df.sample(frac=1, random_state=0).reset_index(drop=True)
before = df.copy()
out = add_avg_7d(df)
assert df.equals(before), "Don't modify the caller's DataFrame"
get = lambda s, d: out[(out.store == s) & (out.date == dates[d])]["avg_7d"].item()
assert np.isnan(get("A", 0)), "The first day has no history, so the feature is NaN"
assert get("A", 1) == 1.0, "Day 2 sees only day 1: the current day's sales aren't known yet"
assert get("A", 9) == np.mean(range(3, 10)), "Day 10 averages days 3 to 9"
assert get("B", 5) == 100.0, "Each store's window must contain only its own sales"
squares = add_avg_7d(pd.DataFrame({"store": "C", "date": dates, "sales": [float(v * v) for v in range(1, 11)]}))
assert squares["avg_7d"].iloc[-1] == 40.0, "The mean of 9, 16, 25, 36, 49, 64 and 81 is 40"
--- hint
At prediction time for day $t$, which days' sales do you actually have? `shift(1)` moves every value one row later.
--- hint
`groupby("store")["sales"].transform(...)` applies a function to each store's series separately and lines the result up with the original rows.
--- solution
Three problems, two of them leakage:

1. **The window includes today.** `rolling(7)` at day $t$ averages days $t-6$ to $t$, so the feature contains the very value the model is trying to predict. Offline metrics look superb; in production the feature isn't available. Shift by one day first: `s.shift(1).rolling(7, min_periods=1).mean()`.
2. **Stores are mixed.** Sorting by date and rolling over the whole frame averages store A's sales with store B's. Group by store.
3. **Ordering.** Rolling by row count only means "previous seven days" when each group is sorted by date. Sort by `["store", "date"]` first.

Leakage through features computed with future information is one of the most common ways a model looks great offline and fails in production. Whenever an assistant writes a time-based feature, ask: *could I compute this value at the moment of prediction?*
:::

:::problem
id: assist-top-p
title: The Assistant's Nucleus Sampling
difficulty: 3
tags: llms, decoding, top-p, code review
added: 0.5.0
--- prompt
`top_p_filter(probs, p)` should implement the filtering step of nucleus (top-p) sampling:

- take tokens from most to least likely until their total probability reaches at least `p`;
- set every other token's probability to zero;
- renormalise so the result sums to 1.

The most likely token must always survive, however small `p` is. Fix the assistant's draft.
--- assistant
import numpy as np

def top_p_filter(probs, p):
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(probs)
    cum = np.cumsum(probs[order])
    keep = order[cum <= p]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out
--- reference
import numpy as np

def top_p_filter(probs, p):
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(probs)[::-1]
    cum = np.cumsum(probs[order])
    n_keep = int(np.searchsorted(cum, p)) + 1   # include the token that takes the total past p
    keep = order[:min(n_keep, len(probs))]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()
--- tests
import numpy as np
probs = np.array([0.05, 0.5, 0.15, 0.3])
assert np.allclose(top_p_filter(probs, 0.7), [0, 0.5 / 0.8, 0, 0.3 / 0.8]), "Keep the most likely tokens until their total reaches p (0.5 + 0.3 here), then renormalise"
assert abs(top_p_filter(probs, 0.9).sum() - 1) < 1e-12, "The result must be a probability distribution"
assert np.allclose(top_p_filter(probs, 0.9), [0, 0.5 / 0.95, 0.15 / 0.95, 0.3 / 0.95]), "0.5 + 0.3 = 0.8 is short of 0.9, so the 0.15 token is needed too"
assert np.allclose(top_p_filter(probs, 0.01), [0, 1, 0, 0]), "The most likely token always survives"
assert np.allclose(top_p_filter(probs, 1.0), probs), "p = 1 keeps every token"
--- hint
Which way does `np.argsort` sort? And with `cum <= p`, what happens to the token whose probability takes the running total past `p`?
--- hint
`np.searchsorted(cum, p)` finds the first position where the running total reaches `p`. Keep everything up to and including it.
--- solution
Three bugs:

1. **Wrong order.** `np.argsort` sorts ascending, so the draft keeps the *least* likely tokens: exactly the junk top-p sampling exists to cut. Reverse it.
2. **Off by one at the threshold.** `cum <= p` keeps only tokens whose running total stays at or below `p`, so it drops the token that crosses `p`. With a dominant token (say 0.9 and `p = 0.5`) it keeps nothing at all. The nucleus is the *smallest* set whose total is at least `p`, so include the crossing token.
3. **No renormalisation.** After zeroing the tail, the probabilities no longer sum to 1, and sampling from them is wrong. Divide by the kept total.

Decoding bugs are easy to miss because the model still produces fluent text. Small, exact tests like these catch them.
:::

:::problem
id: assist-early-stopping
title: The Assistant's Early Stopping
difficulty: 2
tags: training loop, regularisation, code review
added: 0.5.0
--- prompt
`early_stop(val_losses, patience, min_delta=0.0)` replays a training run from its validation losses:

- track the best loss so far; an epoch counts as an improvement only if it beats the best by more than `min_delta`;
- stop after `patience` consecutive epochs without improvement;
- return `(best_epoch, stop_epoch)`: the epoch (counting from 0) whose weights you should restore, and the epoch at which training stopped. If it never stops, `stop_epoch` is the last epoch.

The assistant's version has three bugs. Find them.
--- assistant
def early_stop(val_losses, patience, min_delta=0.0):
    best = float("inf")
    best_epoch = 0
    wait = 0
    for epoch, loss in enumerate(val_losses):
        if loss < best - min_delta:
            best = loss
            wait = 0
        else:
            wait += 1
            if wait > patience:
                return epoch, epoch
    return best_epoch, len(val_losses) - 1
--- reference
def early_stop(val_losses, patience, min_delta=0.0):
    best = float("inf")
    best_epoch = 0
    wait = 0
    for epoch, loss in enumerate(val_losses):
        if loss < best - min_delta:
            best, best_epoch, wait = loss, epoch, 0
        else:
            wait += 1
            if wait >= patience:
                return best_epoch, epoch
    return best_epoch, len(val_losses) - 1
--- tests
assert early_stop([1.0, 0.8, 0.7, 0.71, 0.72, 0.73, 0.6], patience=3) == (2, 5), "Best at epoch 2; three epochs without improvement means stopping at epoch 5"
assert early_stop([1.0, 0.9, 0.8], patience=2) == (2, 2), "If it never stops, the best is the last epoch and training runs to the end"
assert early_stop([1.0, 0.999, 0.998, 0.5], patience=2, min_delta=0.01) == (0, 2), "Improvements smaller than min_delta don't count"
assert early_stop([0.5, 0.6, 0.4, 0.7, 0.8], patience=2) == (2, 4), "A new best resets the patience counter"
--- hint
Trace the first test by hand, writing down `best`, `best_epoch` and `wait` after every epoch.
--- solution
1. **`best_epoch` is never updated.** The draft always restores epoch 0. Set it whenever the best loss improves.
2. **One epoch too patient.** `wait > patience` stops after `patience + 1` bad epochs. "Patience 3" means three epochs without improvement, so test `wait >= patience`.
3. **Restoring the wrong weights.** When it stops, the draft returns the current epoch as the one to restore, but that's the epoch that *failed* to improve. Return `best_epoch`.

Each bug is small, and together they turn early stopping into "train a bit longer and keep the worst weights". Tracing a tiny example by hand is the quickest review technique there is.
:::
