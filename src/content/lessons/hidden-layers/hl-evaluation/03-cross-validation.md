---
id: cross-validation
title: Cross-Validation and Data Splits
summary: k-fold, stratified, grouped and time-series cross-validation, nested CV for tuning, and matching the split to how the model will be used.
minutes: 18
xp: 70
tags: evaluation, cross-validation, splits
---

A single train/validation split wastes data and gives a noisy estimate: a lucky split can make a bad model look good. **Cross-validation** reuses the data so that every example is used for validation exactly once, giving a steadier estimate and a measure of its spread.

## k-fold cross-validation

1. Shuffle the data and cut it into $k$ equal **folds** (5 or 10 are typical).
2. For each fold: train on the other $k - 1$ folds, validate on this one.
3. Report the mean and standard deviation of the $k$ scores.

Each model trains on $\frac{k-1}{k}$ of the data, so CV estimates are slightly pessimistic for the final model trained on everything. Larger $k$ means less bias but more compute.

## Choose the split that matches reality

The golden rule: **validation must look like the way the model will be used.** Plain k-fold assumes examples are independent and identically distributed, which is often false.

| Situation | Split | Why |
|---|---|---|
| Imbalanced classes | **Stratified** k-fold | Keeps the class ratio the same in every fold |
| Several rows per user, patient or device | **Group** k-fold | All of an entity's rows go to the same fold; otherwise the model is tested on people it trained on |
| Data ordered in time | **Time-series** (forward-chaining) split | Train on the past, validate on the future, never the reverse |
| Deploying to new hospitals, stores or regions | **Leave-one-group-out** | Tests generalisation to unseen groups |

Shuffled k-fold on time-ordered data lets the model peek at the future. The scores look great, and the model fails in production. It's one of the most common reasons offline results don't survive deployment.

## Tuning without fooling yourself

If you try 200 hyperparameter settings and report the best cross-validation score, that score is optimistic: you've selected the luckiest configuration. Two fixes:

- Keep a **final test set** untouched by tuning and report on it once.
- Use **nested CV** when data is scarce: an inner loop chooses hyperparameters, and an outer loop estimates the performance of the whole tuning procedure.

## Pipelines: do preprocessing inside the folds

Scaling, imputation and feature selection learn from data, so they must be fitted on each fold's training part only. In scikit-learn, wrap them in a `Pipeline` and cross-validate the whole thing:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
scores = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
print(scores.mean(), scores.std())
```

The next lesson shows what goes wrong when you don't.

:::exercise
id: cv-kfold-indices
title: k-fold and forward-chaining splits
--- prompt
Write two generators of `(train_idx, val_idx)` NumPy index arrays for `n` examples:

1. `kfold(n, k, seed)`: shuffle `np.arange(n)` with `np.random.default_rng(seed).permutation`, split it into `k` nearly equal folds with `np.array_split`, and yield each fold as validation with the rest as training.
2. `forward_chaining(n, n_splits)`: for time-ordered data, cut `np.arange(n)` into `n_splits + 1` nearly equal consecutive blocks; for $i = 1, \dots, n\_splits$ train on blocks $0..i-1$ and validate on block $i$.
--- starter
import numpy as np

def kfold(n, k, seed=0):
    yield np.arange(n), np.arange(n)

def forward_chaining(n, n_splits):
    yield np.arange(n), np.arange(n)
--- solution
import numpy as np

def kfold(n, k, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    for i in range(k):
        train = np.concatenate([f for j, f in enumerate(folds) if j != i])
        yield train, folds[i]

def forward_chaining(n, n_splits):
    blocks = np.array_split(np.arange(n), n_splits + 1)
    for i in range(1, n_splits + 1):
        yield np.concatenate(blocks[:i]), blocks[i]
--- tests
import numpy as np
splits = list(kfold(103, 5, seed=1))
assert len(splits) == 5, "One split per fold"
val_all = np.concatenate([v for _, v in splits])
assert sorted(val_all.tolist()) == list(range(103)), "Every example is validated exactly once"
for tr, va in splits:
    assert len(set(tr) & set(va)) == 0, "Training and validation indices must not overlap"
    assert len(tr) + len(va) == 103, "Each split uses all the data"
fc = list(forward_chaining(100, 4))
assert len(fc) == 4, "n_splits splits"
for tr, va in fc:
    assert tr.max() < va.min(), "Training data must come strictly before validation data"
assert len(fc[0][0]) == 20 and len(fc[-1][0]) == 80, "The training window grows: 20 examples first, 80 last"
--- hint
`np.array_split` handles sizes that don't divide evenly. For forward chaining, `np.concatenate(blocks[:i])` is the training set and `blocks[i]` the validation set.
:::

:::quiz
Q: Your data has 10 rows per patient. Which split avoids testing on patients the model trained on?
- Stratified k-fold
+ Group k-fold by patient
- Plain shuffled k-fold
E: Grouping keeps all of a patient's rows in one fold.

Q: You forecast next week's demand. Why is shuffled k-fold a mistake?
+ It trains on the future and validates on the past, which production never allows
- It makes the folds too small
- It changes the class balance
E: Time-ordered data needs forward-chaining splits.

Q: With 5-fold cross-validation, what fraction of the data does each model train on? (decimal)
= 0.8
E: Four of the five folds: 80%.

Q: You compared 200 hyperparameter settings by CV score and picked the best. How should you report performance?
+ On a separate test set untouched by tuning, or with nested CV
- The best CV score is an unbiased estimate
- Average the CV scores of all 200 settings
E: Selecting the maximum of many noisy scores is optimistic; you need data that played no part in the selection.
:::
