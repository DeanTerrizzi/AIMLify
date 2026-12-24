---
id: engineering-habits
title: Git, Testing and Reproducibility
summary: Version control, environments, seeds, deterministic splits, experiment tracking and tests for ML code, the habits that make results trustworthy.
minutes: 18
xp: 70
tags: engineering, git, testing, reproducibility
---

A model result you can't reproduce is an anecdote. ML projects fail in quiet ways: a different random seed, a silently changed dataset, a library upgrade that alters a default. Good engineering habits turn experiments into evidence, and they are exactly what teams look for when hiring.

## Version everything

- **Code** in Git, with small commits and messages that explain *why*.
- **Data**: record which snapshot or query produced each training set. Hashing the file, or using a data-versioning tool, means "the data changed" becomes a visible event.
- **Configs**: put hyperparameters in a file under version control, not in a notebook cell you edited and forgot.
- **Environments**: pin library versions (`requirements.txt`, a lock file, or a container image). A minor version bump in a library can change results.

## Randomness, seeds and determinism

Random weight initialisation, data shuffling, dropout and data augmentation all use random numbers. Set seeds so runs can be repeated, but don't over-trust a single seed: **run several seeds** and report the mean and spread. A one-point gain that disappears with a different seed isn't a gain. (GPU kernels can also be non-deterministic; frameworks have flags that trade speed for exact reproducibility.)

## Deterministic splits

Random splits change if the data changes, which silently moves examples between train and test across runs. A robust pattern is to **hash a stable ID** and assign the split from the hash: a user always lands in the same split, new users are assigned consistently, and all of a user's rows stay together, which also prevents leakage between splits.

## Track your experiments

For every run, log the code version, config, data version, metrics and artifacts. Tools like MLflow or Weights & Biases do this, but even a disciplined spreadsheet beats memory. Six weeks from now, "which settings produced that model?" should take seconds to answer.

## Test ML code

ML bugs rarely crash; they make the model a little worse. Tests that pay off:

- **Shape tests**: the output of each component has the expected shape.
- **Overfit a tiny batch**: a model that can't drive the loss near zero on 10 examples has a bug.
- **Invariance tests**: predictions shouldn't change when they shouldn't (say, renaming a user ID).
- **Data tests**: no missing labels, values in range, no train/test overlap.
- **Regression tests on metrics**: a new model shouldn't silently get worse on a fixed evaluation set.

:::callout tip Notebooks for exploring, modules for keeping
Notebooks are great for exploration and terrible for reproducibility (cells run out of order, hidden state). Once something works, move it into a Python module with tests and import it.
:::

:::exercise
id: eng-hash-split
title: A deterministic, group-safe split
--- prompt
Write `assign_split(user_id, test_frac=0.2, salt="v1")` that returns `"test"` or `"train"` for a user ID, deterministically. Hash the string `f"{salt}:{user_id}"` with `hashlib.md5`, turn the hex digest into an integer, map it to a number in $[0, 1)$ by taking it modulo $10^6$ and dividing by $10^6$, and return `"test"` if that number is below `test_frac`.
--- starter
import hashlib

def assign_split(user_id, test_frac=0.2, salt="v1"):
    return "train"
--- solution
import hashlib

def assign_split(user_id, test_frac=0.2, salt="v1"):
    digest = hashlib.md5(f"{salt}:{user_id}".encode()).hexdigest()
    u = (int(digest, 16) % 1_000_000) / 1_000_000
    return "test" if u < test_frac else "train"
--- tests
ids = list(range(20000))
splits = [assign_split(i) for i in ids]
frac = splits.count("test") / len(ids)
assert 0.18 < frac < 0.22, f"About 20% of users should land in test (got {frac:.3f})"
assert splits == [assign_split(i) for i in ids], "The split must be deterministic"
assert all(assign_split(i, test_frac=0.0) == "train" for i in range(100)), "test_frac=0 puts everyone in train"
changed = sum(assign_split(i, salt="v1") != assign_split(i, salt="v2") for i in range(2000))
assert changed > 100, "Changing the salt should reshuffle the assignment"
assert [i for i in range(40) if assign_split(i) == "test"] == [1, 2, 3, 4, 7, 15, 16, 17, 22, 23, 28, 29, 34], "Follow the recipe exactly, so that any program computes the same split"
--- hint
`int(hashlib.md5(text.encode()).hexdigest(), 16) % 1_000_000 / 1_000_000` gives a stable number in [0, 1).
:::

:::quiz
Q: Your new model beats the baseline by 0.8 points with seed 0. What should you do before celebrating?
+ Run several seeds for both models and compare the means and spreads
- Ship it immediately
- Try seed 1 and report whichever result is better
E: Seed-to-seed variation can easily be larger than 0.8 points. Picking the best seed is cherry-picking.

Q: What is the main advantage of assigning splits by hashing a stable user ID?
+ All of a user's data stays in the same split
- It makes the test set larger without using more of the data
- It removes the need for a separate validation set
E: Hash-based splits are reproducible and prevent the same user from appearing in both train and test.

Q: A model can't get its training loss close to zero on a batch of 10 examples. What does that suggest?
+ There is probably a bug somewhere
- The model needs more data before it can learn a pattern
- The learning rate is perfect
E: Any reasonable model should be able to memorise 10 examples. Failing to is a classic sign of a bug. Check the model, the loss and the data pipeline.
:::
