---
id: hyperparameter-search
title: Hyperparameter Search Without Fooling Yourself
summary: Tune models efficiently and honestly. Grid versus random search, log-scale sampling, Bayesian optimisation, successive halving, seeds and variance, and why the best validation score is always optimistic.
minutes: 20
xp: 80
tags: ml projects, hyperparameters, model selection, hyperband
added: 0.5.0
---

**Parameters** are learned from data by training: weights, tree splits. **Hyperparameters** are choices made *before* training: the learning rate, the tree depth, the regularisation strength, the number of layers. Choosing them well can matter as much as choosing the algorithm. Choosing them carelessly is one of the most common ways to fool yourself about how good a model is.

## The ground rules

- **Tune on validation data, never on the test set.** Use a validation split, or cross-validation when data is scarce. The test set is for one final, honest measurement.
- **Tune the important hyperparameters first.** For neural networks that's almost always the learning rate; for gradient-boosted trees, the learning rate, the number of trees and the tree depth; for regularised linear models, the penalty strength.
- **Search on the right scale.** Learning rates and regularisation strengths matter by orders of magnitude, so sample them **log-uniformly**: pick an exponent uniformly between $-5$ and $-1$ and use $10^{\text{exponent}}$. Sampling uniformly between 0.00001 and 0.1 would put 90% of the tries above 0.01.

## Grid search versus random search

A **grid** tries every combination of a few values per hyperparameter. It's simple, but wasteful. Suppose only one of two hyperparameters really matters. A 5 × 5 grid of 25 runs tests just *five* distinct values of the important one. **Random search** with the same 25 runs tests 25 distinct values of each. Since you rarely know in advance which hyperparameters matter, random search usually finds better settings for the same budget, and it's trivially easy to run in parallel.

## Smarter searches

- **Bayesian optimisation** fits a cheap *surrogate model* (often a Gaussian process or tree ensemble) to the scores observed so far, and uses an *acquisition function* to pick the next configuration. That balances trying promising regions against exploring uncertain ones. It shines when each training run is expensive and the search space is small.
- **Successive halving** starts many configurations on a small budget (a few epochs, or a subset of the data), keeps the best fraction (say a third), gives the survivors three times the budget, and repeats. Bad configurations are dropped cheaply, so most of the compute goes to promising ones. **Hyperband** runs several such brackets with different trade-offs between "many configurations" and "large budgets".
- **Population-based training** evolves a population of training runs, copying the weights of good runs and perturbing their hyperparameters partway through training.

## Seeds and variance

The same configuration trained with a different random seed (different initialisation, data order or dropout masks) gives a different score. If the difference between two configurations is smaller than this seed-to-seed spread, you haven't shown that one is better. For any claim that matters, train a few seeds and report the mean and the spread. Ablation studies and research papers that skip this are a classic source of irreproducible results.

## The winner's curse

Pick the best of 200 configurations by validation score, and that score is **optimistically biased**: the winner won partly because its noise happened to be favourable on that validation set. It's the multiple-testing problem in a new form. Two defences:

- Report the chosen model's performance on a **held-out test set** that played no part in the search.
- When data is small, use **nested cross-validation**: an inner loop tunes the hyperparameters and an outer loop measures how well the whole tuning procedure generalises.

:::callout tip A sensible default workflow
Start from the library's defaults and a strong baseline. Random-search the few hyperparameters that matter most, on log scales where appropriate, with early stopping or successive halving to save compute. Retrain the best few configurations with several seeds. Then evaluate once on the test set, and write down everything you tried.
:::

:::exercise
id: proj-successive-halving
title: Log-uniform sampling and successive halving
--- prompt
Write two functions:

- `log_uniform(low, high, n, rng)` returns `n` samples whose logarithm (base 10) is uniform between `log10(low)` and `log10(high)`. Use `rng.uniform`.
- `successive_halving(configs, evaluate, min_budget=1, eta=3)` runs successive halving and returns the winning configuration. In each round, call `evaluate(config, budget)` for every surviving configuration (higher scores are better), keep the best `max(1, len(survivors) // eta)` of them, and multiply the budget by `eta`. Stop when one configuration remains.
--- starter
import numpy as np

def log_uniform(low, high, n, rng):
    return rng.uniform(low, high, n)


def successive_halving(configs, evaluate, min_budget=1, eta=3):
    return configs[0]
--- solution
import numpy as np

def log_uniform(low, high, n, rng):
    return 10 ** rng.uniform(np.log10(low), np.log10(high), n)


def successive_halving(configs, evaluate, min_budget=1, eta=3):
    survivors = list(configs)
    budget = min_budget
    while len(survivors) > 1:
        scores = [evaluate(c, budget) for c in survivors]
        order = np.argsort(scores)[::-1]
        keep = max(1, len(survivors) // eta)
        survivors = [survivors[i] for i in order[:keep]]
        budget *= eta
    return survivors[0]
--- tests
import numpy as np
x = log_uniform(1e-5, 1e-1, 20000, np.random.default_rng(0))
assert x.min() >= 1e-5 and x.max() <= 1e-1, "Stay inside the range"
assert abs(np.mean(x < 1e-3) - 0.5) < 0.02, "Half of the samples should fall below the geometric midpoint 1e-3"
calls = []
quality = {f"cfg{i}": q for i, q in enumerate([0.2, 0.9, 0.5, 0.7, 0.1, 0.65, 0.3, 0.8, 0.4])}
def evaluate(cfg, budget):
    calls.append(budget)
    return quality[cfg] * (1 - np.exp(-budget / 3))
best = successive_halving(list(quality), evaluate, min_budget=1, eta=3)
assert best == "cfg1", "The configuration with the highest quality should win"
assert calls.count(1) == 9 and calls.count(3) == 3 and calls.count(9) == 0, "9 configurations at budget 1, then 3 at budget 3; the final survivor needs no further evaluation"
assert sum(calls) < 9 * 9, "Successive halving should use far less compute than training everything fully"
rounds = {}
def record(cfg, budget):
    rounds.setdefault(budget, set()).add(cfg)
    return quality[cfg]
successive_halving(list(quality), record)
assert rounds[3] == {"cfg1", "cfg7", "cfg3"}, "The three best of the first round go through to the second"
assert successive_halving(["cfg0", "cfg1"], record, eta=3) == "cfg1", "With two configurations left, keep the better one"
--- hint
Log-uniform: sample the exponent with `rng.uniform(np.log10(low), np.log10(high), n)` and raise 10 to it. Halving: loop while more than one configuration survives; score them all, sort with `np.argsort(scores)[::-1]`, keep the top `max(1, len // eta)`, then multiply the budget by `eta`.
:::

:::quiz
Q: You search learning rates between 1e-5 and 1e-1. With log-uniform sampling, what fraction of tries falls below 1e-3?
= 0.5
E: 1e-3 is the midpoint in log space: two orders of magnitude on each side.

Q: Only one of two hyperparameters really matters. A 5 × 5 grid and 25 random tries cost the same. How many distinct values of the important hyperparameter does the grid test?
= 5
E: The grid repeats each of its 5 values 5 times; random search tests 25 distinct values.

Q: Why is the best validation score from a large search optimistic?
+ The winner was partly selected for favourable noise on that validation set
- Validation sets are too small to be useful
- Hyperparameters always overfit the training set
- Because random search is biased
E: It's the winner's curse. Measure the final model on an untouched test set.

Q: Configuration A beats B by 0.3 points of accuracy. Across seeds, each configuration's score varies by about ±0.8 points. What can you conclude?
+ Nothing reliable yet
- A is better, by about 0.3 points
- B is better, as A was lucky
- Both are overfitting the seeds
E: The difference is smaller than the seed-to-seed spread. Run several seeds per configuration and compare means relative to their spread.
:::
