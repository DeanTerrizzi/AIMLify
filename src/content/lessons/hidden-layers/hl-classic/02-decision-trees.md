---
id: decision-trees
title: Decision Trees
summary: Recursive splitting, Gini impurity and entropy, greedy growth and its blind spots, and pruning a tree before it memorises the data.
minutes: 18
xp: 70
tags: decision trees, gini, classic ml
---

A decision tree asks a sequence of yes/no questions about the features ("is income above 40k?", "is the account older than a year?") and makes a prediction at the end of each path. Trees handle mixed feature types, need no scaling, capture interactions automatically and are easy to read. On their own they overfit easily, but as building blocks of forests and boosting they power much of the world's tabular ML.

## Growing a tree

Start with all the training data at the root. Repeat at each node:

1. For every feature and every possible threshold, imagine splitting the node's data in two.
2. Score each split by how **pure** the children are.
3. Take the best split, and recurse into the two children.
4. Stop when a node is pure or a limit (depth, minimum samples) is hit. Each leaf predicts the majority class (or the mean, for regression).

## Measuring purity

For a node where class $k$ makes up a fraction $p_k$ of the examples:

$$\text{Gini} = 1 - \sum_k p_k^2, \qquad \text{Entropy} = -\sum_k p_k\log_2 p_k.$$

Both are 0 for a pure node and largest for an even mix. A split's quality is the drop in impurity, weighting each child by its size:

$$\Delta = I(\text{parent}) - \frac{n_L}{n}I(\text{left}) - \frac{n_R}{n}I(\text{right}).$$

Entropy-based drop is called **information gain**. In practice Gini and entropy pick very similar splits; Gini is cheaper to compute. Regression trees use variance reduction instead.

:::widget decision-tree
{"dataset": "xor", "depth": 2}
:::

## Greedy, and blind to interactions it can't see coming

Trees are grown **greedily**: each split is the best one right now, with no look-ahead. On XOR (positive when exactly one of two conditions holds) no single split reduces impurity, because each half is still 50/50, so the greedy algorithm wastes its first splits on noise. The lab shows it needing extra depth to recover.

## Overfitting and pruning

Grown without limits, a tree keeps splitting until every leaf is pure, memorising the training data noise and all. Controls:

- **max_depth**, **min_samples_leaf**, **max_leaf_nodes**: stop growth early (pre-pruning).
- **Cost-complexity pruning**: grow a full tree, then remove subtrees whose impurity reduction doesn't justify the extra leaves (post-pruning).

Trees also have **high variance**: a small change in the data can change the root split and the whole tree below it. That instability is exactly what ensembles exploit, as the next two lessons show.

:::exercise
id: classic-best-split
title: The best split on one feature
--- prompt
Write `gini(labels)` for an array of 0/1 labels, and `best_split(x, y)` that returns `(threshold, weighted_gini)` for the split `x <= threshold` that minimises the size-weighted Gini impurity of the two children. Consider thresholds halfway between consecutive distinct sorted values of `x`. If `x` has only one distinct value, return `(None, gini(y))`.
--- starter
import numpy as np

def gini(labels):
    return 0.0

def best_split(x, y):
    return None, 0.0
--- solution
import numpy as np

def gini(labels):
    y = np.asarray(labels, dtype=float)
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return float(2 * p * (1 - p))

def best_split(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    values = np.unique(x)
    if len(values) < 2:
        return None, gini(y)
    best = (None, np.inf)
    for t in (values[:-1] + values[1:]) / 2:
        left, right = y[x <= t], y[x > t]
        g = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
        if g < best[1]:
            best = (float(t), float(g))
    return best
--- tests
import numpy as np
assert abs(gini([0, 0, 1, 1]) - 0.5) < 1e-12 and gini([1, 1, 1]) == 0.0, "Gini is 0.5 for an even mix and 0 for a pure node"
t, g = best_split([1, 2, 3, 10, 11, 12], [0, 0, 0, 1, 1, 1])
assert t == 6.5 and g == 0.0, "The perfect split is halfway between 3 and 10"
t2, g2 = best_split([1, 2, 3, 4], [0, 1, 0, 1])
assert g2 < 0.5, "Some split should improve on the parent impurity of 0.5"
assert best_split([5, 5, 5], [0, 1, 0])[0] is None, "No split is possible on a constant feature"
assert abs(best_split([5, 5, 5], [0, 1, 0])[1] - 4 / 9) < 1e-12, "On a constant feature, return the Gini impurity of all the labels"
--- hint
For binary labels, Gini = 2p(1 − p). Try each midpoint threshold and keep the lowest size-weighted impurity.
:::

:::quiz
Q: A node holds 8 examples of class A and 2 of class B. What is its Gini impurity? (decimal)
= 0.32
E: 1 − (0.8² + 0.2²) = 1 − 0.68 = 0.32.

Q: Why can a greedily grown tree struggle with XOR-like patterns?
+ No single first split helps at all
- Trees can't use more than one feature in a path
- Gini impurity is undefined for XOR patterns
E: Greedy growth only looks one split ahead, so it can't see that two splits together would be perfect.

Q: Which settings reduce a tree's tendency to overfit? (Select all that apply.)
+ A lower max_depth
+ A larger min_samples_leaf
+ Cost-complexity pruning
- Growing until every leaf is pure
E: Pure leaves on noisy data means memorising the noise.

Q: Do decision trees need standardised features?
- Yes, because features with large values would otherwise win every split
+ No, because splits depend only on the order of values
E: Rescaling a feature moves the threshold but not which examples go left or right.
:::
