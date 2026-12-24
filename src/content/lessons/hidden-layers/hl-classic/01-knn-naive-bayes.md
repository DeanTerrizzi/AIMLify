---
id: knn-naive-bayes
title: k-Nearest Neighbours and Naive Bayes
summary: Two classic baselines. k-NN predicts from similar examples; Naive Bayes multiplies simple per-feature probabilities. When each works, and why the curse of dimensionality bites.
minutes: 18
xp: 70
tags: knn, naive bayes, baselines
---

Not every model needs training in the usual sense. **k-nearest neighbours** stores the data and votes; **Naive Bayes** counts. Both are fast to build, easy to explain and surprisingly strong baselines, and their failure modes teach lessons that apply to every model.

## k-Nearest neighbours

To classify a new point, find the $k$ closest training points and take a majority vote (for regression, average their targets). That's the whole algorithm:

- **No training**, but prediction is expensive: a naive search compares with every stored example. Approximate nearest-neighbour indexes make it fast at scale; they're the same technology behind vector databases.
- **$k$ controls the trade-off.** $k = 1$ follows every quirk of the training data (low bias, high variance); a large $k$ smooths everything out (high bias). Choose $k$ by validation.
- **Distances need sensible scales.** If one feature is in metres and another in millimetres, the second dominates every distance. Standardise first.

:::widget knn
{"dataset": "moons", "k": 1}
:::

## The curse of dimensionality

k-NN assumes nearby points are similar. In high dimensions, "nearby" stops meaning much: as the number of dimensions grows, the distances between random points concentrate, so the nearest and farthest neighbours end up almost equally far away. And covering a space densely needs exponentially many points. Raw high-dimensional data (pixels, word counts) is where k-NN struggles. Embeddings rescue it by mapping data into a space where distance means similarity.

## Naive Bayes

Bayes' rule gives the class probability given features $x_1, \dots, x_d$:

$$P(y \mid x) \propto P(y)\,P(x_1, \dots, x_d \mid y).$$

The joint likelihood is impossible to estimate directly with many features. Naive Bayes makes a bold assumption: the features are **conditionally independent given the class**, so

$$P(y \mid x) \propto P(y)\prod_{j=1}^{d} P(x_j \mid y).$$

Each factor is easy to estimate by counting. For text (spam filtering, topic tagging), $P(\text{word} \mid \text{class})$ is the word's frequency in that class's documents, with **Laplace smoothing** (add one to every count) so an unseen word doesn't zero out the whole product. Work with log-probabilities, as sums, to avoid underflow.

The independence assumption is almost always false, yet the **ranking** of classes is often right even when the probabilities are badly calibrated. Naive Bayes trains in one pass, handles huge vocabularies and works with very little data. It's a superb first baseline for text.

:::callout interview Interview insight
"Why does Naive Bayes work when its assumption is wrong?" Classification needs only the right class to win, not accurate probabilities. Errors from correlated features often push all classes the same way, so the winner survives. Then mention the cost: its probabilities tend to be overconfident.
:::

:::exercise
id: classic-knn
title: k-NN classifier, vectorised
--- prompt
Write `knn_predict(X_train, y_train, X_test, k)` for integer class labels. For each test point, find the `k` nearest training points by Euclidean distance and return the most common label among them (break ties by choosing the smallest label, which `np.bincount(...).argmax()` does). Compute all distances at once with broadcasting.
--- starter
import numpy as np

def knn_predict(X_train, y_train, X_test, k=3):
    return np.zeros(len(X_test), dtype=int)
--- solution
import numpy as np

def knn_predict(X_train, y_train, X_test, k=3):
    A = np.asarray(X_train, dtype=float)
    B = np.asarray(X_test, dtype=float)
    y = np.asarray(y_train)
    d = ((B[:, None, :] - A[None, :, :]) ** 2).sum(axis=-1)
    nearest = np.argsort(d, axis=1)[:, :k]
    return np.array([np.bincount(y[row]).argmax() for row in nearest])
--- tests
import numpy as np
X = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]], dtype=float)
y = np.array([0, 0, 0, 1, 1, 1])
assert list(knn_predict(X, y, [[0.5, 0.5], [10.5, 10.5]], k=3)) == [0, 1], "Each test point sits inside one cluster"
assert list(knn_predict(X, y, X, k=1)) == list(y), "With k = 1, every training point is its own nearest neighbour"
from sklearn.neighbors import KNeighborsClassifier
rng = np.random.default_rng(0)
Xa = rng.normal(size=(200, 3))
ya = (Xa[:, 0] + Xa[:, 1] ** 2 > 0.5).astype(int)
Xb = rng.normal(size=(50, 3))
ref = KNeighborsClassifier(n_neighbors=5).fit(Xa, ya).predict(Xb)
assert np.mean(knn_predict(Xa, ya, Xb, k=5) == ref) > 0.97, "Should agree with scikit-learn's k-NN"
assert knn_predict([[3, 3], [4, 0]], [0, 1], [[0, 0]], k=1)[0] == 1 and knn_predict([[3, 3], [5, 0]], [0, 1], [[0, 0]], k=1)[0] == 0, "Use the straight-line distance: (3, 3) is 4.24 away from the origin"
--- hint
Distances: `((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)`. Then `np.argsort(d, axis=1)[:, :k]` and a majority vote with `np.bincount`.
:::

:::quiz
Q: What does k-NN do at training time?
+ Stores the training data; the work happens at prediction time
- Learns a weight for every feature
- Builds a decision tree
E: k-NN is a "lazy" learner: all the computation is in finding neighbours later.

Q: Why should you standardise features before k-NN?
+ Distances are dominated by features with large numeric ranges
- k-NN only accepts values between 0 and 1
- It reduces the number of neighbours needed
E: A feature measured in thousands swamps one measured in units unless they're rescaled.

Q: A word never appears in the spam training emails. Without smoothing, what does Naive Bayes do with an email containing it?
+ Assigns the spam class probability zero, whatever the other words say
- Ignores the word automatically
- Assigns it to spam
E: One zero factor makes the whole product zero. Laplace smoothing adds a pseudo-count to prevent this.

Q: What is the "naive" assumption in Naive Bayes?
+ Features are conditionally independent given the class
- All classes are equally likely
- Features are normally distributed
E: It lets the joint likelihood factor into a product of simple per-feature terms.
:::
