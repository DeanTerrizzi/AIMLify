---
id: collaborative-filtering
title: Collaborative Filtering and Matrix Factorisation
summary: Learning tastes from behaviour alone. Explicit and implicit feedback, neighbourhood methods, matrix factorisation with biases and regularisation, fitting by SGD or alternating least squares, implicit-feedback ALS with confidence weights, BPR, and the cold-start problem.
minutes: 28
xp: 100
tags: recommender-systems, collaborative-filtering, matrix-factorization, als, implicit-feedback
added: 0.5.0
---

**Collaborative filtering** makes recommendations from behaviour alone. It needs no idea of what a film is about or what a product does: if people who share your past choices loved something you haven't tried, you'll probably like it too. The recommender system design lesson introduced item-to-item filtering. This lesson goes further, into the matrix factorisation methods that won the Netflix Prize and still underpin many production systems.

## The data: a huge, mostly empty matrix

Picture a matrix with one row per user and one column per item. Each filled cell records an interaction. Real matrices are overwhelmingly empty: a typical user has touched a few dozen of a catalogue's millions of items, so more than 99.9% of cells are blank.

Feedback comes in two kinds:

- **Explicit feedback**: star ratings and thumbs up or down. It is clear about preference, but scarce: most people never rate anything.
- **Implicit feedback**: views, clicks, purchases, listening time. It is plentiful, but there are no clear negatives. A blank cell might mean "dislike", but far more often it means "never saw it".

That last point shapes everything that follows: **a missing value is not a zero.**

## Neighbourhood methods

The oldest approach compares rows or columns directly:

- **User-based:** find users whose past ratings resemble yours, and recommend what they liked.
- **Item-based:** for each item you liked, find items that the same people liked, often by the cosine similarity of their columns.

Amazon's item-to-item method (2003) made the second approach famous. Item similarities change slowly and can be computed offline, and they produce natural explanations: "because you bought…". Neighbourhood methods remain strong, simple baselines. They struggle with very sparse data, though: two items with no users in common get no similarity at all, even if they are obviously related.

## Matrix factorisation

From 2006 to 2009, Netflix offered a million dollars to anyone who could predict ratings 10% more accurately than its own system. The winning ensembles combined hundreds of models, but the single most important idea was **matrix factorisation**.

Give every user $u$ and every item $i$ a vector of $k$ numbers, $\mathbf{p}_u$ and $\mathbf{q}_i$, and predict a rating as

$$\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$$

Here $\mu$ is the average rating, $b_u$ a user bias (some people rate everything generously), and $b_i$ an item bias (some films are simply better liked). The dot product captures the match between a user's tastes and an item's characteristics.

Nobody tells the model what the $k$ dimensions mean. They emerge from the data: one dimension might separate action from romance, another serious films from comedies. With a few dozen dimensions instead of millions of columns, users and items with no direct overlap can still be compared.

The factors are fitted on the **known entries only**, with a penalty to prevent overfitting:

$$\begin{aligned} \min\ & \sum_{(u,i)\ \text{known}} \big(r_{ui} - \hat{r}_{ui}\big)^2 \\ &+ \lambda \big(\lVert \mathbf{p}_u \rVert^2 + \lVert \mathbf{q}_i \rVert^2 + b_u^2 + b_i^2\big) \end{aligned}$$

Summing over known entries only matters. Running a standard SVD on the matrix with the blanks filled with zeros is a classic mistake: it teaches the model that every user dislikes everything they haven't rated.

:::widget matrix-factorization
:::

### Fitting the factors

Two algorithms dominate.

**Stochastic gradient descent** loops over the known ratings. For each one, it computes the error $e = r_{ui} - \hat{r}_{ui}$ and nudges both vectors: $\mathbf{p}_u \leftarrow \mathbf{p}_u + \eta(e\,\mathbf{q}_i - \lambda \mathbf{p}_u)$, and likewise for $\mathbf{q}_i$. It is simple, and was popular during the Netflix Prize.

**Alternating least squares (ALS)** uses a neat observation. If the item vectors are fixed, finding each user's vector is an ordinary ridge regression on that user's ratings, with a closed-form solution:

$$\mathbf{p}_u = \big(Q_u^\top Q_u + \lambda I\big)^{-1} Q_u^\top \mathbf{r}_u$$

Here $Q_u$ holds the vectors of the items user $u$ rated, and $\mathbf{r}_u$ the ratings. Solve for every user, then fix the users and solve for every item in the same way, and repeat. Each step can only lower the objective, every user (or item) can be solved in parallel, and convergence takes a handful of iterations. Spark's built-in recommender uses ALS.

## Implicit feedback

With clicks and plays, there are no ratings to predict, and the blanks can't simply be ignored: then every user would appear to like everything. A widely used formulation (Hu, Koren and Volinsky, 2008) changes the problem:

- **Preference** $p_{ui}$ is 1 if the user interacted with the item at all, and 0 otherwise.
- **Confidence** $c_{ui} = 1 + \alpha\, r_{ui}$ grows with the amount of interaction $r_{ui}$, such as the number of plays, with $\alpha$ often around 40.

The model fits **every** cell, including the blanks, weighted by confidence. A song played 50 times is a strong positive, and an unplayed song is a weak negative. Summing over every cell sounds impossibly expensive, but an algebraic trick makes ALS cost about the same as summing over the known entries alone.

**Bayesian personalised ranking (BPR)** takes a different route. Instead of predicting values, it trains on triples: user $u$ should score an item they interacted with higher than one they didn't. This optimises the ranking directly, which is what recommendation really needs.

## Cold start

Matrix factorisation learns a vector only for users and items with interactions. A brand-new user or item has none: the **cold-start** problem. Common remedies:

- **Content features.** Describe new items by their text, images, category or price, and new users by their context or sign-up answers. Hybrid models such as factorisation machines and two-tower networks (next lessons) build vectors from such features.
- **Popularity and context** as a fallback for new users.
- **Exploration.** Deliberately show new items to some users to learn about them (see the feedback loops lesson).

## Lessons from practice

- **Time matters.** Tastes drift, and items rise and fall in popularity. The Netflix Prize winners gained a lot by letting biases and factors change over time.
- **Ranking matters more than rating error.** The prize measured RMSE over all ratings. A real system only shows a handful of items, so what counts is getting the top of each list right. Modern systems are evaluated with ranking metrics (see the evaluation lesson).
- **Simple baselines are strong.** Well-tuned matrix factorisation, or even item-to-item similarity, has repeatedly matched far more complex neural recommenders in careful comparisons.

:::exercise
id: mf-als
title: Alternating least squares
--- prompt
Write two functions with NumPy:

- `update_users(R, mask, Q, lam)`: `R` is a `(users, items)` rating matrix, `mask` a boolean matrix of the same shape marking known ratings (unknown entries of `R` may hold anything), and `Q` the `(items, k)` item factors. Return the `(users, k)` matrix whose row `u` solves the ridge regression of user `u`'s **known** ratings on the corresponding item factors, with penalty `lam`.
- `als(R, mask, k, lam, iters, seed=0)`: start with `P = 0.1 * rng.normal(size=(users, k))` and then `Q = 0.1 * rng.normal(size=(items, k))`, where `rng = np.random.default_rng(seed)`. For each iteration, update the users, then update the items (the same calculation on the transposed problem). Return `(P, Q)`.
--- starter
import numpy as np


def update_users(R, mask, Q, lam):
    k = Q.shape[1]
    return R @ Q @ np.linalg.inv(Q.T @ Q + lam * np.eye(k))


def als(R, mask, k, lam, iters, seed=0):
    rng = np.random.default_rng(seed)
    P = 0.1 * rng.normal(size=(R.shape[0], k))
    Q = 0.1 * rng.normal(size=(R.shape[1], k))
    return P, Q
--- solution
import numpy as np


def update_users(R, mask, Q, lam):
    k = Q.shape[1]
    P = np.zeros((R.shape[0], k))
    for u in range(R.shape[0]):
        known = mask[u]
        Qu = Q[known]
        P[u] = np.linalg.solve(Qu.T @ Qu + lam * np.eye(k), Qu.T @ R[u, known])
    return P


def als(R, mask, k, lam, iters, seed=0):
    rng = np.random.default_rng(seed)
    P = 0.1 * rng.normal(size=(R.shape[0], k))
    Q = 0.1 * rng.normal(size=(R.shape[1], k))
    for _ in range(iters):
        P = update_users(R, mask, Q, lam)
        Q = update_users(R.T, mask.T, P, lam)
    return P, Q
--- tests
import numpy as np

rng = np.random.default_rng(0)
truth = rng.normal(size=(40, 2)) @ rng.normal(size=(2, 30))
mask = rng.random(truth.shape) < 0.5
R = np.where(mask, truth, 0.0)

Q = rng.normal(size=(30, 2))
P = np.asarray(update_users(R, mask, Q, 0.5))
assert P.shape == (40, 2), f"Expected shape (40, 2), got {P.shape}"
for u in [0, 7, 39]:
    known = mask[u]
    grad = Q[known].T @ (Q[known] @ P[u] - R[u, known]) + 0.5 * P[u]
    assert np.allclose(grad, 0, atol=1e-8), "Each user's factors should minimise squared error on their known ratings plus the penalty: use only the known entries"

def objective(P, Q, lam):
    return np.sum(((P @ Q.T - truth) * mask) ** 2) + lam * (np.sum(P ** 2) + np.sum(Q ** 2))

values = [objective(*als(R, mask, 2, 0.5, t), 0.5) for t in range(1, 6)]
assert all(b <= a + 1e-9 for a, b in zip(values, values[1:])), "Each ALS iteration should never increase the regularised objective"

P, Q = als(R, mask, 2, 1e-3, 40)
held_out = np.sqrt(np.mean((P @ Q.T - truth)[~mask] ** 2))
assert held_out < 0.05 * truth.std(), f"With the right rank, ALS should fill in the unknown entries almost exactly (RMSE {held_out:.3f})"
--- hint
For each user, select the item factors of the items they rated, `Q[mask[u]]`, and solve `(Qu.T @ Qu + lam * I) p = Qu.T @ r` with `np.linalg.solve`. Updating the items is the same function applied to `R.T`, `mask.T` and `P`.
:::

:::quiz
Q: Why is it a mistake to fill the blanks of a rating matrix with zeros and run a standard SVD?
+ Most blanks are unknown, but the model reads them as dislikes
- SVD can't handle matrices with more rows than columns, and there are more users than items
- Zeros make the matrix too dense to store
- SVD only works on implicit feedback
E: Fit the factors on the known entries only, or treat blanks as weak, low-confidence negatives as implicit ALS does.

Q: A service has 1 million users and 100,000 items. How many numbers are in the user and item factors of a rank-64 factorisation?
= 70400000
E: (1,000,000 + 100,000) × 64 = 70.4 million.

Q: In alternating least squares, what problem does each user's update solve when the item factors are fixed?
+ A ridge regression of that user's known ratings
- A softmax over all the items that the user hasn't rated
- A k-means clustering of the users
- An eigenvalue problem for the whole matrix of ratings
E: That's why ALS has closed-form steps and parallelises across users.

Q: In implicit-feedback ALS, how is a song played 50 times treated, compared with one never played?
+ As a positive with higher confidence
- Both are ignored, as neither has a rating
- The unplayed song is treated as a strong dislike
- The play count is predicted as a rating from 1 to 5
E: The unplayed song counts as a weak, low-confidence negative. Confidence c = 1 + α × plays weights each cell in the loss.

Q: A film was added to the catalogue this morning. Why can't plain matrix factorisation recommend it yet?
+ It has no interactions, so there is nothing to learn its factor vector from
- Its rating is assumed to be zero
- New items break the ALS solver
- Factorisation only works on films older than a year
E: Content features and exploration are the usual remedies for cold start.

Q: What does BPR optimise?
+ That each user scores items they interacted with above items they didn't
- The exact star rating of every item
- The number of clusters in the item embeddings
- The click-through rate of ads
E: It trains on (user, interacted item, other item) triples, targeting the ranking directly.
:::
