---
id: vectors-dot-products
title: Vectors, Dot Products and Similarity
summary: Data as points in space, the dot product as a measure of alignment, norms, and cosine similarity, the engine of search and recommendations.
minutes: 16
xp: 60
tags: linear algebra, vectors, similarity
---

In machine learning, nearly everything becomes a vector: a house is (size, rooms, age), an image is a few thousand pixel intensities, a word or a sentence is an **embedding** of hundreds of numbers. Once data is a vector, geometry gives us tools for free: distance, direction, similarity.

## Vectors and norms

A vector $x \in \R^d$ is a list of $d$ numbers, or an arrow from the origin to a point in $d$-dimensional space. Its length is the **Euclidean norm**

$$\lVert x\rVert_2 = \sqrt{x_1^2 + x_2^2 + \cdots + x_d^2}.$$

Other norms show up too. The **L1 norm** $\lVert x\rVert_1 = \sum_i |x_i|$ is the "taxicab" distance, and it's behind lasso regularisation, which you'll meet later.

## The dot product

$$x \cdot y = \sum_{i=1}^{d} x_i y_i = \lVert x\rVert\,\lVert y\rVert \cos\theta$$

The second form is the one to remember: the dot product is large and positive when two vectors point the same way, zero when they're at right angles (**orthogonal**), and negative when they point apart.

A linear model is a dot product. Predicting a house price as $w \cdot x + b$ means scoring how well the house's features line up with the weight vector. A neural network is, at its core, a huge number of dot products.

## Cosine similarity

Divide out the lengths and you're left with pure direction:

$$\cos\theta = \frac{x \cdot y}{\lVert x\rVert\,\lVert y\rVert} \in [-1, 1].$$

Cosine similarity ignores magnitude, which is often what you want. Two documents about the same topic should match even if one is ten times longer. Semantic search, recommendations and retrieval-augmented generation all rank items by the cosine similarity of their embeddings to a query.

:::callout tip Normalise once, then just take dot products
If you scale every embedding to unit length up front, cosine similarity *is* the dot product. A whole database of $N$ normalised embeddings stacked as a matrix $E$ can be searched with one matrix–vector product, $E q$. Vector databases are built around that trick.
:::

## Distances

The Euclidean distance between two points is the norm of their difference, $\lVert x - y\rVert$. For unit vectors, distance and cosine similarity tell the same story:

$$\lVert x - y\rVert^2 = \lVert x\rVert^2 + \lVert y\rVert^2 - 2\,x\cdot y = 2 - 2\cos\theta.$$

So for normalised embeddings, the nearest neighbour by distance is also the most similar by cosine.

:::exercise
id: la-cosine-search
title: Nearest neighbours by cosine similarity
--- prompt
Write `top_k_cosine(E, q, k)`: `E` is a 2-D array of shape `(n, d)` holding one embedding per row, and `q` is a query vector of length `d`. Return the indices of the `k` rows most similar to `q` by cosine similarity, most similar first. Use vectorised NumPy, not a Python loop over rows.
--- starter
import numpy as np

def top_k_cosine(E, q, k):
    E = np.asarray(E, dtype=float)
    q = np.asarray(q, dtype=float)
    return list(range(k))
--- solution
import numpy as np

def top_k_cosine(E, q, k):
    E = np.asarray(E, dtype=float)
    q = np.asarray(q, dtype=float)
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    qn = q / np.linalg.norm(q)
    sims = En @ qn
    return list(np.argsort(-sims)[:k])
--- tests
import numpy as np
E = np.array([[1.0, 0.0], [0.0, 5.0], [10.0, 1.0], [-1.0, 0.0]])
out = [int(i) for i in top_k_cosine(E, [1.0, 0.0], 2)]
assert out == [0, 2], "Row 0 points exactly along the query, and row 2 nearly so. Length shouldn't matter"
assert int(top_k_cosine(E, [0.0, 1.0], 1)[0]) == 1, "Row 1 is the only vector pointing up"
rng = np.random.default_rng(1)
M = rng.normal(size=(300, 16))
q = rng.normal(size=16)
sims = (M @ q) / (np.linalg.norm(M, axis=1) * np.linalg.norm(q))
assert [int(i) for i in top_k_cosine(M, q, 5)] == list(np.argsort(-sims)[:5]), "Should match a brute-force cosine ranking"
--- hint
Divide each row by its norm (`np.linalg.norm(E, axis=1, keepdims=True)`), normalise `q`, take `E @ q`, then `np.argsort(-sims)[:k]`.
:::

:::quiz
Q: What is the dot product of (1, 2, 3) and (4, −5, 6)?
= 12
E: 1·4 + 2·(−5) + 3·6 = 4 − 10 + 18 = 12.

Q: Two non-zero vectors have a dot product of 0. What does that tell you?
+ They are orthogonal (at right angles)
- They are identical
- One of them must be the zero vector
E: x·y = ‖x‖‖y‖cos θ, and with non-zero lengths that is 0 only when cos θ = 0, i.e. θ = 90°.

Q: Why is cosine similarity popular for comparing document embeddings?
+ It compares direction and ignores length, so long and short texts on the same topic still match
- It is always faster to compute than the dot product
- It works only for vectors with positive entries
E: Dividing by the norms removes magnitude, leaving only how well the vectors align.

Q: For unit-length vectors x and y with cosine similarity 0.5, what is the squared Euclidean distance ‖x − y‖²?
= 1
E: ‖x − y‖² = 2 − 2 cos θ = 2 − 1 = 1.
:::
