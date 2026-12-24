---
id: generative-classifiers
title: "Generative Classifiers: LDA and QDA"
summary: Model how each class generates its data, then flip it round with Bayes' rule. Linear and quadratic discriminant analysis, how they compare with logistic regression, and Fisher's projection.
minutes: 20
xp: 80
tags: statistical learning, lda, qda, generative models, classification
added: 0.5.0
---

There are two ways to build a classifier.

- A **discriminative** model learns $p(y \mid \mathbf{x})$ directly. Logistic regression, trees and most neural networks work this way.
- A **generative** model learns how each class produces its data, $p(\mathbf{x} \mid y)$, together with the class frequencies $p(y)$, and then uses Bayes' rule:

$$p(y = k \mid \mathbf{x}) = \frac{p(\mathbf{x} \mid y = k)\,\pi_k}{\sum_j p(\mathbf{x} \mid y = j)\,\pi_j}.$$

You met one generative classifier already: naive Bayes, which assumes features are independent within each class. This lesson covers the two classic ones that let features be correlated.

## Linear discriminant analysis (LDA)

Assume each class is a multivariate Gaussian with its own mean $\boldsymbol\mu_k$ but one **shared** covariance matrix $\Sigma$. Take the log of the numerator above and drop everything that's the same for every class. What remains is the **discriminant score**

$$\delta_k(\mathbf{x}) = \mathbf{x}^\top \Sigma^{-1}\boldsymbol\mu_k - \tfrac12 \boldsymbol\mu_k^\top \Sigma^{-1}\boldsymbol\mu_k + \log \pi_k,$$

and you predict the class with the highest score. The quadratic term $\mathbf{x}^\top\Sigma^{-1}\mathbf{x}$ was the same for every class, so it cancelled: each score is **linear in $\mathbf{x}$**, and so are the boundaries between classes.

Fitting is just counting and averaging:

- **Priors** $\hat\pi_k$: the share of training examples in class $k$.
- **Means** $\hat{\boldsymbol\mu}_k$: the average of class $k$'s examples.
- **Pooled covariance**: $\hat\Sigma = \frac{1}{n - K}\sum_k \sum_{i \in k} (\mathbf{x}_i - \hat{\boldsymbol\mu}_k)(\mathbf{x}_i - \hat{\boldsymbol\mu}_k)^\top$.

No iterations, no learning rate: a closed form, fast even on large data.

:::callout tip Why Σ⁻¹ matters
Comparing $\mathbf{x}$ with each mean by plain distance would ignore how the features vary together. $\Sigma^{-1}$ measures distance in the *Mahalanobis* sense: a step along a direction where the data is naturally spread out counts for less than the same step along a tight direction. With strongly correlated features, a nearest-mean classifier can be badly wrong while LDA is nearly perfect. You'll see exactly that in the exercise.
:::

## Quadratic discriminant analysis (QDA)

Let every class have its own covariance $\Sigma_k$. The quadratic terms no longer cancel, so the boundaries become **quadratic** curves: ellipses, parabolas and hyperbolas. QDA is more flexible, but it has to estimate a full covariance per class: $K \cdot d(d+1)/2$ numbers. With 10 classes and 50 features that's 12,750 parameters, against 1,275 for LDA's shared matrix. QDA needs much more data, and with too little it overfits.

**Regularised discriminant analysis** sits in between: shrink each $\hat\Sigma_k$ towards the pooled $\hat\Sigma$, and optionally shrink that towards a diagonal matrix. Choose the amounts by cross-validation. Shrinking the covariance is also how LDA copes when there are more features than examples and $\hat\Sigma$ can't be inverted.

## LDA versus logistic regression

With two classes, LDA's log-odds are linear in $\mathbf{x}$, which is exactly the form of logistic regression. The models agree on *form* but estimate the coefficients differently:

- LDA fits the Gaussian model of $\mathbf{x}$. When that assumption holds, it uses the data more efficiently and needs fewer examples to reach its best accuracy.
- Logistic regression assumes nothing about how $\mathbf{x}$ is distributed. It's more robust when the classes are skewed or have outliers, and it usually wins once data is plentiful.

A classic result on generative and discriminative pairs puts it this way: the generative model approaches *its* best error faster, but the discriminative one usually has the lower best error. Small data favours generative models; large data favours discriminative ones.

## Fisher's view: LDA as a projection

Fisher arrived at the same direction from a different question. Which projection $\mathbf{w}^\top\mathbf{x}$ makes the classes as separate as possible, relative to the spread within each class? The answer maximises

$$\frac{\text{variance between class means}}{\text{variance within classes}} = \frac{\mathbf{w}^\top S_B\,\mathbf{w}}{\mathbf{w}^\top S_W\,\mathbf{w}},$$

and for two classes it's $\mathbf{w} \propto \Sigma^{-1}(\boldsymbol\mu_1 - \boldsymbol\mu_0)$. With $K$ classes there are at most $K - 1$ useful directions. That makes LDA a *supervised* alternative to PCA for visualising labelled data: PCA keeps the directions of greatest variance, LDA keeps the directions that best separate the classes.

:::callout interview When would you reach for a generative classifier?
When the training data is small and the class shapes are roughly Gaussian. When you also want $p(\mathbf{x})$, for instance to flag inputs unlike anything seen in training. When some features are missing at prediction time, since you can marginalise them out. And when you need a fast, closed-form baseline.
:::

:::exercise
id: stat-lda
title: LDA from scratch
--- prompt
Write `fit_lda(X, y)` and `predict_lda(model, X)`.

- `fit_lda` returns a dict with `"classes"` (the sorted unique labels), `"priors"` (class frequencies), `"means"` (one row per class) and `"cov"`, the pooled within-class covariance: the sum over classes of Σ (x − μ_k)(x − μ_k)ᵀ, divided by n − K.
- `predict_lda` computes δ_k(x) = xᵀΣ⁻¹μ_k − ½ μ_kᵀΣ⁻¹μ_k + log π_k for every row of `X` and every class, and returns the label of the class with the highest score.
--- starter
import numpy as np

def fit_lda(X, y):
    classes = np.unique(y)
    means = np.array([X[y == c].mean(axis=0) for c in classes])
    return {"classes": classes, "means": means}


def predict_lda(model, X):
    # Nearest class mean: ignores the covariance and the priors
    d = ((X[:, None, :] - model["means"][None, :, :]) ** 2).sum(axis=2)
    return model["classes"][d.argmin(axis=1)]
--- solution
import numpy as np

def fit_lda(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)
    n, d = X.shape
    priors = np.array([np.mean(y == c) for c in classes])
    means = np.array([X[y == c].mean(axis=0) for c in classes])
    cov = np.zeros((d, d))
    for c, mu in zip(classes, means):
        R = X[y == c] - mu
        cov += R.T @ R
    cov /= n - len(classes)
    return {"classes": classes, "priors": priors, "means": means, "cov": cov}


def predict_lda(model, X):
    X = np.asarray(X, dtype=float)
    W = np.linalg.solve(model["cov"], model["means"].T)
    scores = X @ W - 0.5 * np.sum(model["means"].T * W, axis=0) + np.log(model["priors"])
    return model["classes"][scores.argmax(axis=1)]
--- tests
import numpy as np
rng = np.random.default_rng(1)
L = np.linalg.cholesky(np.array([[1.0, 0.9], [0.9, 1.0]]))
def sample(mean, n):
    return rng.normal(size=(n, 2)) @ L.T + np.array(mean)
X = np.vstack([sample([0, 0], 400), sample([2, 0], 400)])
y = np.array([0] * 400 + [1] * 400)
m = fit_lda(X, y)
assert {"classes", "priors", "means", "cov"} <= set(m), "Return the classes, priors, means and pooled covariance"
R = np.vstack([X[y == c] - X[y == c].mean(axis=0) for c in (0, 1)])
assert np.allclose(m["cov"], R.T @ R / (len(y) - 2)), "Pool the within-class scatter and divide by n − K"
Xt = np.vstack([sample([0, 0], 1000), sample([2, 0], 1000)])
yt = np.array([0] * 1000 + [1] * 1000)
acc = np.mean(predict_lda(m, Xt) == yt)
assert acc > 0.97, f"Accuracy {acc:.3f}: with correlated features the scores must use Σ⁻¹, not plain distance to the means"
mi = fit_lda(np.vstack([sample([0, 0], 900), sample([2, 0], 100)]), np.array([0] * 900 + [1] * 100))
assert np.allclose(mi["priors"], [0.9, 0.1]), "Priors are the class frequencies"
point = np.array([[1.2, 0.0]])
m2 = dict(m, priors=np.array([0.5, 0.5]))
assert predict_lda(m2, point)[0] == 1, "With equal priors this point is closer (in Mahalanobis terms) to class 1"
m2 = dict(m, priors=np.array([0.99, 0.01]))
assert predict_lda(m2, point)[0] == 0, "A very rare class needs stronger evidence: add log π_k to each score"
labels = np.array(["cat"] * 400 + ["dog"] * 400)
assert set(predict_lda(fit_lda(X, labels), Xt[:5])) <= {"cat", "dog"}, "Return the original class labels"
shift = np.array([3.0, -7.0])
assert np.array_equal(predict_lda(fit_lda(X + shift, y), Xt + shift), predict_lda(m, Xt)), "Moving all the data by the same amount shouldn't change any prediction: subtract ½ μᵀΣ⁻¹μ for each class"
m2 = dict(m, priors=np.array([0.9, 0.1]))
assert list(predict_lda(m2, np.array([[1.13, 0.0], [1.26, 0.0]]))) == [0, 1], "With priors 0.9 and 0.1 the boundary moves from 1 to about 1.2, by ln 9 / 10.5"
--- hint
`np.linalg.solve(cov, means.T)` gives Σ⁻¹μ_k as one column per class. Then the scores are `X @ W` minus half of each column's `μ_k · Σ⁻¹μ_k`, plus `np.log(priors)`. Take `argmax` along axis 1 and index into `classes`.
:::

:::quiz
Q: Why are LDA's decision boundaries straight lines (hyperplanes)?
+ All classes share one covariance matrix
- Because it uses a linear kernel to compare each input with the class means
- Because the class means lie on a line
- Because gradient descent trains it
E: With a shared Σ, xᵀΣ⁻¹x is the same for every class and drops out of the comparison.

Q: QDA with 3 classes and 10 features estimates one covariance matrix per class. Each symmetric 10 × 10 matrix has 55 free entries. How many covariance parameters is that in total?
= 165
E: 3 × 55 = 165, against 55 for LDA's single shared matrix.

Q: When is LDA most likely to beat logistic regression?
+ Small training sets where each class is roughly Gaussian with a similar spread
- Large datasets with heavy-tailed, non-Gaussian features
- When there are many outliers
- Never: they are the same model
E: When LDA's assumptions hold they act like extra data; logistic regression is more robust when they don't.

Q: What can a generative classifier give you that a purely discriminative one can't?
+ How likely an input is in the first place
- Class probabilities that always sum to one
- Support for more than two classes at the same time
- Maximum-likelihood training
E: Modelling p(x | y) also gives p(x), which helps to flag inputs unlike anything seen in training. Logistic regression gives probabilities too, but only p(y | x).
:::
