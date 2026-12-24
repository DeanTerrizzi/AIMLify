---
topic: ml-fundamentals
---

:::problem
id: mlf-diagnose-underfit
title: Diagnose the Learning Curve
difficulty: 1
tags: bias-variance, diagnosis
source: Classic
--- prompt
A model has 30% training error and 31% validation error, and the best achievable error is believed to be about 5%. What is the most likely problem, and the best next step?
--- choices
+ High bias (underfitting): use a more expressive model or better features
- High variance (overfitting): add regularisation
- Data leakage: rebuild the validation split
- Nothing: the training and validation errors are close
--- hint
Compare training error with the achievable error, then compare training with validation error.
--- solution
Training error is far above what's achievable, so the model can't even fit the training data: that's high bias. The small gap between training and validation error shows variance isn't the issue, so more regularisation or more data won't help much. Increase capacity, add features or train longer.
:::

:::problem
id: mlf-l1-sparsity
title: Which Penalty Selects Features?
difficulty: 1
tags: regularisation, lasso, sparsity
source: Classic
--- prompt
You want a linear model that sets many coefficients exactly to zero, so it uses only a few features. Which regularisation should you use?
--- choices
- L2 (ridge)
+ L1 (lasso)
- Dropout
- Early stopping
--- hint
Think about the shape of the constraint region: a diamond or a circle?
--- solution
The L1 penalty's constraint region is a diamond with corners on the axes, so the optimum often lands where some coefficients are exactly zero. L2 shrinks coefficients smoothly towards zero but almost never exactly to it. Elastic net combines both, which helps when features are correlated.
:::

:::problem
id: mlf-knn-cost
title: The Cost of a k-NN Query
difficulty: 1
tags: knn, complexity
answer: 1e8
tolerance: 1%
source: AIMLify
--- prompt
A brute-force k-nearest-neighbour classifier stores 1,000,000 training points with 100 features each. Roughly how many multiply-add operations does computing the distances for **one** query take?
--- hint
Each distance needs one operation per feature.
--- solution
$10^6$ points $\times$ 100 features $= 10^8$ multiply-adds per query. That's why k-NN has no training cost but expensive predictions, and why large-scale nearest-neighbour search uses approximate indexes such as IVF or HNSW.
:::

:::problem
id: mlf-naive-bayes
title: Naive Bayes by Hand
difficulty: 2
tags: naive bayes, bayes, classification
answer: 0.4*0.3*0.2/(0.4*0.3*0.2 + 0.6*0.05*0.02)
tolerance: 0.5%
source: AIMLify
--- prompt
40% of messages are spam. The word "free" appears in 30% of spam and 5% of legitimate messages; "winner" appears in 20% of spam and 2% of legitimate messages. Assuming the words occur independently given the class (the naive Bayes assumption), what is the probability that a message containing both words is spam?
--- hint
Multiply the prior by each word's likelihood for each class, then normalise.
--- solution
Spam score: $0.4 \times 0.3 \times 0.2 = 0.024$. Legitimate score: $0.6 \times 0.05 \times 0.02 = 0.0006$. So
$$P(\text{spam} \mid \text{both}) = \frac{0.024}{0.024 + 0.0006} \approx 0.976.$$
Naive Bayes' independence assumption is rarely true, but its rankings are often good enough, which makes it a fast, strong baseline for text.
:::

:::problem
id: mlf-gini
title: Gini Impurity of a Node
difficulty: 1
tags: decision trees, impurity
answer: 1 - 0.6^2 - 0.4^2
tolerance: 0.5%
source: Classic
--- prompt
A decision-tree node contains 6 positive and 4 negative examples. What is its Gini impurity?
--- hint
Gini $= 1 - \sum_k p_k^2$.
--- solution
$1 - (0.6^2 + 0.4^2) = 1 - 0.52 = 0.48$. A pure node has Gini 0; a 50/50 binary node has the maximum, 0.5.
:::

:::problem
id: mlf-information-gain
title: Information Gain of a Split
difficulty: 2
tags: decision trees, entropy, information gain
answer: 1 + (0.75*log2(0.75) + 0.25*log2(0.25))
tolerance: 0.5%
source: AIMLify
--- prompt
A node holds 8 positive and 8 negative examples. A split sends 6 positives and 2 negatives left, and 2 positives and 6 negatives right. What is the information gain, in bits?
--- hint
Parent entropy is 1 bit. Each child has class proportions 0.75 and 0.25.
--- solution
Each child has entropy $H(0.75) = -(0.75\log_2 0.75 + 0.25\log_2 0.25) \approx 0.811$ bits. Both children hold half the data, so the weighted child entropy is 0.811 and the gain is $1 - 0.811 \approx 0.189$ bits.
:::

:::problem
id: mlf-logistic-odds
title: Reading a Logistic Coefficient
difficulty: 1
tags: logistic regression, interpretation, odds
answer: exp(0.7)
tolerance: 0.5%
source: Classic
--- prompt
In a logistic regression, the coefficient on "number of previous purchases" is 0.7. By what factor do the **odds** of buying multiply for each additional previous purchase, holding the other features fixed?
--- hint
Logistic regression models the log-odds as a linear function.
--- solution
The log-odds rise by 0.7 per unit, so the odds multiply by $e^{0.7} \approx 2.01$: each extra purchase roughly doubles the odds. Note it's the odds, not the probability, that double.
:::

:::problem
id: mlf-forest-decorrelation
title: Why Random Forests Subsample Features
difficulty: 2
tags: random forests, ensembles, variance
source: Classic
--- prompt
Why does a random forest consider only a random subset of features at each split, rather than all of them?
--- choices
- To make each tree more accurate on its own
+ To decorrelate the trees, so averaging them reduces variance more
- To reduce bias
- To make training deterministic
--- hint
Recall how the variance of an average depends on correlation between its terms.
--- solution
If one feature is very strong, every tree would split on it first and the trees would be highly correlated, so averaging would barely reduce variance. Random feature subsets force trees to differ. Each tree may be slightly worse alone, but the ensemble's variance, roughly $\rho\sigma^2 + (1 - \rho)\sigma^2/n$, falls because $\rho$ falls.
:::

:::problem
id: mlf-boosting-residuals
title: What Each Boosting Tree Learns
difficulty: 2
tags: gradient boosting, residuals
source: Classic
--- prompt
In gradient boosting with squared-error loss, what is each new tree trained to predict?
--- choices
- The original target values, on a new random sample of the rows
+ The residuals of the current ensemble
- A random subset of the targets
- The errors of the first tree, which every later tree tries to correct
--- hint
For $L = \tfrac12(y - F)^2$, what is $-\partial L / \partial F$?
--- solution
Each tree fits the negative gradient of the loss with respect to the current predictions. For squared error that is exactly the residual $y - F(x)$, so each tree corrects what the ensemble still gets wrong. Its output is added with a small learning rate (shrinkage), which is why boosting needs many trees but generalises well.
:::

:::problem
id: mlf-kmeans-shapes
title: When k-Means Fails
difficulty: 2
tags: clustering, k-means, gmm
source: AIMLify
--- prompt
Your data forms two long, thin, parallel clusters (or two interleaving crescents). k-means with $k = 2$ splits them badly. Why?
--- choices
+ It assumes compact, roughly round clusters
- It needs more iterations to converge on clusters this long
- It only works in one dimension, and these clusters need two
- k must always be larger than the number of clusters
--- hint
What shape is the region of points closest to a centroid?
--- solution
Each k-means cluster is the set of points nearest one centroid, a convex region, and the objective favours compact, spherical clusters. Elongated or curved clusters violate that. Gaussian mixture models (with full covariances) handle elongated clusters; density-based (DBSCAN) or spectral clustering handle curved ones.
:::

:::problem
id: mlf-pca-variance
title: Variance Explained
difficulty: 1
tags: pca, dimensionality reduction
answer: 8/10
tolerance: 0.5%
source: AIMLify
--- prompt
The covariance matrix of a five-feature dataset has eigenvalues 5, 3, 1, 0.5 and 0.5. What fraction of the total variance do the first two principal components explain? Give a decimal.
--- hint
Variance explained is each eigenvalue's share of the eigenvalue sum.
--- solution
The total variance is $5 + 3 + 1 + 0.5 + 0.5 = 10$, and the first two components carry $5 + 3 = 8$, so they explain 80%.
:::

:::problem
id: mlf-ridge-dof
title: Effective Degrees of Freedom in Ridge Regression
difficulty: 4
tags: ridge, regularisation, svd, model complexity
answer: 9/10 + 1/2
tolerance: 0.5%
source: Classic
--- prompt
The effective degrees of freedom of ridge regression with penalty $\lambda$ is $\text{df}(\lambda) = \sum_j \frac{d_j^2}{d_j^2 + \lambda}$, where $d_j$ are the singular values of the design matrix. A two-feature design matrix has singular values 3 and 1. What is $\text{df}(\lambda)$ at $\lambda = 1$?
--- hint
Compute each term separately: $\frac{9}{9 + 1}$ and $\frac{1}{1 + 1}$.
--- solution
$$\text{df}(1) = \frac{9}{10} + \frac{1}{2} = 1.4.$$
With $\lambda = 0$ it would be 2 (ordinary least squares uses both parameters fully); as $\lambda \to \infty$ it falls to 0. Ridge shrinks the directions with small singular values (low-variance directions of the data) the most, which is exactly where least squares is noisiest.
:::
