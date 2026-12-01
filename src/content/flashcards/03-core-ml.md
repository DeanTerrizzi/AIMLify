---
id: core-ml
title: Core Machine Learning
description: Bias and variance, regularisation and the classic algorithms in one place.
icon: Brain
---

Q: The bias–variance decomposition of squared error
A: Expected error $=$ bias$^2$ $+$ variance $+$ irreducible noise. Simple models have high bias; flexible models have high variance.

Q: Signs of underfitting versus overfitting
A: Underfitting: high training error close to validation error. Overfitting: low training error, much higher validation error.

Q: Remedies for overfitting
A: More data, data augmentation, regularisation (L1, L2 and dropout), early stopping, a simpler model, ensembling.

Q: L1 versus L2 regularisation
A: L1 (lasso) drives some weights exactly to zero, selecting features. L2 (ridge) shrinks all weights smoothly and handles correlated features gracefully.

Q: Logistic regression in one line
A: $P(y = 1 \mid x) = \sigma(w^\top x + b)$, trained with cross-entropy. Each coefficient changes the log-odds; $e^{w_j}$ is the odds ratio per unit of $x_j$.

Q: k-nearest neighbours: training and prediction cost
A: No training; prediction compares the query with all $n$ stored points, $O(nd)$ per query. It needs feature scaling and struggles in high dimensions.

Q: Naive Bayes assumption
A: Features are conditionally independent given the class, so $P(x \mid y) = \prod_j P(x_j \mid y)$. Usually false, yet a fast, strong text baseline.

Q: Gini impurity and entropy of a node with class proportions $p_k$
A: Gini: $1 - \sum_k p_k^2$. Entropy: $-\sum_k p_k \log_2 p_k$. Trees choose splits that reduce impurity the most.

Q: Bagging versus boosting
A: Bagging trains models independently on bootstrap samples and averages them, reducing variance (random forests). Boosting trains models in sequence, each correcting the last, reducing bias (gradient boosting).

Q: What does each tree in gradient boosting fit?
A: The negative gradient of the loss at the current predictions: the residuals, for squared error. Its output is added with a small learning rate.

Q: Support vector machine
A: Finds the separating hyperplane with the largest margin; only the support vectors define it. Kernels such as RBF give nonlinear boundaries without explicit feature maps.

Q: k-means objective and its assumptions
A: Minimises the within-cluster sum of squared distances to centroids. Assumes compact, roughly spherical clusters of similar size; sensitive to initialisation (use k-means++).

Q: Gaussian mixture model versus k-means
A: A GMM fits soft, probabilistic assignments and full covariances with the EM algorithm, so it handles elongated clusters; k-means is the hard-assignment, spherical special case.

Q: t-SNE and UMAP: the main caveat
A: They're for visualisation. Cluster sizes and distances between clusters in the picture aren't reliable, and results change with the hyperparameters.

Q: Why scale features?
A: Distance-based models (k-NN, k-means, SVMs) and gradient-trained models are sensitive to feature scales. Tree models aren't. Fit the scaler on training data only.
