---
track: hidden-layers
title: Hidden Layers exam
minutes: 45
questions: 27
coding: 1
coding_points: 3
pass: 70
---
This exam covers core machine learning and deep learning: supervised learning, honest evaluation, trees and ensembles, running an ML project, unsupervised learning, statistical learning, neural networks from scratch, and the main deep architectures. Many questions are the kind ML interviewers ask, so treat it as practice for those too.

:::topic supervised hl-supervised Supervised learning
Q: A linear regression on house prices has a coefficient of 2,000 on "square metres". What does that mean?
+ With the other features fixed, each extra square metre goes with a price 2,000 higher
- Each extra square metre causes the price to rise by 2,000, whatever else you change about the house
- Square metres is the most important feature
- 2,000 houses were used to fit the model
E: Coefficients describe associations with everything else held constant. Causal claims need more than a regression, and importance depends on the feature's scale too.

Q: Why does logistic regression use the log loss (cross-entropy) instead of squared error on the probabilities?
+ Log loss is convex in the weights and punishes confident wrong predictions heavily
- Squared error can't be computed for probabilities
- Log loss is faster to compute
- Squared error always gives negative gradients
E: With a sigmoid output, squared error makes the loss non-convex and gives tiny gradients for confidently wrong predictions. Log loss fixes both and is the maximum-likelihood objective.

Q: On perfectly separable data, what happens to unregularised logistic regression's weights during training?
+ They grow without bound
- They converge to zero, because the loss is already at its minimum
- They oscillate between two values on either side of the best one
- They stay at zero
E: The loss can always be reduced by scaling the weights up, so they never settle. Regularisation, or early stopping, keeps them finite.

Q: Which loss is most robust to a few huge outliers in a regression target?
+ Mean absolute error (or Huber)
- Mean squared error
- Squared error with no bias term
- Cross-entropy
E: Squaring makes outliers dominate the loss. Absolute error grows only linearly, and Huber is quadratic near zero and linear for large errors.

Q: Training error is high and validation error is about the same. Which change is most likely to help?
+ A more flexible model
- More regularisation, to bring the two errors closer together
- Fewer features, so that there is less noise to fit
- Stopping training earlier, before it overfits
E: Both errors being high means high bias. More capacity helps here; more regularisation would make it worse.

Q: Why does L1 regularisation tend to set some weights exactly to zero, unlike L2?
+ Its pull towards zero doesn't fade as the weight gets small
- L1 penalises large weights more than L2 does, so they hit zero first
- L1 removes features with missing values
- L2 is applied only to the bias
E: The L1 gradient is $\lambda\,\mathrm{sign}(w)$, which doesn't shrink as $w$ gets small. L2's pull, $2\lambda w$, fades near zero, so weights get small but rarely exactly zero.

Q: Ridge regression adds $\lambda \lVert w\rVert^2$ to the loss. What happens as $\lambda \to \infty$?
+ The weights shrink towards zero and the model predicts roughly the mean
- The model fits the training data perfectly
- The weights grow
- Nothing changes
E: With a huge penalty, any non-zero weight costs more than it saves, so only the intercept is left (which is usually not penalised).

Q: Which statement about the bias–variance trade-off is correct?
+ More flexible models usually lower bias but raise variance
- More data increases variance
- Regularisation lowers both bias and variance
- Bias and variance can be read directly from the training error
E: Flexibility lets a model fit the true pattern (lower bias) but also the noise (higher variance). More data mainly reduces variance.

Q: A multiclass model outputs logits $z$. Which operation turns them into class probabilities?
+ Softmax
- Sigmoid on each logit independently
- ReLU
- Normalising by the largest logit
E: Softmax exponentiates and normalises, so the outputs are positive and sum to 1 across the classes. Per-class sigmoids are for multi-label problems, where several classes can be true at once.

Q: Early stopping acts like which kind of regularisation?
+ Limiting how far the weights can move, much like L2
- Dropping features at random, so no unit can rely on another one
- Adding noise to the labels, so the model can't memorise them
- Making the model deeper
E: Stopping before convergence keeps the weights close to their (small) initial values, which behaves much like an L2 penalty.
:::

:::topic evaluation hl-evaluation Evaluating models honestly
Q: A fraud model flags 100 transactions, 80 of which are really fraud. There were 200 frauds in total. What is its precision?
= 0.8 ~ 0.001
E: Precision is $80 / 100 = 0.8$: of everything flagged, 80% was right.

Q: Same model: 80 of the 200 real frauds were flagged. What is its recall?
= 0.4 ~ 0.001
E: Recall is $80 / 200 = 0.4$: it catches 40% of all fraud.

Q: With precision 0.8 and recall 0.4, what is the F1 score?
= 2*0.8*0.4/(0.8+0.4) ~ 0.001
E: $F_1 = \frac{2PR}{P + R} = \frac{0.64}{1.2} \approx 0.533$. The harmonic mean is pulled towards the weaker of the two.

Q: Only 0.5% of transactions are fraud. A model that always predicts "not fraud" has what accuracy?
= 0.995 ~ 0.0001
E: It's right on the 99.5% of legitimate transactions, and useless. Accuracy hides failure on rare classes.

Q: For a heavily imbalanced problem, why is the precision–recall curve often more informative than the ROC curve?
+ ROC can look excellent while precision is poor
- ROC curves can't be computed when one class is much rarer than the other
- Precision–recall curves don't depend on the threshold, so they're fairer
- ROC curves ignore true positives, which are what matter here
E: With millions of negatives, thousands of false positives still mean a low false-positive rate. Precision exposes them directly.

Q: What does an ROC AUC of 0.5 mean?
+ It ranks a random positive above a random negative only half the time
- Half of its predictions are correct, whichever threshold is used to make them
- The model is perfect on half the classes
- The threshold is set at 0.5
E: AUC is the probability that a random positive gets a higher score than a random negative. 0.5 is a coin flip; 1.0 is perfect ranking.

Q: You predict next month's sales. Why is a random k-fold split a bad way to evaluate?
+ The training folds contain data from after the test period
- k-fold needs at least 10 folds to give a reliable answer on monthly data
- Sales data has too many features for the folds to be balanced
- Random splits are too slow
E: Time-series evaluation must respect time: train on the past, test on the future, for example with forward-chaining splits.

Q: You standardise the full dataset, then run cross-validation. What's wrong?
+ The scaling used statistics from the validation folds: a mild form of leakage
- Standardisation should happen after training
- Cross-validation can't be used with standardised data
- Nothing: scaling doesn't use the labels
E: Every preprocessing step that learns from data (means, variances, vocabularies, imputers) must be fitted inside each training fold, usually with a pipeline.

Q: A model's predicted probabilities are well calibrated. What does that mean?
+ Among cases where it predicts 0.7, about 70% are actually positive
- It has high accuracy
- Its AUC is above 0.9
- Its probabilities are all between 0.4 and 0.6
E: Calibration is about trusting the numbers themselves. A model can rank well (high AUC) and still be badly calibrated.

Q: You tuned 200 hyperparameter combinations on the validation set and report the best validation score. What's the risk?
+ The score is optimistic, so you need an untouched test set
- 200 combinations is too few to be sure that the best one has been found
- Validation scores are pessimistic, so the model is better than it looks
- The model will underfit, because tuning makes it simpler each time
E: Selecting the best of many tries on the same data inflates the estimate. Keep a final test set that's used once.

Q: Which is a red flag for data leakage?
+ A single feature that predicts the label almost perfectly
- Validation accuracy a few points below training accuracy
- A model that trains slowly
- Missing values in a feature
E: Suspiciously strong single features (an "account closed" date when predicting churn, say) often encode the answer itself.
:::

:::topic classic hl-classic Trees, ensembles & classic ML
Q: A node holds 8 examples of class A and 2 of class B. What is its Gini impurity?
= 1-(0.8^2+0.2^2) ~ 0.001
E: $1 - (0.8^2 + 0.2^2) = 1 - 0.68 = 0.32$.

Q: Why does a random forest usually generalise better than a single deep decision tree?
+ Averaging many decorrelated trees cuts variance while keeping bias low
- Each tree in a forest is shallower and more accurate
- Forests use gradient descent
- Forests can extrapolate beyond the training range
E: Bagging plus random feature subsets give many diverse, overfit trees whose errors partly cancel when averaged.

Q: What is out-of-bag error in a random forest?
+ Error on the examples each tree didn't see in its bootstrap sample
- Error on a separate holdout set
- Training error of the full forest
- Error from the features that were left out of every tree when it was grown
E: Each bootstrap sample leaves out about a third of the data, so every example can be scored by the trees that never trained on it.

Q: Gradient boosting builds trees one after another. What does each new tree fit?
+ The negative gradient of the loss at the current predictions
- A random subset of the original labels, so that the trees stay different
- The same targets as the first tree, starting from new random splits
- The features with the highest variance
E: Each tree corrects the ensemble's current mistakes, which is gradient descent in function space. For squared error, the negative gradient is simply the residuals.

Q: In gradient boosting, lowering the learning rate (shrinkage) usually requires what, and gives what?
+ More trees, and often better generalisation
- Fewer trees, and faster training
- Deeper trees, and lower bias only
- No change in the number of trees
E: Smaller steps need more rounds but tend to generalise better. Tune them together, often with early stopping on a validation set.

Q: Impurity-based feature importances from tree models have which known bias?
+ They favour features with many possible splits
- They favour binary features, because those split the data cleanly in two
- They always sum to zero, so half of the features look harmful
- They are identical to SHAP values, so they inherit the same errors
E: Features with many split points can reduce impurity by chance. Permutation importance on held-out data is a more reliable check. Continuous and high-cardinality features have the most of them.

Q: In a soft-margin SVM, what does a larger $C$ do?
+ Penalises margin violations more, fitting the training data more tightly
- Widens the margin and tolerates more errors
- Changes the kernel to a polynomial
- Removes the support vectors
E: Large $C$ means violations are expensive: lower bias, higher variance. Small $C$ allows a wider, softer margin.

Q: What does the kernel trick let an SVM do?
+ Use a high-dimensional feature space without computing the mapping
- Train without any labels
- Use gradient boosting inside the SVM, with each kernel acting as a tree
- Skip the optimisation step
E: Replacing $x \cdot x'$ with $k(x, x')$ gives non-linear boundaries at the cost of working with kernel values between pairs of points.

Q: Why does k-nearest neighbours struggle when there are hundreds of features?
+ All points become nearly equally far apart
- It can't store that many features for every training example
- It becomes a linear model
- Distances can't be computed beyond three dimensions
E: That's the curse of dimensionality: distance contrasts shrink, and irrelevant features drown out the useful ones.

Q: Naive Bayes assumes what?
+ The features are conditionally independent given the class
- The features are normally distributed
- The classes are balanced
- The features are independent of the class
E: The "naive" assumption is rarely true, but naive Bayes still ranks classes well surprisingly often, especially for text.
:::

:::topic ml-project hl-ml-project The ML project
Q: A bank wants to "reduce loan defaults". Which is the best-posed prediction task?
+ When a customer applies, predict whether they'll miss three payments within a year
- Predict which customers are bad, using everything the bank has ever recorded about them, including what happened after the loan
- Predict the default rate of the whole bank next year, so that the board can set aside enough money to cover the losses
- Cluster the bank's customers into risk groups, and let each branch decide what to do with the customers in each group
E: A good task names the label, the moment of prediction and the information allowed at that moment. Vague goals produce models that can't be evaluated or used. Here, that means only what's known when the application is decided.

Q: Why build a simple baseline before a complex model?
+ It shows how much the complex model adds, and it catches pipeline bugs early
- Baselines are required by most libraries, which refuse to fit a complex model first
- Complex models can't be trained without one
- A baseline is always good enough to deploy
E: Predicting the majority class, the last value or a simple rule often gets surprisingly far. If a complex model barely beats it, that's worth knowing.

Q: A `customer_id` column turns out to be one of the most predictive features in validation. What should you suspect?
+ Leakage: the ID may encode when or how the data was collected
- That IDs are genuinely good predictors, because every customer is different
- That the model needs more regularisation, to stop it relying on one column
- That the validation set is too small
E: Features that shouldn't carry information but do are the classic sign of leakage. Find out why before using them.

Q: What is Simpson's paradox?
+ A trend in every subgroup vanishes or reverses when they're combined
- Adding more data makes a model worse, because the new data comes from new groups
- A model that's accurate overall turns out to be inaccurate in every one of its subgroups
- Correlation between two variables shrinks towards zero as the sample grows
E: A treatment can look better in every hospital and worse overall if it is given more often in the hospital with the sickest patients.

Q: What does adversarial validation check?
+ Whether a classifier can tell training rows from test rows
- Whether the model resists adversarial examples built from the test set
- Whether two models agree on the test set
- Whether the labels are correct
E: An area under the ROC curve near 0.5 means the sets look alike. A high one warns you that validation scores may not carry over to the test set.

Q: You target-encode a category with thousands of levels, replacing each level with the mean label for that level. Why compute the encoding out of fold?
+ Otherwise each row's own label leaks into its feature
- It makes the encoding faster, because each fold has fewer rows
- It handles missing values
- It keeps the number of columns small enough to fit in memory
E: Compute each row's encoding from the other folds, and add smoothing towards the overall mean for rare levels.

Q: Why encode the hour of day as $\sin(2\pi h/24)$ and $\cos(2\pi h/24)$ rather than as the number $h$?
+ So that 23:00 and 00:00 end up close together
- To make the feature positive, which most models need
- Because models can't use integers, only values between −1 and 1
- To reduce the number of features the model has to learn from
E: Any cyclical feature, such as day of the week or month, has the same problem with a plain number.

Q: Two annotators agree on 90% of items, but 85% agreement would be expected by chance. What is Cohen's kappa?
= 1/3 ~ 0.01
E: $\kappa = (0.90 - 0.85) / (1 - 0.85) = 0.05 / 0.15 \approx 0.33$. Raw agreement looks high, but most of it is what chance would give.

Q: With the same number of trials, why does random search usually beat grid search?
+ It tries many more distinct values of the hyperparameters that matter
- Random search uses a smarter model of the loss
- Grid search can't handle continuous hyperparameters, so it leaves some of them out
- Random search needs no validation set
E: With 9 trials on two hyperparameters, a $3 \times 3$ grid tests only 3 values of the important one; random search tests 9.
:::

:::topic unsupervised hl-unsupervised Unsupervised learning
Q: Which assumption makes k-means struggle with elongated or very differently sized clusters?
+ It assumes roughly spherical clusters of similar size
- It requires labelled data to decide how long each cluster should be
- It only works in two dimensions
- It assumes each feature follows a uniform distribution inside a cluster
E: Nearest-centroid assignment carves space into straight-edged cells. Gaussian mixtures with full covariances handle elongated clusters better.

Q: What does k-means++ improve?
+ The initial choice of centroids
- The final number of clusters, by merging the ones that overlap
- The distance metric, by weighting each feature by its variance
- The speed of each iteration, by updating only some of the points
E: Choosing each new centroid with probability proportional to its squared distance from the existing ones avoids poor starts.

Q: Each k-means iteration alternates between which two steps?
+ Assign every point to its nearest centroid, then move each centroid to the mean of its points
- Split the largest cluster, then merge the two smallest
- Compute an SVD, then cluster the components
- Sample new points, then compute distances
E: Both steps can only lower the within-cluster sum of squares, so k-means always converges, though possibly to a local optimum.

Q: How does a Gaussian mixture model differ from k-means?
+ It gives each point a probability of belonging to each cluster
- It needs labels
- It always finds the global optimum, because its likelihood has a single peak
- It only works with one cluster
E: A GMM fitted with EM is like probabilistic k-means with per-cluster covariance matrices.

Q: Why standardise features before PCA?
+ Otherwise features with large units dominate the components
- PCA requires all values to be positive, and standardising shifts them
- Standardising removes the correlations that would confuse the SVD
- PCA can't handle more than 10 features
E: PCA finds directions of maximum variance. A feature measured in pennies would swamp one measured in thousands.

Q: The first two principal components explain 90% of the variance. What can you conclude?
+ Projecting onto them keeps most of the data's spread
- The data has exactly two features that matter, and the rest are copies
- The two components are the most predictive features for any task you choose
- The remaining components are noise, so removing them helps every model
E: Variance isn't the same as usefulness for a task. A low-variance direction can still matter most for the labels.

Q: What is t-SNE good for, and what is it *not* good for?
+ Good for visualising local neighbourhoods; not for reading distances between clusters or cluster sizes
- Good for compressing data for a downstream model; not for visualisation
- Good for exact distances; not for local structure
- Good for any task PCA can do, only faster
E: t-SNE preserves who is near whom, but distorts global geometry. Gaps and sizes in the plot can mislead.

Q: A robust z-score uses the median and the median absolute deviation instead of the mean and standard deviation. Why?
+ Outliers can't drag the centre and spread estimates with them
- It's faster to compute
- It works only for normal data, where the median and the mean are the same
- It makes all scores positive
E: A few extreme values inflate the standard deviation and hide themselves. Median-based statistics resist that.

Q: How many principal components can a dataset with 50 samples and 1,000 features have, at most, with non-zero variance?
= 49 ~ 0
E: After centring, the data spans at most $n - 1 = 49$ dimensions, so at most 49 components have non-zero variance.

Q: Which method is most natural for anomaly detection when you have almost no labelled anomalies?
+ Model what "normal" looks like (density, reconstruction error or isolation) and flag points that don't fit
- Train a supervised classifier on the few anomalies
- Use accuracy to pick a threshold
- Cluster with k = 2 and call the smaller cluster anomalous
E: Unsupervised and one-class methods learn normal behaviour from plentiful normal data. The handful of known anomalies are best kept for evaluation.
:::

:::topic stat-learning hl-stat-learning Statistical learning
Q: Which model suits counts of insurance claims per policy, where policies are held for different lengths of time?
+ Poisson regression, with the log of the time held as an offset
- Linear regression on the raw counts, with the time held as a sample weight
- Logistic regression, predicting whether each policy had more claims than average
- k-means clustering
E: The offset turns the model into one for the claim rate per unit of time, so policies held for longer are expected to have proportionally more claims. The log link keeps the predicted rate positive.

Q: In a logistic regression, a binary feature has coefficient 0.7. What does that mean?
+ It multiplies the odds of the outcome by $e^{0.7} \approx 2$
- It raises the probability of the outcome by 0.7, whatever it was before
- It raises the probability by 70% of whatever it was without the feature
- The feature explains 70% of the variance in the outcome that's left over
E: Coefficients act on the log odds. Their effect on the probability depends on where you start. All of this holds with the other features fixed.

Q: When does a discriminant analysis classifier have a curved (quadratic) decision boundary rather than a straight one?
+ When each class has its own covariance matrix
- When the classes have different means but share one covariance matrix
- When there are more than two classes
- When the features are standardised
E: With a shared covariance, the quadratic terms cancel in the log-ratio of the class densities. QDA fits more parameters, so it needs more data. The two cases are called quadratic (QDA) and linear (LDA) discriminant analysis.

Q: For large datasets, which criterion penalises extra parameters more heavily, AIC or BIC?
+ BIC, whose penalty grows with the size of the dataset
- AIC, always, because its penalty doesn't depend on the data
- They are the same once there are more examples than parameters
- Neither penalises parameters
E: BIC tends to pick smaller models. AIC aims at the best predictions, BIC at finding the true model if it's among the candidates. BIC charges $\ln n$ per parameter against AIC's 2, so it's stricter once $n$ reaches 8.

Q: Why does the lasso set some coefficients exactly to zero when ridge regression doesn't?
+ The L1 penalty has a corner at zero
- The lasso uses a larger penalty for the same value of $\lambda$
- Ridge regression can't be solved exactly, so its zeros are only approximate
- The lasso removes correlated features before fitting
E: The corner means the pull towards zero stays constant, so small coefficients are pushed all the way there. The L2 penalty's pull fades, so it only shrinks them. With strongly correlated features, the lasso tends to pick one of them somewhat arbitrarily.

Q: In a churn study, a customer who joined 3 months ago hasn't churned yet. How should they be treated?
+ As censored: we know only that they stayed at least 3 months
- Dropped from the data
- Counted as having churned at 3 months, the last time they were seen active
- Counted as never churning
E: Dropping them, or treating them as churned, biases the estimates. Kaplan–Meier curves and Cox models handle censoring correctly.

Q: At the first event time, 50 customers are at risk and 5 churn. At the next, 40 are at risk and 4 churn. What is the Kaplan–Meier estimate of the survival after the second event?
= 0.81
E: $(1 - 5/50) \times (1 - 4/40) = 0.9 \times 0.9 = 0.81$. The number at risk falls by more than the churners because of censoring in between.

Q: What does "missing at random" (MAR) mean?
+ Whether a value is missing depends only on data you observed, not on the missing value itself
- Values are missing completely by chance, unrelated to anything
- Whether a value is missing depends on the value itself
- Fewer than 5% of values are missing
E: With MAR, imputation that uses the observed variables can remove the bias. If missingness depends on the missing value itself (MNAR), no method can fix it without extra assumptions.

Q: Why can filling missing values with the column mean be harmful?
+ It shrinks the variance and weakens correlations
- It's too slow for large datasets, because each column needs two passes
- It changes the column's mean, which biases every later calculation
- It only works for categorical columns
E: Multiple imputation, which fills each missing value several times with plausible draws, carries the uncertainty through to the results. Filling in the mean also makes estimates look more precise than they are.
:::

:::topic neural-nets hl-neural-nets Neural networks from scratch
Q: An MLP has layers 784 → 256 → 10 with biases. How many parameters does it have?
= 784*256+256+256*10+10 ~ 0
E: $784 \times 256 + 256 + 256 \times 10 + 10 = 203{,}530$.

Q: Why does a network made only of linear layers (no activations) have no more expressive power than a single linear layer?
+ A composition of linear maps is itself a linear map
- Linear layers can't be trained by backpropagation
- Linear layers have no parameters
- Only the last layer learns
E: $W_2(W_1 x) = (W_2 W_1)x$. Non-linear activations are what let depth add expressiveness.

Q: For $L = (wx - y)^2$, what is $\partial L / \partial w$?
+ $2(wx - y)x$
- $2(wx - y)$
- $(wx - y)^2 x$
- $2wx$
E: By the chain rule: $2(wx - y) \cdot \frac{\partial}{\partial w}(wx - y) = 2(wx - y)x$.

Q: Why is backpropagation efficient?
+ One backward pass reuses shared results for every gradient
- It computes each gradient independently, so they can all run in parallel
- It skips layers whose gradients are too small to change the weights
- It uses finite differences, which need only two forward passes in all
E: Reverse-mode differentiation computes all partial derivatives of a scalar loss at a small constant multiple of the forward cost.

Q: Sigmoid activations in a deep network often cause which problem?
+ Vanishing gradients, because the sigmoid's derivative is at most 0.25
- Exploding gradients, because the sigmoid's outputs grow without any bound
- Dead neurons that output exactly zero forever
- Overfitting on small datasets only
E: Multiplying many factors of at most 0.25 makes early layers learn extremely slowly. ReLU-family activations and normalisation helped fix this.

Q: What is a "dead ReLU"?
+ A unit whose input is negative for every example
- A unit with a weight of exactly 1, so that it copies its input
- A unit that always outputs its input, whatever the sign of that input
- A unit removed by dropout
E: It outputs 0 for every example and gets no gradient, so it rarely recovers. A too-high learning rate can kill many units at once.

Q: He (Kaiming) initialisation scales weights with variance $2/n_{in}$. Why the factor 2 for ReLU networks?
+ ReLU zeroes about half of its inputs
- To make the initial loss exactly 2, so that training curves are comparable
- ReLU outputs can be negative, so both signs need room
- To guarantee that the weights are positive, so that no unit starts dead
E: Keeping the variance of activations roughly constant from layer to layer avoids vanishing or exploding signals at the start of training. Doubling the variance makes up for the half that ReLU removes.

Q: How does Adam differ from SGD with momentum?
+ It also divides each parameter's step by its typical gradient size
- It doesn't use gradients
- It always uses a learning rate of 1 and lets the momentum set the step size
- It only updates the biases
E: Adam combines momentum (first moment) with RMSProp-style scaling (second moment), plus bias correction for the early steps.

Q: What does dropout do at test time, in the usual "inverted dropout" implementation?
+ Nothing: every unit is used as it is
- It drops the same units as it did in the last step of training
- It doubles every weight, to make up for the units lost in training
- It drops half the layers
E: Inverted dropout scales kept activations by $1/(1-p)$ during training, so inference simply uses the full network.

Q: Batch normalisation behaves differently at training and inference time. How?
+ Inference uses running averages, not the batch's statistics
- It's only applied at inference, because training needs the raw activations
- Inference uses the statistics of the test batch, which are more up to date
- There's no difference, which is why it can be left in training mode
E: Forgetting to switch to eval mode, so test batches use their own statistics, is a classic source of mysterious accuracy drops. The running averages are collected during training.
:::

:::topic deep-learning hl-deep-learning Deep learning architectures
Q: A convolution layer takes a 32 × 32 image, uses a 5 × 5 kernel, stride 1 and no padding. What is the output's width?
= 28 ~ 0
E: $(32 - 5)/1 + 1 = 28$.

Q: Same input, kernel 3 × 3, stride 2, padding 1. What is the output width?
= 16 ~ 0
E: $\lfloor (32 + 2 - 3)/2 \rfloor + 1 = 15 + 1 = 16$.

Q: A convolution layer has 64 input channels, 128 output channels and 3 × 3 kernels. How many weights does it have (ignoring biases)?
= 64*128*9 ~ 0
E: Each of the 128 filters has $3 \times 3 \times 64 = 576$ weights: $73{,}728$ in total.

Q: Why do convolutional networks need far fewer parameters than fully connected networks on images?
+ They share each small filter across every position in the image
- They use smaller images
- They don't have biases
- They only learn the final layer, and use fixed filters everywhere before it
E: Locality and weight sharing build in the assumption that a useful pattern (an edge, say) is useful anywhere in the image.

Q: What problem do LSTM gates mainly address in recurrent networks?
+ Gradients that vanish over long sequences
- The cost of multiplying large matrices at every time step
- The need for labelled data at every step of the sequence
- Exploding memory use on GPUs
E: The cell state is updated by addition, controlled by gates, so gradients can flow across many time steps without shrinking at every step.

Q: Why did attention-based models replace RNNs for most language tasks?
+ Attention connects any two positions in one step and processes the whole sequence in parallel
- RNNs can't process text
- Attention needs fewer parameters for any sequence length
- RNNs can't be trained with backpropagation
E: RNNs pass information step by step, which is slow and loses long-range detail. Attention gives direct paths and parallel training.

Q: In scaled dot-product attention, why divide the scores by $\sqrt{d_k}$?
+ To stop the softmax saturating as $d_k$ grows
- To make the attention weights in each row sum to 1
- To save memory by storing smaller numbers in half precision
- To mask future tokens, whose scores would otherwise be too large
E: With unit-variance components, $q \cdot k$ has variance $d_k$. Scaling brings it back to about 1, keeping the softmax in a useful range.

Q: Word embeddings like word2vec are learned how?
+ By giving similar vectors to words that appear in similar contexts
- By one-hot encoding each word, then removing the columns that are rarely used
- By hand-labelling word meanings
- By sorting words alphabetically
E: The distributional hypothesis: a word is characterised by the company it keeps. Predicting context words forces similar words together.

Q: You have 500 labelled medical images and a model pretrained on ImageNet. What's the usual best first step?
+ Fine-tune the pretrained model, starting with its top layers
- Train a large network from scratch, because medical images are so different
- Use the pretrained model as it is, because 500 images are too few to learn from
- Collect 1 million images first
E: Pretrained features transfer well. With little data, train the head first, then optionally unfreeze more layers with a low learning rate.

Q: What is catastrophic forgetting?
+ Fine-tuning on a new task wipes out earlier abilities
- The training loss suddenly becomes NaN, and all progress is lost
- The model forgets the validation set, so its scores drop over time
- Weights are deleted to save memory when a model is fine-tuned
E: Large updates overwrite earlier knowledge. Lower learning rates, freezing layers, parameter-efficient methods and mixing in old data all reduce it.
:::

:::exercise
id: exam-hl-f1
title: Precision, recall and F1
--- prompt
Write `precision_recall_f1(y_true, y_pred)` for binary labels (0 or 1, given as lists or arrays). Return a tuple `(precision, recall, f1)` as floats. Define each one as 0.0 when its denominator is zero.
--- starter
def precision_recall_f1(y_true, y_pred):
    # TODO
    return 0.0, 0.0, 0.0
--- solution
def precision_recall_f1(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(precision), float(recall), float(f1)
--- tests
import math

p, r, f = precision_recall_f1([1, 0, 1, 1, 0, 0], [1, 1, 0, 1, 0, 0])
assert math.isclose(p, 2 / 3) and math.isclose(r, 2 / 3) and math.isclose(f, 2 / 3)
p, r, f = precision_recall_f1([1, 1, 1, 1], [1, 0, 0, 0])
assert math.isclose(p, 1.0) and math.isclose(r, 0.25) and math.isclose(f, 0.4)
assert precision_recall_f1([0, 0, 0], [0, 0, 0]) == (0.0, 0.0, 0.0)
assert precision_recall_f1([1, 0], [0, 0]) == (0.0, 0.0, 0.0)
p, r, f = precision_recall_f1([1, 1], [1, 0])
assert math.isclose(p, 1.0) and math.isclose(r, 0.5) and math.isclose(f, 2 / 3)
p, r, f = precision_recall_f1([1, 0], [1, 1])
assert math.isclose(p, 0.5) and math.isclose(r, 1.0) and math.isclose(f, 2 / 3)
:::

:::exercise
id: exam-hl-kmeans
title: One iteration of k-means
--- prompt
Write `kmeans_step(X, centroids)` for data `X` of shape `(n, d)` and `centroids` of shape `(k, d)`. Assign each point to its nearest centroid (Euclidean distance; ties go to the lower index), then move each centroid to the mean of its points. A centroid with no points stays where it is. Return `(labels, new_centroids)` where `labels` is an integer array of length `n`.
--- starter
import numpy as np


def kmeans_step(X, centroids):
    # TODO
    return np.zeros(len(X), dtype=int), centroids
--- solution
import numpy as np


def kmeans_step(X, centroids):
    d = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = d.argmin(axis=1)
    new = centroids.astype(float).copy()
    for j in range(len(centroids)):
        if np.any(labels == j):
            new[j] = X[labels == j].mean(axis=0)
    return labels, new
--- tests
import numpy as np

X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 12.0]])
labels, c = kmeans_step(X, np.array([[0.0, 0.0], [9.0, 9.0]]))
assert list(labels) == [0, 0, 1, 1]
assert np.allclose(c, [[0.0, 0.5], [10.0, 11.0]])
labels, c = kmeans_step(X, np.array([[0.0, 0.0], [100.0, 100.0], [10.0, 11.0]]))
assert list(labels) == [0, 0, 2, 2]
assert np.allclose(c[1], [100.0, 100.0]), 'an empty cluster keeps its centroid'
labels, c = kmeans_step(np.array([[0.0, 0.0], [6.0, 3.0], [5.0, 1.0], [2.0, 4.0]]), np.array([[3.0, 3.0], [4.0, 0.0]]))
assert list(labels) == [1, 0, 1, 0], 'squared distances: 18 against 16, 9 against 13, 8 against 2, 2 against 20'
assert np.allclose(c, [[4.0, 3.5], [2.5, 0.5]]), 'average each cluster over its points, one mean per feature'
labels, _ = kmeans_step(np.array([[0.0, 0.0]]), np.array([[1.0, 0.0], [-1.0, 0.0]]))
assert list(labels) == [0], 'ties go to the lower index'
:::

:::exercise
id: exam-hl-conv1d
title: A 1-D convolution
--- prompt
Write `conv1d(x, kernel, stride=1)`: slide `kernel` over the 1-D array `x` with no padding and return the array of dot products. As in deep-learning libraries, this is cross-correlation (no kernel flip). The output length is `(len(x) - len(kernel)) // stride + 1`.
--- starter
import numpy as np


def conv1d(x, kernel, stride=1):
    # TODO
    return np.array([])
--- solution
import numpy as np


def conv1d(x, kernel, stride=1):
    x, kernel = np.asarray(x, dtype=float), np.asarray(kernel, dtype=float)
    n = (len(x) - len(kernel)) // stride + 1
    return np.array([x[i * stride : i * stride + len(kernel)] @ kernel for i in range(n)])
--- tests
import numpy as np

assert np.allclose(conv1d([1, 2, 3, 4, 5], [1, 0, -1]), [-2, -2, -2])
assert np.allclose(conv1d([1, 2, 3, 4, 5, 6], [1, 1], stride=2), [3, 7, 11])
assert np.allclose(conv1d([0, 1, 0, 0], [2, 3]), [3, 2, 0])
assert len(conv1d(np.arange(10), [1, 1, 1], stride=3)) == 3
:::
