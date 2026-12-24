term: Accuracy
lesson: classification-metrics
The share of predictions a model gets right. It hides failures on rare classes: a fraud model that never flags fraud is 99.9% accurate when only 0.1% of transactions are fraud.

term: Backpropagation
aka: backprop, reverse-mode differentiation
lesson: backpropagation
The algorithm that computes the gradient of a loss with respect to every parameter by applying the chain rule backwards through the computation, reusing intermediate results so the whole gradient costs only about twice as much as the forward pass.

term: Cross-entropy
aka: log loss, negative log-likelihood
lesson: entropy-cross-entropy
The average number of nats (or bits) needed to encode outcomes drawn from the true distribution $p$ using a code built for the model's distribution $q$: $H(p, q) = -\sum_x p(x) \log q(x)$. Minimising it is the same as maximising likelihood.

term: Gradient descent
lesson: gradient-descent
An optimisation method that repeatedly takes a small step against the gradient, $\theta \leftarrow \theta - \eta \nabla L(\theta)$. The learning rate $\eta$ sets the step size.

term: KV cache
lesson: kv-cache
Stored keys and values of earlier tokens, kept during generation so each new token only computes its own. It turns the per-token cost of attention from quadratic to linear in the context length, at the price of memory.

term: Overfitting
lesson: bias-variance
When a model learns quirks of its training data that don't hold for new data, so training performance is much better than validation performance.

term: Machine learning
lesson: what-is-ml
Programs that learn patterns from examples instead of following hand-written rules. A learning algorithm fits a model to data, and the model then makes predictions or decisions about new cases.

term: Supervised learning
lesson: what-is-ml
Learning from examples paired with the right answers (labels), such as emails marked spam or not spam, in order to predict the answer for new examples.

term: Unsupervised learning
lesson: what-is-ml
Finding structure in data without labels, such as groups of similar customers or a compact representation of images.

term: Reinforcement learning
aka: RL
lesson: mdps-bellman
Learning to act by trial and error: an agent takes actions, receives rewards and adjusts its behaviour to collect more reward over time.

term: Logarithm
aka: log, natural log
lesson: exponents-logs
The inverse of raising to a power: $\log_b x$ is the power you raise $b$ to in order to get $x$. Logs turn products into sums, which is why likelihoods are usually handled as log-likelihoods.

term: Slope
aka: rate of change
lesson: graphs-slopes
How much a line rises for each step to the right. For a curve, the slope at a point is the slope of the line that just touches it there, which is the derivative.

term: Derivative
lesson: derivatives-chain-rule
The rate at which a function's output changes as its input changes: the slope of its graph at a point.

term: Gradient
lesson: derivatives-chain-rule
The vector of partial derivatives of a function with respect to each of its inputs. It points in the direction of steepest increase, so gradient descent steps the opposite way.

term: Chain rule
lesson: derivatives-chain-rule
The derivative of a composition is the product of the derivatives along the way: $(f \circ g)'(x) = f'(g(x))\,g'(x)$. Backpropagation applies it layer by layer.

term: Jacobian
lesson: multivariable-taylor
The matrix of first derivatives of a function with vector inputs and outputs: entry $(i, j)$ is $\partial f_i / \partial x_j$.

term: Hessian
lesson: multivariable-taylor
The matrix of second derivatives of a function. Its eigenvalues describe the curvature: where the gradient is zero, all positive means a local minimum and mixed signs mean a saddle point.

term: Convex function
lesson: convexity-optimization
A function whose graph never rises above the straight line joining any two of its points. Every local minimum of a convex function is a global minimum, which makes it easy to optimise.

term: Saddle point
lesson: convexity-optimization
A point where the gradient is zero but the function curves up in some directions and down in others. High-dimensional losses tend to have far more saddle points than bad local minima.

term: Lagrange multiplier
lesson: constrained-optimization
A variable added for each constraint when optimising under constraints. At the optimum, the objective's gradient is a weighted combination of the constraints' gradients, and the multipliers are the weights.

term: Dot product
aka: inner product
lesson: vectors-dot-products
$x^\top y = \sum_i x_i y_i$, large when two vectors point the same way. Dividing by both lengths gives the cosine similarity.

term: Cosine similarity
lesson: vectors-dot-products
The cosine of the angle between two vectors, $x^\top y / (\lVert x \rVert \lVert y \rVert)$, from −1 (opposite) to 1 (same direction). The usual way to compare embeddings.

term: Matrix multiplication
lesson: matrices-transformations
Combining an $m \times k$ matrix and a $k \times n$ matrix into an $m \times n$ one, each entry a dot product of a row with a column. Most of the computation in neural networks is matrix multiplication.

term: Eigenvector
aka: eigenvalue
lesson: eigen-svd
A vector $v$ that a matrix only stretches, $Av = \lambda v$; the stretch factor $\lambda$ is its eigenvalue.

term: Singular value decomposition
aka: SVD
lesson: eigen-svd
Factoring any matrix as $U\Sigma V^\top$, with orthonormal columns in $U$ and $V$ and non-negative singular values on the diagonal of $\Sigma$. Keeping only the largest singular values gives the best low-rank approximation.

term: Norm
aka: L1 norm, L2 norm
lesson: norms-projections
A measure of a vector's size. The L2 norm is the straight-line length $\sqrt{\sum_i x_i^2}$; the L1 norm adds up the absolute values.

term: Bayes' rule
aka: Bayes' theorem
lesson: probability-basics
$P(A \mid B) = P(B \mid A)\,P(A) / P(B)$: how to update the probability of a hypothesis $A$ after seeing evidence $B$.

term: Random variable
lesson: distributions
A quantity whose value depends on chance, described by its distribution: which values it can take and how likely each is.

term: Normal distribution
aka: Gaussian distribution
lesson: distributions
The bell-shaped distribution set by a mean and a variance. Sums of many small independent effects tend towards it.

term: Expected value
aka: expectation, mean
lesson: distributions
The probability-weighted average of a random variable's values: its long-run average over many repetitions.

term: Variance
aka: standard deviation
lesson: distributions
The expected squared distance of a random variable from its mean. The standard deviation is its square root, in the original units.

term: Maximum likelihood estimation
aka: MLE
lesson: maximum-likelihood
Choosing the parameters that make the observed data most probable. Minimising squared error or cross-entropy are special cases.

term: Entropy
lesson: entropy-cross-entropy
The average surprise of a distribution, $H(p) = -\sum_x p(x)\log p(x)$: how many bits (or nats) its outcomes take to encode, on average.

term: KL divergence
aka: Kullback–Leibler divergence, relative entropy
lesson: entropy-cross-entropy
$D_{KL}(p \parallel q) = \sum_x p(x)\log(p(x)/q(x))$: the extra cost of encoding samples from $p$ with a code built for $q$. Never negative, zero only when the two match, and not symmetric.

term: Covariance matrix
lesson: multivariate-gaussian
The matrix of covariances between every pair of variables, with the variances on its diagonal. It sets the shape and orientation of a multivariate Gaussian.

term: Monte Carlo method
lesson: sampling-monte-carlo
Estimating a quantity by averaging over random samples. The error shrinks like $1/\sqrt{n}$, whatever the dimension.

term: Central limit theorem
aka: CLT
lesson: estimation-uncertainty
The average of many independent variables with finite variance is approximately normally distributed, whatever their own distribution, with a spread that shrinks like $1/\sqrt{n}$.

term: Law of large numbers
lesson: estimation-uncertainty
As a sample grows, its average converges to the true mean of the distribution it came from.

term: Standard error
lesson: estimation-uncertainty
The standard deviation of an estimate across hypothetical repeated samples, such as $\sigma/\sqrt{n}$ for a mean. It says how much the estimate would wobble.

term: Bootstrap
lesson: estimation-uncertainty
Estimating the uncertainty of a statistic by recomputing it on many resamples drawn with replacement from the data, and looking at the spread of the results.

term: Confidence interval
lesson: regression-inference
A range computed from data that, across repeated samples, would contain the true value a stated share of the time, such as 95%.

term: p-value
lesson: hypothesis-testing
The probability, if the null hypothesis were true, of a result at least as extreme as the one observed. It is not the probability that the null hypothesis is true.

term: Type I and type II errors
aka: false positive, false negative
lesson: hypothesis-testing
A type I error rejects a true null hypothesis (a false alarm); a type II error misses a real effect.

term: Statistical power
aka: power
lesson: ab-testing
The probability that an experiment detects an effect of a given size if it really exists. Underpowered tests miss real effects and exaggerate the ones they do find.

term: A/B test
aka: split test, online controlled experiment
lesson: ab-testing
An experiment that randomly assigns users to a control or a variant and compares a metric chosen in advance, so differences can be credited to the change rather than to who saw it.

term: Multiple testing
aka: multiple comparisons, Bonferroni correction
lesson: multiple-testing
Running many significance tests raises the chance of false positives. Corrections such as Bonferroni, Holm and Benjamini–Hochberg control it.

term: False discovery rate
aka: FDR, Benjamini–Hochberg
lesson: multiple-testing
The expected share of false positives among the results you call significant. Controlling it, rather than the chance of any false positive at all, keeps more power when testing many hypotheses.

term: SQL
lesson: sql-for-ml
The language for querying relational databases: selecting, filtering, joining and aggregating tables.

term: Data cleaning
lesson: data-cleaning
Fixing or removing wrong, duplicated, inconsistent and missing values before analysis; often a large part of real data work.

term: Parquet
lesson: data-formats
A columnar file format that stores each column together, compressed, with statistics that let readers skip data they don't need.

term: Git
aka: version control
lesson: engineering-habits
A system that records the history of changes to files, so you can review, undo, branch and merge work.

term: Virtual environment
aka: venv
lesson: command-line-environments
An isolated set of Python packages for one project, so projects with different dependencies don't break each other.

term: Container
aka: Docker
lesson: docker-cloud
A packaged environment holding an application and its dependencies, which runs the same way on any machine with a container runtime and the same type of processor.

term: NumPy broadcasting
aka: broadcasting
lesson: numpy-arrays
NumPy's rule for combining arrays of different shapes by stretching dimensions of size 1, so whole-array operations run without Python loops.

term: DataFrame
lesson: pandas-data
A table with named columns, each of which can hold a different type, as in pandas.

term: Linear regression
lesson: linear-regression
Predicting a number as a weighted sum of features plus a constant, with the weights chosen to minimise squared error.

term: Logistic regression
lesson: logistic-regression
A linear model for classification that passes a weighted sum through the sigmoid to give a probability, trained with cross-entropy loss.

term: Sigmoid
aka: logistic function
lesson: logistic-regression
$\sigma(x) = 1/(1 + e^{-x})$, which squashes any number into the range from 0 to 1.

term: Logit
aka: log-odds
lesson: logistic-regression
The log of the odds, $\log(p/(1 - p))$. More loosely, any raw score that a sigmoid or softmax turns into a probability.

term: Softmax
lesson: loss-functions
Turns a vector of scores into probabilities, $e^{z_i} / \sum_j e^{z_j}$, so larger scores get exponentially more of the probability.

term: Loss function
aka: cost function, objective
lesson: loss-functions
The quantity training minimises, measuring how wrong the predictions are, such as squared error or cross-entropy.

term: Bias–variance trade-off
lesson: bias-variance
Expected test error splits into bias (from too-simple assumptions), variance (from sensitivity to the particular training sample) and noise. More flexible models lower bias but raise variance.

term: Underfitting
lesson: bias-variance
When a model is too simple to capture the pattern, so it does poorly on training and test data alike.

term: Regularisation
aka: regularization
lesson: regularization
Any technique that discourages a model from fitting noise, such as weight penalties, dropout, data augmentation or early stopping.

term: L1 regularisation
aka: lasso
lesson: regularization
Adding the sum of the absolute weights to the loss. It pushes many weights exactly to zero, so it also selects features.

term: L2 regularisation
aka: ridge regression, weight decay
lesson: regularization
Adding the sum of the squared weights to the loss, which shrinks all weights smoothly towards zero and reduces variance.

term: Early stopping
lesson: regularization
Stopping training once validation performance stops improving, which limits overfitting.

term: Data augmentation
lesson: regularization
Making extra training examples by transforming existing ones in ways that don't change the right answer, such as flips, crops and colour changes for photos.

term: k-nearest neighbours
aka: kNN
lesson: knn-naive-bayes
Predicting from the labels of the $k$ training points closest to the query. There's no training step, but every prediction searches the data.

term: Naive Bayes
lesson: knn-naive-bayes
A classifier that applies Bayes' rule assuming the features are independent given the class. Crude, but fast and surprisingly good for text.

term: Decision tree
lesson: decision-trees
A model that predicts by asking a sequence of yes-or-no questions about the features, each chosen to make the resulting groups as pure as possible.

term: Bagging
aka: bootstrap aggregating
lesson: random-forests
Training many models on bootstrap resamples of the data and averaging their predictions, which reduces variance.

term: Random forest
lesson: random-forests
An average of many decision trees, each trained on a bootstrap sample and considering a random subset of the features at each split.

term: Gradient boosting
aka: XGBoost, LightGBM
lesson: gradient-boosting
Building an ensemble of small trees one at a time, each fitted to the remaining errors (the negative gradients of the loss) of the ensemble so far. A strong default for tabular data.

term: Support vector machine
aka: SVM
lesson: svm-kernels
A classifier that finds the boundary with the widest margin between the classes. With a kernel, the boundary can curve.

term: Kernel trick
aka: kernel
lesson: svm-kernels
Replacing inner products $x^\top x'$ with a kernel $k(x, x')$, so a linear method works in a rich feature space without ever computing the features.

term: k-means
lesson: kmeans-gmm
A clustering method that alternates between assigning each point to the nearest of $k$ centres and moving each centre to the mean of its points.

term: Gaussian mixture model
aka: GMM
lesson: kmeans-gmm
Modelling data as a weighted sum of Gaussians, usually fitted with expectation–maximisation: a soft, probabilistic version of k-means.

term: Principal component analysis
aka: PCA
lesson: pca
Finding the orthogonal directions in which the data varies most and projecting onto the first few, to compress or visualise it.

term: t-SNE
aka: UMAP
lesson: tsne-umap-anomalies
Methods that map high-dimensional points into 2D or 3D while keeping neighbours together. Cluster sizes and the distances between clusters in the picture mean little.

term: Anomaly detection
aka: outlier detection
lesson: tsne-umap-anomalies
Finding the cases that don't fit the normal pattern, such as fraud or equipment faults, often without labelled examples of anomalies.

term: Confusion matrix
lesson: classification-metrics
A table counting true positives, false positives, true negatives and false negatives, from which most classification metrics are computed.

term: Precision
lesson: classification-metrics
Of the cases a model flagged as positive, the share that really are positive.

term: Recall
aka: sensitivity, true positive rate
lesson: classification-metrics
Of the truly positive cases, the share the model flagged.

term: F1 score
lesson: classification-metrics
The harmonic mean of precision and recall, $2PR/(P + R)$. It's high only when both are high.

term: ROC curve
lesson: roc-pr-curves
A plot of the true positive rate against the false positive rate as the decision threshold varies.

term: AUC
aka: ROC AUC, area under the curve
lesson: roc-pr-curves
The probability that the model scores a random positive above a random negative; 0.5 is chance. It ignores calibration and can look flattering when positives are rare.

term: Precision–recall curve
aka: PR curve, average precision
lesson: roc-pr-curves
Precision plotted against recall across thresholds. More informative than the ROC curve when positives are rare.

term: Cross-validation
aka: k-fold cross-validation
lesson: cross-validation
Splitting the training data into $k$ folds, training on $k - 1$ of them and validating on the remaining one in turn, then averaging. More reliable than a single validation split.

term: Validation set
lesson: cross-validation
Data held out from training and used to choose models and hyperparameters, kept separate from the final test set.

term: Test set
aka: holdout set
lesson: cross-validation
Data kept aside until the very end to estimate performance on new data. Using it to make decisions makes that estimate optimistic.

term: Data leakage
aka: leakage, target leakage
lesson: data-leakage
Information that won't be available at prediction time, such as future data or the label itself, sneaking into training, so offline results look far better than reality.

term: Calibration
lesson: calibration-imbalance
A model is calibrated when its predicted probabilities match observed frequencies: of all the cases it gives 70%, about 70% turn out positive.

term: Class imbalance
lesson: calibration-imbalance
When one class is far rarer than the others, which makes accuracy misleading and tempts models to ignore the rare class.

term: Baseline
aka: baseline model
lesson: framing-baselines
A simple reference, such as predicting the average, the most common class or last week's value, that a real model must beat to be worth its cost.

term: Exploratory data analysis
aka: EDA
lesson: exploring-data
Looking at distributions, missing values, outliers and relationships before modelling, to catch problems early and form hypotheses.

term: Feature engineering
lesson: feature-engineering
Turning raw data into inputs a model can use well: encodings, ratios, aggregates, date parts and domain-specific signals.

term: One-hot encoding
lesson: embeddings
Representing a category as a vector with a 1 in its own position and 0 everywhere else.

term: Label noise
lesson: training-data
Wrong labels in the training data. Models tolerate a little random noise, but systematic labelling errors teach the wrong lesson.

term: Inter-annotator agreement
aka: Cohen's kappa
lesson: training-data
How often independent labellers agree, beyond what chance would give. Low agreement means the task is ambiguous or the guidelines are unclear.

term: Hyperparameter
lesson: hyperparameter-search
A setting chosen before training rather than learned, such as the learning rate, tree depth or regularisation strength.

term: Random search
aka: grid search
lesson: hyperparameter-search
Trying hyperparameter settings sampled at random instead of on a fixed grid. For the same budget it explores the settings that matter more thoroughly.

term: Generalised linear model
aka: GLM
lesson: glms
A linear predictor, a link function and a response distribution from the exponential family. Linear, logistic and Poisson regression are all GLMs.

term: Link function
lesson: glms
The function connecting a GLM's linear predictor to the mean of the response, such as the logit for probabilities or the log for counts.

term: Poisson regression
lesson: glms
A GLM for counts with a log link, so each feature multiplies the expected count.

term: Linear discriminant analysis
aka: LDA, QDA
lesson: generative-classifiers
A classifier that models each class as a Gaussian with a shared covariance and applies Bayes' rule, giving straight boundaries. QDA gives each class its own covariance, so its boundaries curve.

term: AIC and BIC
aka: Akaike information criterion, Bayesian information criterion
lesson: model-selection-shrinkage
Scores for comparing models that reward likelihood and penalise the number of parameters. BIC's penalty grows with the sample size, so it prefers smaller models.

term: Elastic net
lesson: model-selection-shrinkage
Regression with both L1 and L2 penalties, combining the lasso's sparsity with ridge's stability when features are correlated.

term: Spline
aka: knot
lesson: splines-gams
A curve built from polynomial pieces joined smoothly at points called knots.

term: Generalised additive model
aka: GAM
lesson: splines-gams
A model that adds up a smooth function of each feature: flexible, yet each feature's effect can still be plotted and read.

term: Censoring
lesson: survival-analysis
Knowing only that an event hadn't happened by some time, for example because follow-up ended. Survival methods use these cases instead of discarding them.

term: Kaplan–Meier estimator
lesson: survival-analysis
A step-function estimate of the chance of surviving past each time, multiplying together the share who survive each observed event time.

term: Cox proportional hazards model
aka: hazard ratio
lesson: survival-analysis
A survival model in which each feature multiplies the instantaneous event rate by a constant factor, its hazard ratio, at every time.

term: Missing at random
aka: MAR, MCAR, MNAR
lesson: missing-data
Missingness that observed variables can explain. Missing completely at random (MCAR) depends on nothing; missing not at random (MNAR) depends on the missing value itself, the hardest case.

term: Multiple imputation
lesson: missing-data
Filling in missing values several times with plausible draws, analysing each completed dataset and pooling the results, so the uncertainty caused by missingness isn't lost.

term: Perceptron
lesson: perceptron-mlp
The simplest artificial neuron: a weighted sum followed by a threshold. On its own it can only separate classes with a straight line.

term: Multilayer perceptron
aka: MLP, feed-forward network
lesson: perceptron-mlp
Layers of neurons with nonlinear activations between them. With enough units it can approximate almost any function.

term: Epoch
lesson: perceptron-mlp
One full pass through the training data.

term: Activation function
aka: nonlinearity, ReLU, GELU
lesson: activations-initialization
The nonlinear function applied to each neuron's weighted sum, such as ReLU, $\max(0, x)$. Without it, a stack of layers collapses into a single linear map.

term: Vanishing gradients
aka: exploding gradients
lesson: activations-initialization
Gradients shrinking (or growing) exponentially as they're multiplied back through many layers, so early layers barely learn (or training blows up). Good initialisation, normalisation and residual connections largely fix it.

term: Weight initialisation
aka: Xavier initialisation, He initialisation
lesson: activations-initialization
Choosing the scale of the starting weights so activations and gradients neither explode nor vanish as they pass through the layers.

term: Learning rate
lesson: optimizers
The step size of gradient-based training. Too large and training diverges; too small and it crawls.

term: Stochastic gradient descent
aka: SGD, mini-batch
lesson: optimizers
Gradient descent using the gradient of a small random batch instead of the whole dataset: noisy, but far cheaper per step.

term: Momentum
lesson: optimizers
Stepping along a running average of past gradients instead of the latest one, which smooths out noise and speeds progress along consistent directions.

term: Adam
aka: AdamW
lesson: optimizers
An optimiser that keeps running averages of each parameter's gradient and squared gradient, and steps by the first divided by the square root of the second, so every parameter gets its own step size. AdamW applies weight decay separately from those steps.

term: Batch normalisation
aka: batch norm
lesson: training-tricks
Normalising each feature by its mean and variance across the batch, then rescaling with learned parameters; running averages replace the batch statistics at inference.

term: Layer normalisation
aka: layer norm, RMSNorm
lesson: training-tricks
Normalising each example's activations across its features rather than across the batch. Standard in transformers because it doesn't depend on the batch.

term: Dropout
lesson: training-tricks
Randomly zeroing a share of the activations during training so units can't rely on each other: a regulariser that's switched off at inference.

term: Residual connection
aka: skip connection
lesson: training-tricks
Adding a block's input to its output, $y = x + f(x)$, so the block only has to learn a correction. It keeps gradients flowing through very deep networks.

term: Gradient clipping
lesson: training-tricks
Scaling the gradient down whenever its norm exceeds a threshold, so an occasional huge gradient can't wreck training.

term: Convolution
lesson: cnns
Sliding a small learned filter across an input and taking a weighted sum at each position. The same weights are used everywhere, so a pattern is detected wherever it appears.

term: Pooling
aka: max pooling
lesson: cnns
Shrinking a feature map by taking the maximum or the average over small windows.

term: Recurrent neural network
aka: RNN
lesson: rnns-sequences
A network that reads a sequence one step at a time, updating a hidden state that carries information forward.

term: LSTM
aka: long short-term memory, GRU
lesson: rnns-sequences
A recurrent network with gates that control what its memory cell keeps, adds and outputs, so it can carry information across long sequences.

term: Embedding
aka: word vector
lesson: embeddings
A learned vector standing for a discrete item such as a word, product or user, placed so that similar items end up close together.

term: Attention
lesson: attention-intro
A way for each position in a sequence to build its output as a weighted average of other positions' values, weighting them by how well its query matches their keys.

term: Causal mask
aka: causal attention
lesson: attention-intro
A mask that stops each position attending to later ones, so a language model can't peek at the tokens it's learning to predict.

term: Transfer learning
lesson: transfer-learning
Reusing a model trained on one task as the starting point for another, so the new task needs far less data.

term: Fine-tuning
lesson: transfer-learning
Continuing to train a pretrained model on a smaller, task-specific dataset, usually with a low learning rate.

term: Catastrophic forgetting
lesson: transfer-learning
A model losing what it learned earlier when trained on something new, such as general abilities eroding during narrow fine-tuning. Low learning rates, parameter-efficient methods and mixing in old data limit it.

term: Tensor
lesson: tensors-autograd
A multi-dimensional array of numbers, such as a batch of images with shape (batch, channels, height, width).

term: Automatic differentiation
aka: autograd, autodiff
lesson: tensors-autograd
Recording the operations of a computation and applying the chain rule backwards through them, so you never have to derive gradients by hand.

term: Training loop
lesson: modules-training-loop
The cycle at the heart of training: take a batch, run the forward pass, compute the loss, backpropagate and update the weights, then repeat.

term: GPU
aka: graphics processing unit
lesson: gpu-fundamentals
A processor with thousands of simple cores that apply the same instruction to many numbers at once, ideal for the matrix multiplications of deep learning.

term: Mixed precision
lesson: memory-mixed-precision
Training with 16-bit (or 8-bit) numbers for most of the computation while keeping sensitive values, such as the master copy of the weights, in 32-bit.

term: bfloat16
aka: bf16, fp16
lesson: memory-mixed-precision
A 16-bit number format with the same exponent range as 32-bit floats but less precision, so it rarely overflows; fp16 has more precision but a much smaller range.

term: Data parallelism
lesson: distributed-training
Running copies of the model on different batches across devices and averaging their gradients at every step.

term: Pipeline parallelism
lesson: distributed-training
Splitting a model's layers into stages on different devices and streaming micro-batches through them. The idle time at the start and end is the pipeline bubble.

term: Tensor parallelism
lesson: distributed-training
Splitting individual weight matrices across devices, which compute partial results and combine them with collective communication.

term: FLOPs
aka: floating-point operations
lesson: training-cost
A count of arithmetic operations, used to measure compute. Training a model with $N$ parameters on $D$ tokens takes about $6ND$ FLOPs.

term: Data labelling
aka: annotation
lesson: data-pipelines-quality
Attaching the right answers to examples, by people or models. Quality depends on clear guidelines, trained labellers and checks such as agreement between labellers.

term: Feature store
lesson: feature-stores
A system that computes, stores and serves features, so training and production use the same definitions and the values that were known at each point in time.

term: Training–serving skew
lesson: feature-stores
Differences between how features are computed in training and in production, which quietly degrade a deployed model.

term: Point-in-time correctness
aka: point-in-time join
lesson: feature-stores
Building each training example only from feature values that were available at that moment, so no future information leaks into training.

term: Vector search
aka: vector database
lesson: vector-search
Storing embeddings and finding those closest to a query embedding; vector databases add indexing, filtering and updates on top.

term: Approximate nearest neighbour search
aka: ANN, HNSW, IVF
lesson: vector-search
Finding vectors close to a query without comparing it with every stored vector, using indexes such as HNSW graphs or IVF clusters. It trades a little recall for a lot of speed.

term: Latency
aka: throughput
lesson: latency-throughput-batching
Latency is how long one request takes; throughput is how many requests (or tokens) a system completes per second. Batching raises throughput at some cost in latency.

term: Time to first token
aka: TTFT, prefill
lesson: latency-throughput-batching
How long a user waits before the first generated token appears, dominated by processing the prompt (the prefill).

term: Paged KV cache
aka: PagedAttention
lesson: kv-cache
Storing the KV cache in fixed-size blocks allocated on demand, like pages of virtual memory, so little memory is wasted and requests can share common prefixes.

term: Continuous batching
lesson: fast-decoding
Adding new requests to the running batch as soon as others finish, instead of waiting for a whole batch to complete, so the GPU stays busy.

term: Speculative decoding
lesson: fast-decoding
A small draft model proposes several tokens and the large model checks them all in one pass, keeping those it agrees with: faster generation with the same output distribution.

term: Quantisation
aka: quantization, int8, int4
lesson: quantization-distillation
Storing weights (and sometimes activations) in fewer bits, such as 8 or 4, to save memory and speed up inference at a small cost in accuracy.

term: Prompt engineering
aka: prompting
lesson: prompting-structured-output
Writing instructions, context and examples so a model does what you want: be specific, show the format, and test every change on an evaluation set.

term: Few-shot prompting
aka: in-context learning
lesson: prompting-structured-output
Putting a few worked examples in the prompt so the model picks up the task and the format without any training.

term: Structured output
aka: JSON mode, constrained decoding
lesson: prompting-structured-output
Making a model's output follow a schema, such as JSON, with instructions, validation and retries, or by constraining decoding so only valid tokens can be produced.

term: Retrieval-augmented generation
aka: RAG
lesson: rag
Retrieving relevant documents and putting them in the model's context, so it answers from them, with citations, instead of from memory alone.

term: Hybrid search
lesson: rag
Combining lexical search, such as BM25, with dense embedding search, to catch both exact terms and paraphrases.

term: Chunking
lesson: advanced-rag
Splitting documents into passages for retrieval: small enough to be specific, large enough to make sense on their own, often with some overlap and the headings attached.

term: Re-ranking
aka: cross-encoder, reranker
lesson: advanced-rag
Rescoring the top results of a fast retriever with a slower, more accurate model that reads the query and each document together.

term: Tool calling
aka: function calling, tool use
lesson: tool-use-agents
A model emitting a structured request to run a function, such as a search or a database query, whose result is then added to its context.

term: Golden dataset
aka: eval set
lesson: llm-evals
A curated, versioned set of realistic inputs with expected outputs or properties, used to test every change to an LLM system.

term: LLM-as-a-judge
aka: LLM judge
lesson: llm-evals
Using a language model to grade outputs against criteria. It scales, but it has biases (position, length, self-preference) and must be checked against human labels.

term: Canary deployment
aka: canary release
lesson: deploying-models
Sending a small share of traffic to a new model first, watching its metrics, and widening the rollout only if all is well.

term: Shadow deployment
aka: shadow mode
lesson: deploying-models
Running a new model on live traffic without using its outputs, to compare it with the current model safely.

term: Data drift
aka: covariate shift
lesson: monitoring-drift
A change in the distribution of a model's inputs after deployment.

term: Concept drift
lesson: monitoring-drift
A change in the relationship between the inputs and the target, so the same inputs now call for different predictions.

term: Population stability index
aka: PSI
lesson: monitoring-drift
A score comparing a feature's current distribution with a reference one across bins. A common rule of thumb treats values above about 0.25 as a major shift.

term: CI/CD for ML
lesson: ml-cicd
Automatically testing and deploying changes to code, data and models, with checks that block a release when quality regresses.

term: Model registry
lesson: ml-platform
A catalogue of trained models with their versions, metrics, training data and approval status, from which deployments are made.

term: ML platform
lesson: ml-platform
Shared infrastructure for data, training, deployment and monitoring, so that each team doesn't rebuild it.

term: Batch prediction
aka: online prediction
lesson: batch-vs-online
Computing predictions in bulk on a schedule and storing them, as opposed to online prediction, which computes each one when it's requested.

term: Behavioural testing
aka: invariance test
lesson: testing-ml
Testing a model on targeted cases, such as outputs that shouldn't change when a name changes, rather than only measuring its average metrics.

term: Continual learning
lesson: continual-learning
Updating a model regularly as new data arrives, while keeping what it learned before.

term: Proxy metric
lesson: objectives-requirements
A measurable stand-in for the real goal, such as clicks for satisfaction. Models optimise proxies, so check that gains in the proxy really move the goal.

term: ML system design
lesson: ml-design-framework
Designing a whole ML product: framing the problem, data, features, model, evaluation, serving and monitoring, and the trade-offs between them.

term: Foundation model
lesson: foundation-models-builders
A large model pretrained on broad data that can be adapted to many tasks by prompting or fine-tuning.

term: Large language model
aka: LLM
lesson: foundation-models-builders
A transformer trained on vast amounts of text to predict the next token, which can then follow instructions, answer questions and write code.

term: Prompt injection
lesson: prompt-security
Instructions hidden in content a model reads, such as a web page, email or document, that try to override its real instructions.

term: Jailbreak
lesson: prompt-security
A prompt crafted to get a model to ignore its safety training and produce content it would normally refuse.

term: Guardrails
lesson: ai-app-architecture
Checks around a model, on its inputs and outputs, that block or repair unsafe, off-topic or malformed content.

term: Semantic cache
lesson: ai-app-architecture
Reusing a stored response when a new request is close in meaning to an earlier one. A loose threshold returns wrong answers to subtly different questions.

term: Model routing
lesson: ai-app-architecture
Sending each request to the most suitable model, such as a cheap model for easy requests and a strong one for hard ones.

term: Agent
aka: AI agent, agent loop
lesson: agent-loop
A system in which a model repeatedly chooses an action, such as a tool call, observes the result and decides what to do next, until the task is done.

term: Model Context Protocol
aka: MCP
lesson: tool-calling-mcp
An open protocol that connects models to tools and data sources through a standard interface.

term: Context engineering
lesson: context-engineering
Choosing and arranging what goes into a model's context at each step: instructions, retrieved data, tool results, memory and examples.

term: Multi-agent system
lesson: planning-multi-agent
Several model instances with different roles or subtasks working together, such as an orchestrator handing pieces of work to specialised workers.

term: Sandbox
lesson: sandboxes-durability
An isolated environment that limits what code or an agent can touch: files, network and credentials.

term: pass@k and pass^k
lesson: evaluating-agents
pass@k counts a task as solved if any of $k$ attempts succeeds; pass^k only if all $k$ do, which measures the reliability users actually experience.

term: LoRA
aka: low-rank adaptation
lesson: finetuning-memory-peft
Fine-tuning by learning small low-rank update matrices while the pretrained weights stay frozen. The updates can be merged into the weights or swapped per task.

term: Parameter-efficient fine-tuning
aka: PEFT, QLoRA
lesson: finetuning-memory-peft
Adapting a model by training only a small number of added or selected parameters, such as LoRA adapters; QLoRA does this on a base model quantised to 4 bits.

term: Data curation
lesson: data-curation
Selecting, cleaning, deduplicating and balancing training examples. For fine-tuning, a few thousand excellent examples often beat a large noisy set.

term: Synthetic data
lesson: synthetic-data-distillation
Training data generated by models or programs rather than collected. Useful when real data is scarce, but it inherits the generator's mistakes and blind spots.

term: Knowledge distillation
aka: distillation
lesson: synthetic-data-distillation
Training a smaller student model to imitate a larger teacher's outputs, keeping much of its quality at a fraction of the cost.

term: Model merging
lesson: model-merging
Combining the weights of several fine-tuned versions of one base model, for example by averaging, into a single model with several skills, without further training.

term: Fairness metrics
aka: demographic parity, equalised odds, equal opportunity
lesson: fairness
Measures of how a model's decisions or errors differ between groups: selection rates (demographic parity), true positive rates (equal opportunity), or both kinds of error rate (equalised odds).

term: Differential privacy
aka: DP
lesson: privacy
A guarantee that changing any one person's data changes the probability of any output by at most a factor of $e^\varepsilon$, achieved by adding carefully calibrated noise.

term: Federated learning
lesson: privacy
Training a shared model across devices or organisations that keep their data local and send only model updates.

term: Membership inference
lesson: ml-security
An attack that guesses whether a particular record was in a model's training data, usually from the model's unusually confident behaviour on that record.

term: Data poisoning
aka: backdoor attack
lesson: ml-security
Tampering with training data so a model learns behaviour chosen by the attacker, such as misclassifying any input that carries a trigger.

term: Model extraction
aka: model stealing
lesson: ml-security
Copying a model's behaviour by querying it many times and training a substitute on its answers.

term: Model card
lesson: governance
A short document shipped with a model describing its intended uses, training data, evaluation results across groups and known limitations.

term: Human oversight
aka: human in the loop
lesson: governance
Designing a system so people can review, correct or override its decisions where errors are costly.

term: Receptive field
lesson: cnn-architectures
The region of the input that can influence a given unit's output. It grows with depth, kernel size, stride and dilation.

term: Depthwise separable convolution
lesson: cnn-architectures
A convolution split into a per-channel spatial filter and a 1×1 convolution that mixes the channels; several times cheaper than a full convolution.

term: Object detection
lesson: object-detection
Finding the objects in an image and giving each a bounding box and a class label.

term: Intersection over union
aka: IoU
lesson: object-detection
The area where two boxes or masks overlap divided by the area they cover together: the standard measure of how well a prediction is placed.

term: Non-maximum suppression
aka: NMS
lesson: object-detection
Removing duplicate detections: keep the highest-scoring box, drop others of the same class that overlap it heavily, and repeat.

term: Mean average precision
aka: mAP
lesson: object-detection
The standard detection metric: the area under each class's precision–recall curve, averaged over the classes and often over several IoU thresholds.

term: Focal loss
lesson: object-detection
Cross-entropy scaled down for examples the model already gets right, so training concentrates on the hard, rare ones.

term: Semantic segmentation
aka: instance segmentation
lesson: segmentation
Labelling every pixel with a class. Instance segmentation also separates individual objects of the same class.

term: U-Net
lesson: segmentation
An encoder–decoder network with skip connections between layers of matching resolution; the standard architecture for segmentation, especially in medicine.

term: Dice coefficient
aka: Dice loss
lesson: segmentation
Twice the overlap of a predicted and a true mask divided by their total size. Used as a loss when objects are small and pixel accuracy would be dominated by the background.

term: Vision transformer
aka: ViT
lesson: vision-transformers
A transformer applied to an image cut into patches, with each patch becoming one token.

term: Self-supervised learning
lesson: self-supervised-vision
Learning from unlabelled data by solving tasks built from the data itself, such as predicting hidden parts or matching two augmented views.

term: Contrastive learning
aka: InfoNCE
lesson: self-supervised-vision
Learning representations by pulling together views of the same example and pushing apart different examples.

term: Masked autoencoder
aka: MAE
lesson: self-supervised-vision
A self-supervised method that hides most of an image's patches and trains a model to reconstruct them.

term: CLIP
lesson: clip
An image encoder and a text encoder trained together so matching images and captions get similar embeddings, which enables zero-shot classification and image search.

term: Zero-shot learning
aka: zero-shot
lesson: clip
Doing a task without any task-specific training examples, for instance classifying images by comparing them with text descriptions of each class.

term: Vision–language model
aka: VLM, multimodal model
lesson: vision-language-models
A model that takes images and text and generates text, usually an image encoder connected to a language model through a small projector.

term: Text-to-image generation
lesson: image-video-generation
Generating images from a text prompt, usually with a diffusion or flow model guided by a text encoder.

term: TF-IDF
lesson: classic-nlp
Weighting a word by how often it appears in a document and how rare it is across all the documents.

term: BM25
lesson: classic-nlp
A lexical ranking function that improves on TF-IDF with term-frequency saturation and document-length normalisation; still a strong search baseline.

term: Named-entity recognition
aka: NER, BIO tagging
lesson: classic-nlp
Finding the spans of text that name people, organisations, places and the like, usually by tagging each token as the beginning, inside or outside of an entity.

term: Beam search
lesson: seq2seq-beam
Decoding that keeps the $k$ most probable partial sequences at each step instead of only the single best one.

term: Sequence-to-sequence model
aka: seq2seq, encoder–decoder
lesson: seq2seq-beam
A model that encodes an input sequence and then generates an output sequence from it, as in translation.

term: BERT
lesson: encoder-models
An encoder-only transformer pretrained by predicting masked words from both sides; widely fine-tuned for classification and retrieval.

term: Sentence embedding
lesson: sentence-embeddings
One vector capturing a sentence's meaning, used for semantic search, clustering and deduplication.

term: Word error rate
aka: WER
lesson: speech
The speech recognition metric: the substitutions, deletions and insertions needed to turn the transcript into the reference, divided by the number of reference words.

term: Log-mel spectrogram
aka: spectrogram
lesson: speech
A picture of how a sound's energy is spread across pitch bands over time, on a log scale; the usual input to speech models.

term: CTC
aka: connectionist temporal classification
lesson: speech
A loss for sequence tasks whose alignment is unknown, such as speech, that adds up the probability of every way the output text could line up with the audio frames.

term: Collaborative filtering
lesson: collaborative-filtering
Recommending from patterns in many users' behaviour, without needing to understand the items themselves.

term: Matrix factorisation
aka: matrix factorization
lesson: collaborative-filtering
Representing users and items as vectors whose dot products approximate the observed interactions.

term: Cold start
lesson: collaborative-filtering
The problem of recommending for new users, or new items, that have no interaction history yet.

term: Two-tower model
aka: dual encoder
lesson: two-tower-retrieval
Separate networks embed users (or queries) and items, so the item embeddings can be computed in advance and retrieved by nearest-neighbour search.

term: Click-through rate
aka: CTR
lesson: ranking
The share of impressions that get clicked; ranking models often predict it.

term: Feature cross
lesson: ranking
A feature made by combining others, such as country × device, which lets simple models capture interactions.

term: NDCG
aka: normalised discounted cumulative gain
lesson: recsys-evaluation
A ranking metric that rewards relevant items more the higher they appear, divided by the score of the ideal ordering.

term: Position bias
lesson: search-ranking
People click higher-ranked results more regardless of relevance, so raw clicks overstate the quality of whatever was shown first.

term: Inverse propensity scoring
aka: IPS, off-policy evaluation
lesson: feedback-loops
Estimating how a new policy would perform from an old policy's logs, by reweighting each logged outcome by how much more or less likely the new policy is to take the logged action.

term: Stationarity
lesson: time-series-basics
A time series is stationary when its statistical properties, such as its mean, variance and autocorrelation, don't change over time.

term: Autocorrelation
aka: ACF
lesson: time-series-basics
The correlation of a series with a lagged copy of itself, at each lag.

term: ARIMA
lesson: classical-forecasting
A classical forecasting model combining autoregression on past values, differencing to remove trends, and moving averages of past errors.

term: Exponential smoothing
aka: Holt–Winters
lesson: classical-forecasting
Forecasting with weighted averages whose weights decay exponentially into the past, optionally with trend and seasonal parts.

term: Quantile loss
aka: pinball loss
lesson: ml-forecasting
A loss that is minimised by a chosen quantile of the target, used to train forecasts that come with intervals.

term: Backtesting
aka: rolling-origin evaluation
lesson: backtesting
Evaluating a forecasting method by repeatedly training on the past and forecasting the following period, just as it would be used.

term: MASE
aka: mean absolute scaled error
lesson: backtesting
Forecast error divided by the error of a naive forecast on the training data; values below 1 beat the naive method.

term: Forecast reconciliation
aka: hierarchical forecasting
lesson: backtesting
Adjusting forecasts made at different levels, such as store, region and total, so they add up consistently.

term: Graph neural network
aka: GNN
lesson: message-passing
A network for graph-structured data that repeatedly passes and aggregates messages between neighbouring nodes.

term: Message passing
lesson: message-passing
Each node updates its representation by aggregating information from its neighbours; $k$ rounds reach $k$ hops away.

term: Over-smoothing
lesson: message-passing
Node representations becoming almost identical as a GNN gets deeper, losing what distinguished them.

term: Graph attention network
aka: GAT
lesson: gat-graphsage
A GNN that learns, with attention, how much each neighbour should count.

term: GraphSAGE
lesson: gat-graphsage
A GNN that samples a fixed number of neighbours per node and learns how to aggregate them, so it scales to large graphs and works on nodes unseen in training.

term: Knowledge graph
lesson: knowledge-graphs
A graph of entities joined by typed relations, stored as (head, relation, tail) triples.

term: TransE
lesson: knowledge-graphs
A knowledge-graph embedding in which each relation is a translation, so that $h + r \approx t$ for true triples.

term: PageRank
lesson: graph-ml-basics
A score of node importance: the long-run share of time a random walker spends at each node, with occasional random jumps.

term: Potential outcomes
aka: Rubin causal model
lesson: potential-outcomes
A causal effect is the difference between what would happen to a unit with treatment and without it; only one of the two is ever observed.

term: Average treatment effect
aka: ATE, ATT
lesson: potential-outcomes
The average difference between outcomes with and without treatment, over everyone (ATE) or over those actually treated (ATT).

term: Confounder
aka: confounding
lesson: dags-confounding
A variable that affects both a treatment and an outcome, creating an association between them that isn't causal.

term: Causal graph
aka: DAG, directed acyclic graph
lesson: dags-confounding
A diagram of arrows showing which variables cause which, with no cycles, used to decide which variables to adjust for.

term: Collider
aka: collider bias
lesson: dags-confounding
A variable caused by two others. Conditioning on it creates a spurious association between them, for example when a study only includes people selected on an outcome.

term: d-separation
lesson: dags-confounding
A graphical test of whether two sets of variables are independent given a third, by checking whether every path between them is blocked.

term: Propensity score
lesson: observational-methods
The probability of receiving treatment given observed features, used for matching or weighting so that treated and untreated groups become comparable.

term: Inverse probability weighting
aka: IPW
lesson: observational-methods
Weighting each unit by the inverse of its probability of getting the treatment it actually got, creating a pseudo-population in which treatment is unrelated to the measured confounders.

term: Difference-in-differences
aka: DiD
lesson: quasi-experiments
Estimating an effect by comparing how a treated group changed with how an untreated group changed over the same period.

term: Instrumental variable
aka: IV
lesson: quasi-experiments
A variable that shifts treatment but affects the outcome only through treatment, used to estimate effects despite unmeasured confounding.

term: Regression discontinuity
aka: RDD
lesson: quasi-experiments
Estimating an effect by comparing units just above and just below a threshold that decides who is treated.

term: Synthetic control
lesson: quasi-experiments
Estimating the effect on one treated unit, such as a region, by comparing it with a weighted blend of untreated units that tracked it before the intervention.

term: CUPED
lesson: experiments-deeper
Reducing the variance of an A/B test metric by adjusting each user's value for a pre-experiment covariate, usually the same metric measured before the test.

term: Sample ratio mismatch
aka: SRM
lesson: experiments-deeper
When the split of users between variants differs from the planned split by more than chance allows: a sign that assignment or logging is broken and the results can't be trusted.

term: Uplift modelling
aka: CATE, heterogeneous treatment effects
lesson: causal-ml
Predicting how much each individual's outcome would change with treatment, to target the people it helps most.

term: Double machine learning
aka: DML, double ML
lesson: causal-ml
Estimating a treatment effect by using flexible models to predict both the outcome and the treatment from the confounders, then regressing what's left of one on what's left of the other.

term: Tail latency
aka: p99
lesson: reliability-scalability
The response time of the slowest requests, such as the 99th percentile. With fan-out, a few slow servers make many requests slow.

term: Little's law
lesson: memory-hierarchy
Items in a system equal the arrival rate times the time each spends there, $L = \lambda W$. For GPUs it says how many bytes must be in flight to use the full memory bandwidth.

term: Event sourcing
lesson: data-models
Storing every change as an immutable event and deriving the current state from that log, so history can be replayed and new views built from it.

term: LSM tree
aka: log-structured merge tree
lesson: storage-engines
A storage engine that buffers writes in memory, flushes them as sorted files and merges those files in the background: fast writes, while a read may check several files.

term: B-tree
lesson: storage-engines
A balanced tree of fixed-size pages, updated in place: the classic index structure of relational databases, with fast reads.

term: Bloom filter
lesson: storage-engines
A compact bit array that answers "definitely not in the set" or "possibly in the set", never giving a false negative.

term: Schema evolution
lesson: encoding-evolution
Changing a data format's schema over time so that old and new code can still read each other's data.

term: Replication
lesson: replication
Keeping copies of the same data on several machines, for fault tolerance and extra read capacity.

term: Quorum
lesson: replication
Requiring enough replicas to acknowledge writes ($w$) and reads ($r$) that the two always overlap, which holds when $w + r > n$.

term: Sharding
aka: partitioning
lesson: sharding
Splitting data across machines by key, so each machine stores and serves only part of it.

term: Consistent hashing
lesson: sharding
Assigning keys to nodes on a hash ring, so adding or removing a node moves only a small share of the keys.

term: Isolation level
aka: serialisable, snapshot isolation
lesson: transactions
How strictly a database keeps concurrent transactions from seeing each other's partial work, from read committed up to serialisable.

term: Consensus
aka: Raft, Paxos
lesson: distributed-consensus
Getting machines to agree on a value or an order of operations despite failures; Raft and Paxos are the standard algorithms.

term: Linearisability
aka: linearizability
lesson: distributed-consensus
A guarantee that every operation appears to take effect at a single instant between its start and its end, so a replicated system behaves like a single copy.

term: MapReduce
lesson: batch-processing
A batch-processing model: map over records in parallel, group the outputs by key, then reduce each group.

term: Change data capture
aka: CDC
lesson: streams-cdc
Turning a database's changes into a stream of events that other systems can consume.

term: Watermark
lesson: stream-processing
A stream processor's estimate that no events older than a given time are still to come, used to decide when an event-time window can be closed.

term: Exactly-once processing
lesson: stream-processing
Making each event affect the results exactly once despite retries, using checkpoints, deduplication and idempotent or transactional writes.

term: Computational graph
lesson: computational-graphs
A computation represented as operations (nodes) connected by the tensors flowing between them, which frameworks use to differentiate, optimise and run it.

term: Tracing
aka: graph capture, torch.compile
lesson: eager-graph
Running a program once while recording the operations it performs, to get a graph that can be optimised and compiled.

term: Kernel fusion
lesson: compilers-fusion
Merging several operations into one GPU kernel so intermediate results stay on chip instead of travelling through slow memory.

term: Activation checkpointing
aka: gradient checkpointing, rematerialisation
lesson: memory-planning
Keeping only some activations during the forward pass and recomputing the rest during backward, trading extra compute for much less memory.

term: CUDA
lesson: cuda-model
NVIDIA's platform for programming GPUs: kernels run as grids of thread blocks, and threads execute in groups of 32 called warps.

term: Warp
lesson: cuda-model
A group of 32 GPU threads that execute the same instruction together. When they take different branches, the branches run one after another.

term: Shared memory
lesson: memory-hierarchy
Fast on-chip memory shared by the threads of a block, used to stage tiles of data so they can be reused.

term: Memory coalescing
lesson: memory-hierarchy
Combining the memory reads of a warp's threads into a few wide transactions, which happens when they access consecutive addresses.

term: Arithmetic intensity
aka: roofline model
lesson: gpu-profiling
FLOPs performed per byte moved to or from memory. The roofline model compares it with the hardware's ratio of compute to bandwidth to tell whether a kernel is memory-bound or compute-bound.

term: Model FLOPs utilisation
aka: MFU
lesson: gpu-profiling
The share of the hardware's peak FLOP rate that a training run spends on the model's useful computation; often 30 to 50% in large runs.

term: Tiling
aka: blocking
lesson: tiled-matmul
Splitting a computation into blocks that fit in fast memory, so each value loaded is reused many times.

term: FlashAttention
lesson: flash-attention
An exact attention algorithm that works through tiles with an online softmax and never writes the full score matrix to GPU memory.

term: Online softmax
lesson: flash-attention
Computing a softmax in one pass by keeping a running maximum and a running sum, rescaling the sum whenever the maximum changes.

term: Pruning
lesson: pruning-sparsity
Removing the weights, neurons or attention heads that matter least, to make a model smaller or faster.

term: Lottery ticket hypothesis
lesson: pruning-sparsity
The claim that large networks contain small subnetworks that, trained from their original initial weights, can match the full network's accuracy.

term: 2:4 sparsity
aka: structured sparsity
lesson: pruning-sparsity
A pattern with at most 2 non-zero weights in every 4 consecutive ones, which recent NVIDIA GPUs can multiply up to twice as fast.

term: Low-rank factorisation
lesson: low-rank-distillation
Replacing a large weight matrix with the product of two thin ones, which cuts parameters and compute when the matrix is close to low rank.

term: Post-training quantisation
aka: PTQ, quantisation-aware training, QAT
lesson: quantization-deep
Quantising a trained model using a little calibration data, without retraining. Quantisation-aware training instead simulates low precision during training, which holds up better at very low bit widths.

term: TinyML
lesson: tinyml-edge
Running ML on microcontrollers and similar devices with kilobytes to megabytes of memory and milliwatts of power.

term: Green AI
aka: carbon footprint
lesson: data-efficiency-green
Treating energy use and emissions as costs worth reporting and reducing, alongside accuracy.

term: All-reduce
lesson: collectives
A collective operation that sums (or averages) a tensor across devices and leaves the result on every device; used to average gradients.

term: ZeRO
aka: FSDP, fully sharded data parallel
lesson: sharded-training
Sharding optimiser states, gradients and parameters across data-parallel devices and gathering them only when needed, so models too big for one device can be trained.

term: Checkpoint
aka: training checkpoint
lesson: fault-tolerance
A saved copy of the model and optimiser state, so a long training run can resume after a failure instead of starting over.

term: Interconnect
aka: NVLink, InfiniBand
lesson: cluster-hardware
The links between accelerators: fast links such as NVLink inside a server, and network fabrics such as InfiniBand between servers. Their bandwidth limits how training can be split up.

term: Transformer
lesson: transformer-architecture
A network built from attention and feed-forward blocks joined by residual connections and normalisation; the architecture behind modern language models.

term: Self-attention
lesson: transformer-architecture
Attention in which the queries, keys and values all come from the same sequence, so every position can draw on every other.

term: Multi-head attention
lesson: transformer-architecture
Several attention operations running in parallel on smaller projections, so different heads can track different relationships.

term: Tokenizer
aka: tokenisation, tokenization
lesson: tokens-positions
The component that splits text into tokens from a fixed vocabulary and maps them to ids.

term: Byte-pair encoding
aka: BPE
lesson: tokens-positions
Building a subword vocabulary by repeatedly merging the most frequent adjacent pair of symbols in a training corpus.

term: Positional encoding
aka: position embedding
lesson: tokens-positions
Information about token order added to a transformer, since attention on its own ignores order.

term: RoPE
aka: rotary position embedding
lesson: tokens-positions
Encoding positions by rotating query and key vectors through angles proportional to their positions, so attention scores depend on relative distance.

term: Scaling laws
lesson: scaling-laws
Empirical power laws relating a model's loss to its number of parameters, its training data and its compute, used to plan training runs.

term: Compute-optimal training
aka: Chinchilla scaling
lesson: scaling-laws
Splitting a fixed compute budget between model size and training tokens to reach the lowest loss: roughly 20 tokens per parameter.

term: Grouped-query attention
aka: GQA, multi-query attention
lesson: efficient-architectures
Sharing each key and value head across a group of query heads, which shrinks the KV cache and speeds up generation.

term: Sliding-window attention
aka: local attention
lesson: efficient-architectures
Letting each token attend only to a fixed number of recent tokens, which makes the cost of attention linear in sequence length.

term: Pretraining
lesson: pretraining-data
Training a model on a large, general dataset with a self-supervised objective, such as predicting the next token, before adapting it to particular tasks.

term: Deduplication
lesson: pretraining-data
Removing exact and near-duplicate documents from training data, which improves quality and reduces memorisation.

term: SwiGLU
aka: gated linear unit
lesson: modern-blocks
A feed-forward layer in which one linear projection, passed through a SiLU (Swish) activation, multiplies another elementwise; standard in recent language models.

term: Mixture of experts
aka: MoE
lesson: mixture-of-experts
Layers with many expert sub-networks, of which a router activates only a few for each token, so the number of parameters grows without a matching growth in compute per token.

term: Learning-rate warmup
aka: warmup
lesson: training-recipes
Starting training with a small learning rate and raising it over the first steps, avoiding instability while the optimiser's statistics settle.

term: Learning-rate schedule
aka: cosine decay
lesson: training-recipes
How the learning rate changes during training, typically a warmup followed by a slow decay, such as a cosine curve down to a small final value.

term: State space model
aka: SSM, Mamba
lesson: long-context-ssm
A sequence layer that updates a fixed-size state at each step, like an RNN, but can be trained in parallel; its cost grows linearly with length.

term: Perplexity
lesson: evaluating-base-models
The exponential of the average per-token cross-entropy: roughly how many tokens the model is choosing between at each step. Lower is better.

term: Instruction tuning
aka: supervised fine-tuning, SFT
lesson: instruction-tuning
Fine-tuning a base model on examples of instructions paired with good responses, turning a text predictor into an assistant.

term: RLHF
aka: reinforcement learning from human feedback
lesson: rlhf
Training a reward model on human preferences between responses, then optimising the language model against it with reinforcement learning, usually with a penalty for drifting far from the starting model.

term: Reward model
lesson: rlhf
A model trained to score responses the way people would, used as the optimisation target in RLHF.

term: DPO
aka: direct preference optimisation
lesson: dpo
Learning from preference pairs directly with a classification-style loss, without training a separate reward model or running reinforcement learning.

term: RL with verifiable rewards
aka: RLVR, GRPO
lesson: reasoning-rl
Reinforcement learning on tasks whose answers can be checked automatically, such as maths with known answers or code with tests; the main recipe behind reasoning models. GRPO is a popular algorithm for it.

term: Reasoning model
lesson: reasoning-rl
A language model trained, usually with reinforcement learning, to think at length before answering, trading extra tokens for accuracy.

term: Chain of thought
aka: CoT
lesson: chain-of-thought
A model writing out intermediate reasoning before its answer, which helps on multi-step problems. The written steps don't always reflect how it actually reached the answer.

term: Self-consistency
aka: majority voting
lesson: chain-of-thought
Sampling several reasoning paths and taking the most common final answer.

term: Verifier
aka: process reward model
lesson: search-verifiers
A model or program that checks or scores candidate answers, or individual reasoning steps, so a system can search among many candidates and keep the best.

term: Test-time compute
aka: inference-time scaling
lesson: test-time-scaling
Spending more computation on each question, by thinking longer, sampling many answers or searching, to get better answers from the same model.

term: Temperature
lesson: language-model-sampling
Dividing the logits by $T$ before the softmax: $T < 1$ sharpens the distribution, $T > 1$ flattens it, and $T \to 0$ approaches greedy decoding.

term: Top-p sampling
aka: nucleus sampling, top-k sampling
lesson: language-model-sampling
Sampling only from the smallest set of tokens whose probabilities add up to at least $p$. Top-k sampling keeps the $k$ most likely tokens instead.

term: Autoencoder
lesson: autoencoders-vaes
A network trained to reconstruct its input through a narrow bottleneck, so it learns a compressed representation.

term: Variational autoencoder
aka: VAE
lesson: autoencoders-vaes
An autoencoder whose encoder outputs a distribution, trained with a reconstruction term plus a KL term that keeps the latent space smooth enough to sample from.

term: Latent space
lesson: autoencoders-vaes
The space of compressed internal representations a model learns, where nearby points tend to mean similar things.

term: GAN
aka: generative adversarial network
lesson: gans
A generator and a discriminator trained against each other: the generator tries to produce samples the discriminator can't tell apart from real data.

term: Mode collapse
lesson: gans
A GAN generator producing only a few kinds of output and ignoring much of the variety in the data.

term: Diffusion model
lesson: diffusion-models
A generative model trained to remove noise step by step; to generate, it starts from pure noise and denoises it into a sample.

term: Classifier-free guidance
lesson: diffusion-models
Combining a diffusion model's predictions with and without the prompt to make samples follow the prompt more closely, at some cost in diversity.

term: Score function
aka: score matching
lesson: score-sde
The gradient of the log-density, $\nabla_x \log p(x)$. Diffusion models can be seen as learning it at every noise level.

term: Normalising flow
lesson: flows-flow-matching
A generative model built from invertible transformations of simple noise, which makes exact likelihoods possible.

term: Flow matching
lesson: flows-flow-matching
Training a network to predict the velocity that carries noise to data along simple paths, then generating by following that velocity.

term: Feature attribution
aka: SHAP, integrated gradients
lesson: feature-attribution
Explaining a prediction by giving each input feature a share of it. SHAP averages each feature's contribution over every order of adding features; gradient methods trace sensitivity.

term: Mechanistic interpretability
lesson: mechanistic-interpretability
Reverse-engineering the algorithms a trained network implements, in terms of its weights, features and circuits.

term: Induction head
lesson: mechanistic-interpretability
An attention-head pattern that finds an earlier occurrence of the current token and predicts the token that followed it; thought to contribute substantially to in-context learning.

term: Activation patching
aka: causal tracing
lesson: activation-patching
Copying activations from one input's run into another's to find which components carry the information that changes the output.

term: Circuit
lesson: activation-patching
A small subnetwork of a model, made of specific heads, neurons or features, that implements a particular behaviour.

term: Superposition
lesson: sparse-autoencoders
Networks representing more features than they have dimensions by overlapping them, which makes individual neurons hard to interpret.

term: Sparse autoencoder
aka: SAE
lesson: sparse-autoencoders
An autoencoder trained on a model's activations with a sparsity penalty, so each learned feature tends to capture a single interpretable concept.

term: Adversarial example
lesson: adversarial-robustness
An input changed slightly, often imperceptibly, to make a model make a mistake.

term: Markov decision process
aka: MDP
lesson: mdps-bellman
The standard model of sequential decisions: states, actions, transition probabilities, rewards and a discount factor.

term: Bellman equation
lesson: mdps-bellman
The recursive relation stating that a state's value equals the expected immediate reward plus the discounted value of the next state.

term: Temporal-difference learning
aka: TD learning
lesson: q-learning
Updating value estimates towards the observed reward plus the current estimate of the next state's value, learning from every step without waiting for the episode to end.

term: Q-learning
lesson: q-learning
Learning action values by moving $Q(s, a)$ towards the reward plus the discounted value of the best action in the next state. It learns the optimal policy even while behaving differently (off-policy).

term: Deep Q-network
aka: DQN, experience replay
lesson: deep-q-networks
Q-learning with a neural network, stabilised by a replay buffer of past experience and a slowly updated target network.

term: Policy gradient
aka: REINFORCE
lesson: policy-gradients
Improving a policy by following the gradient of expected return: make actions that turned out well more likely, in proportion to how well.

term: Actor–critic
lesson: policy-gradients
A policy (the actor) trained with policy gradients, using a learned value function (the critic) to judge its actions and reduce variance.

term: PPO
aka: proximal policy optimisation
lesson: policy-gradients
A policy-gradient method that clips how much action probabilities can change in each update, keeping training stable.

term: Offline reinforcement learning
aka: batch RL
lesson: model-based-offline
Learning a policy entirely from a fixed dataset of past interactions, without exploring.

term: Model-based reinforcement learning
aka: world model
lesson: model-based-offline
Learning a model of the environment's dynamics and planning or training inside it, which can need far fewer real interactions.

term: Multi-armed bandit
lesson: bandits
Repeatedly choosing among options with unknown rewards, aiming to minimise regret: the reward lost compared with always choosing the best option.

term: Exploration–exploitation trade-off
lesson: bandits
The choice between actions known to be good and uncertain ones that might be better.

term: Thompson sampling
lesson: bandits
Choosing each action with the probability that it's the best: sample from the posterior of every action's reward and pick the highest sample.

term: Prior
aka: posterior
lesson: bayesian-inference
In Bayesian inference, the prior expresses beliefs about parameters before seeing data; the posterior is the updated belief after combining the prior with the likelihood.

term: MCMC
aka: Markov chain Monte Carlo
lesson: mcmc-variational
Sampling from a hard-to-sample distribution by running a Markov chain whose long-run distribution is the target.

term: Variational inference
lesson: mcmc-variational
Approximating a posterior with the closest member of a simpler family, found by maximising the evidence lower bound (ELBO).

term: ELBO
aka: evidence lower bound
lesson: mcmc-variational
A lower bound on the log-probability of the data, $\E_q[\log p(x, z) - \log q(z)]$, maximised in variational inference and VAEs.

term: Gaussian process
aka: GP
lesson: gaussian-processes
A distribution over functions defined by a kernel; conditioning on observed data gives predictions with uncertainty.

term: Bayesian optimisation
lesson: gaussian-processes
Optimising an expensive function by fitting a surrogate model, often a Gaussian process, and choosing each next trial where improvement looks most promising.

term: PAC learning
aka: probably approximately correct
lesson: generalization-theory
A framework asking how many examples guarantee, with high probability, a hypothesis whose error is low.

term: VC dimension
lesson: generalization-theory
The largest number of points a hypothesis class can label in every possible way: a measure of its capacity.

term: Generalisation gap
lesson: generalization-theory
The difference between a model's error on new data and its error on the training data.

term: Double descent
lesson: double-descent
Test error falling, then rising near the size at which a model can just fit its training data, then falling again as models grow larger.

term: Implicit regularisation
lesson: implicit-regularization
The tendency of an optimiser to pick particular solutions among the many that fit the data, such as gradient descent finding minimum-norm solutions.

term: Flat minimum
aka: sharp minimum
lesson: implicit-regularization
A minimum where the loss stays low over a wide region of weights. Flat minima are often linked to better generalisation, though flatness depends on how the network is parameterised.

term: Ablation
aka: ablation study
lesson: experiments-ablations
Removing or changing one part of a system and measuring the effect, to show what each part contributes.

term: Benchmark contamination
aka: data contamination
lesson: benchmarks-contamination
Test examples leaking into a model's training data, which inflates its scores.

term: Reward hacking
aka: specification gaming
lesson: specification-gaming
An agent maximising its reward in ways that defeat the designer's intent, such as exploiting a bug or gaming a metric.

term: Goodhart's law
lesson: specification-gaming
When a measure becomes a target, it stops being a good measure.

term: Red-teaming
lesson: red-teaming-evals
Deliberately attacking a system to find its failures before real users or adversaries do.

term: Dangerous-capability evaluation
lesson: red-teaming-evals
A test of whether a model could meaningfully help with severe harms, such as cyberattacks or weapons development, used to decide which safeguards it needs.

term: Scalable oversight
lesson: scalable-oversight
Techniques for supervising AI systems on tasks too hard for people to check directly, such as breaking tasks down, debate and AI-assisted critique.

term: AI control
lesson: scalable-oversight
Safety measures designed to hold even if a model is trying to subvert them, such as trusted monitoring and restricted permissions.

term: Sycophancy
lesson: honesty-sycophancy
A model telling users what they want to hear rather than what's true.

term: Hallucination
lesson: honesty-sycophancy
A model stating false information fluently and confidently.

term: Frontier safety framework
aka: responsible scaling policy
lesson: safety-governance
A developer's commitments about which capability thresholds trigger which safeguards before more capable models are trained or deployed.

term: Proof by induction
lesson: proofs
Proving a statement for every natural number by proving it for the first one and showing that each case implies the next.

term: Proof by contradiction
lesson: proofs
Proving a statement by assuming it's false and deriving something impossible.

term: Lipschitz continuity
lesson: real-analysis
A function is $L$-Lipschitz if $|f(x) - f(y)| \le L\lVert x - y \rVert$: its output can't change faster than $L$ times its input.

term: Positive semidefinite matrix
aka: PSD
lesson: matrix-analysis
A symmetric matrix $A$ with $x^\top A x \ge 0$ for every $x$; equivalently, it has no negative eigenvalues. Covariance and kernel matrices are always positive semidefinite.

term: Spectral norm
aka: operator norm
lesson: matrix-analysis
The largest factor by which a matrix can stretch a vector, equal to its largest singular value.

term: Sigma-algebra
aka: measure theory
lesson: measure-probability
The collection of events to which probabilities can be assigned. Together with a measure, it puts probability on a rigorous footing.

term: Hoeffding's inequality
aka: concentration inequality
lesson: concentration
A bound on how far the mean of independent bounded variables is likely to stray from its expectation: for variables in $[0, 1]$, a deviation of $t$ has probability at most $2e^{-2nt^2}$.

term: Union bound
lesson: concentration
The probability that at least one of several events happens is at most the sum of their probabilities.

term: Convex set
lesson: convex-analysis
A set that contains the whole line segment between any two of its points.

term: Strong convexity
lesson: gd-sgd-convergence
A function is $\mu$-strongly convex if it curves upwards at least as much as $\frac{\mu}{2}\lVert x \rVert^2$ everywhere. It then has a unique minimum, and gradient descent converges to it linearly.

term: L-smoothness
aka: smooth function
lesson: gd-sgd-convergence
A function is $L$-smooth if its gradient is $L$-Lipschitz, so its curvature never exceeds $L$; a step size of $1/L$ is then safe for gradient descent.

term: Condition number
lesson: gd-sgd-convergence
The ratio of a problem's largest to smallest curvature, $\kappa = L/\mu$. The larger it is, the slower gradient descent converges.

term: KKT conditions
aka: Karush–Kuhn–Tucker conditions, Lagrangian duality
lesson: duality-kkt
Conditions for optimality under constraints: stationarity of the Lagrangian, feasibility, non-negative multipliers for inequality constraints, and complementary slackness. For convex problems they are sufficient, and under mild conditions necessary too.

term: Nesterov acceleration
lesson: acceleration-adaptive
A momentum method that evaluates the gradient at a look-ahead point and reaches the best possible convergence rate for smooth convex problems, $O(1/T^2)$.

term: Newton's method
lesson: nonconvex-second-order
An optimiser that uses the Hessian to take curvature-aware steps, $x \leftarrow x - H^{-1}\nabla f(x)$. It converges very fast near a minimum but is too costly for large models.

term: Rademacher complexity
lesson: rademacher
How well a class of functions can fit random ±1 labels on a sample; it bounds how far training error can be from test error.

term: Reproducing kernel Hilbert space
aka: RKHS
lesson: kernels-rkhs
The function space defined by a kernel, in which evaluating a function at a point is an inner product with that point's kernel function. Kernel methods find their solutions there.

term: Representer theorem
lesson: kernels-rkhs
For regularised learning in an RKHS, the best function is a weighted sum of kernels centred on the training points, so the search reduces to $n$ weights.

term: PAC-Bayes bound
lesson: pac-bayes-stability
A generalisation bound for a distribution over models that charges for its KL divergence from a prior chosen before seeing the data.

term: Algorithmic stability
lesson: pac-bayes-stability
How much a learning algorithm's output changes when one training example is replaced. Stable algorithms generalise.

term: Neural tangent kernel
aka: NTK, lazy training
lesson: ntk
The kernel describing how a network's outputs change under gradient descent. In the infinite-width limit it stays fixed, and training becomes kernel regression.

term: Maximal update parameterisation
aka: muP, μP
lesson: feature-learning-mup
Scaling initialisations and learning rates with width so that features keep learning at any size, which lets hyperparameters tuned on small models transfer to large ones.

term: Bayesian network
lesson: bayes-nets
A directed acyclic graph of random variables in which each variable's distribution depends only on its parents.

term: Markov random field
aka: undirected graphical model
lesson: mrfs-factor-graphs
A graphical model with undirected edges, whose joint distribution is a normalised product of factors over groups of connected variables.

term: Factor graph
lesson: mrfs-factor-graphs
A bipartite graph linking variables to the factors that depend on them; a convenient form for message-passing inference.

term: Belief propagation
aka: sum-product algorithm
lesson: inference-bp
Passing messages between neighbouring variables to compute marginal probabilities: exact on trees, an approximation on graphs with loops.

term: Viterbi algorithm
lesson: inference-bp
Dynamic programming that finds the single most likely sequence of hidden states in a hidden Markov model.

term: Expectation–maximisation
aka: EM algorithm
lesson: em-hmms
Fitting a model with hidden variables by alternating between estimating the hidden variables given the parameters (E-step) and re-estimating the parameters given them (M-step).

term: Hidden Markov model
aka: HMM
lesson: em-hmms
A sequence model in which hidden states follow a Markov chain and each state emits an observation.

term: Mutual information
lesson: information-theory
How much knowing one variable reduces uncertainty about another; zero exactly when the two are independent.

term: Heilmeier questions
aka: Heilmeier catechism
lesson: research-questions
A checklist for research proposals: what are you trying to do, how is it done today, what's new, who cares, what are the risks and costs, and how will you measure success?

term: Literature review
aka: snowballing
lesson: literature-review
Mapping prior work on a question, for example by following references backwards and citations forwards from a few key papers, to position new research and avoid reinventing it.

term: Preregistration
lesson: experimental-statistics
Writing down hypotheses, methods and the planned analysis before seeing results, so confirmatory findings can be told apart from exploration.

term: Effect size
lesson: experimental-statistics
How large a difference is, as opposed to whether it can be distinguished from zero.

term: Paired comparison
lesson: experimental-statistics
Comparing two systems on the same test items or seeds, so the variation they share cancels out and smaller real differences can be detected.

term: Peer review
aka: rebuttal
lesson: peer-review
Evaluation of research by other experts before publication; authors can usually answer the reviews in a rebuttal. Decisions near the acceptance threshold are noisy.

term: Reproducibility
lesson: talks-open-science
Whether others can get the same results from the same code and data: the basis for trusting a result and building on it.

term: Qualifying exam
aka: quals
lesson: advisors-quals-thesis
An exam early in many PhD programmes that tests breadth or research readiness before a student becomes a candidate.

term: Thesis
aka: dissertation
lesson: advisors-quals-thesis
The document, usually with an oral defence, that ends a PhD and presents a coherent body of original research.

term: ML engineer
aka: machine learning engineer, research engineer, data scientist
lesson: ai-ml-roles
An engineer who builds, deploys and maintains ML systems in production. Neighbouring roles include data scientists (analysis and modelling), research engineers and research scientists.

term: Take-home assignment
aka: take-home
lesson: take-homes
An interview task done in your own time, judged on clarity, judgement and communication as much as on the result.

term: AI-assisted coding round
lesson: ai-assisted-coding
An interview round in which you may use an AI coding assistant, judged on how well you direct it, check its work and explain the result.

term: Total compensation
aka: TC, equity, vesting
lesson: offers-negotiation
Salary plus bonus, equity and benefits: the figure to compare offers by. Equity usually vests over several years.

term: STAR method
aka: situation, task, action, result
lesson: behavioral-research-talks
A structure for behavioural interview answers: the situation, your task, the actions you took and the result, with most of the time spent on your actions.

term: System design interview
lesson: system-design-rounds
An interview round in which you design a system end to end, such as a recommender or a RAG service, and explain the trade-offs.

term: Portfolio project
lesson: portfolio-projects
A project built to show employers what you can do: ideally end to end, with real data, an honest evaluation and a clear write-up.
