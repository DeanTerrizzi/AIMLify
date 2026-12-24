---
track: input-layer
title: Input Layer exam
minutes: 45
questions: 27
coding: 1
coding_points: 3
pass: 70
---
This exam covers the foundations every later track builds on: what machine learning is, maths and Python from zero, Python and NumPy, linear algebra, calculus and optimisation, probability, statistics, and good data habits. Expect to reason and estimate more than recall definitions. A pen and paper will help.

:::topic foundations il-welcome ML foundations
Q: A bank wants to flag fraudulent card transactions using two years of transactions labelled "fraud" or "not fraud". What kind of learning problem is this?
+ Supervised classification
- Unsupervised clustering
- Reinforcement learning
- Supervised regression
E: Every training example has a label from a fixed set of classes, so it's supervised classification. Clustering would be the choice if there were no labels at all.

Q: Which of these is the strongest reason *not* to use machine learning for a task?
+ A short set of clear rules already solves it reliably
- The data contains some noise
- The task involves numbers rather than text
- Nobody on the team has trained a neural network before
E: If simple rules work, ML adds cost, opacity and maintenance for no gain. Noisy data and inexperience are challenges, not reasons to avoid ML.

Q: A model scores 99% on the data it was trained on and 71% on new data. What is the most likely problem?
+ Overfitting: it memorised training details that don't generalise
- Underfitting: the model is too simple to capture the pattern in the data
- The test data is too large
- The learning rate was too small for training to finish
E: A big gap between training and test performance is the classic sign of overfitting. Underfitting shows poor performance on both.

Q: Which three ingredients does every machine learning system need?
+ Data, an adjustable model, and a way to measure and reduce its error
- A large labelled dataset, a neural network, and a GPU fast enough to train it
- Labels, hand-designed features, and a deep network with enough layers to combine them
- A database, an API and a dashboard
E: Data, a parameterised model and an objective with an optimisation method. Many excellent systems use no GPU and no neural network at all.

Q: An "AI engineer" in most job postings mainly does which of these?
+ Builds products on top of large language models: prompting, retrieval, tools, evaluation
- Designs new neural network architectures and publishes papers
- Maintains GPU clusters and training infrastructure
- Runs A/B tests and builds dashboards
E: The AI-engineer role centres on building applications with foundation models. Research scientists invent architectures, infrastructure engineers run clusters, and data scientists run experiments and analysis.

Q: Which period is usually credited with starting the deep-learning revolution in computer vision?
+ 2012, when a convolutional network won ImageNet
- The 1950s, when the perceptron learned to classify simple images
- 1997, when Deep Blue beat Kasparov, the world chess champion
- 2017, when the transformer paper introduced self-attention
E: AlexNet's 2012 ImageNet win showed that deep networks trained on GPUs beat hand-engineered features. Transformers came later and took over language first.
:::

:::topic math-zero il-math-zero Maths from zero
Q: A model is the function $f(x) = 2x + 1$. What is $f(3)$?
= 7
E: Replace $x$ with 3: $2 \times 3 + 1 = 7$. A model is a function like this one, with knobs (here 2 and 1) that training adjusts.

Q: A straight line passes through the points $(1, 2)$ and $(3, 8)$. What is its slope?
= 3
E: Slope is rise over run: $(8 - 2) / (3 - 1) = 6 / 2 = 3$.

Q: At the current value of a weight, the loss curve slopes downwards to the right (its slope is negative). Which way should the weight move to lower the loss?
+ Increase it, because the loss falls to the right
- Decrease it, because the slope is negative
- Leave it, because a negative slope means it's at the minimum
- The slope gives no hint about which way to move
E: Gradient descent moves against the slope: $w \leftarrow w - \eta \cdot \text{slope}$. A negative slope makes that step positive.

Q: Which rule makes logarithms so useful when multiplying many probabilities?
+ $\log(ab) = \log a + \log b$
- $\log(a + b) = \log a \cdot \log b$
- $\log(ab) = \log a \cdot \log b$
- $\log(a / b) = \log a / \log b$
E: A product of thousands of small probabilities underflows to zero on a computer, but the sum of their logs is a perfectly ordinary number. That's why losses are written with logs.

Q: An amount grows by 10% a year, compounding. About how many years does it take to double?
= 7.27 ~ 0.35
E: Solve $1.1^t = 2$: $t = \ln 2 / \ln 1.1 \approx 7.27$. The "rule of 72" gives $72 / 10 = 7.2$.

Q: What is $\sum_{i=1}^{4} i^2$?
= 30
E: $1 + 4 + 9 + 16 = 30$. The $\Sigma$ is a loop: in code, `sum(i**2 for i in range(1, 5))`.

Q: What does $\arg\min_x f(x)$ give you?
+ The value of $x$ at which $f$ is smallest
- The smallest value that $f$ takes
- The slope of $f$ at its minimum
- The number of minima of $f$
E: $\min_x f(x)$ is the lowest value of the function; $\arg\min_x f(x)$ is where that happens. Training a model is an argmin over its weights.

Q: In machine learning papers, what does $\hat{y}$ usually stand for?
+ A prediction or estimate of $y$
- The largest value of $y$
- The average of $y$
- The true value of $y$
E: The hat marks something estimated from data. $\hat{y}$ is the model's output and $y$ the true label.
:::

:::topic python-zero il-python-zero Python from zero
Q: What does `print(7 // 2, 7 % 2)` show?
+ `3 1`
- `3.5 0`
- `3 0.5`
- `4 1`
E: `//` divides and rounds down; `%` gives the remainder. $7 = 3 \times 2 + 1$.

Q: In Python 3, what type does `3 / 1` produce?
+ `float`, so the result is `3.0`
- `int`, so the result is `3`
- `str`
- `bool`
E: The `/` operator always gives a float. Use `//` for whole-number division.

Q: A function has no `return` statement. What does calling it give back?
+ `None`
- `0`
- An error
- The last value it computed
E: A common bug is forgetting `return`: the caller gets `None`, and the error only shows up later.

Q: With `x = [10, 20, 30, 40]`, what is `x[1:3]`?
+ `[20, 30]`
- `[10, 20, 30]`
- `[20, 30, 40]`
- `[10, 20]`
E: Indexing starts at 0, and a slice includes its start but not its end, so it takes items 1 and 2.

Q: Which structure is the most natural for counting how many times each word appears in a text?
+ A dictionary that maps each word to its count
- A list of all the words
- A tuple of the distinct words
- A set of the words
E: Looking up a key in a dictionary is fast whatever its size. `collections.Counter` is a dictionary built for exactly this.

Q: What is `len(set([1, 2, 2, 3, 3, 3]))`?
= 3
E: A set keeps each value once, so it holds 1, 2 and 3.

Q: Why do machine learning libraries use classes with `fit` and `predict` methods?
+ The object keeps what `fit` learned, so `predict` can use it later
- Classes let Python compile the code, so `fit` and `predict` both run much faster
- Python functions can't take arrays as inputs
- It hides the data from the programmer, which keeps it private
E: Because every model shares the same interface, you can swap one for another without changing the rest of your code.

Q: What happens when Python runs `int('seven')`?
+ It raises a `ValueError` that you can catch
- It returns 7, because Python reads number words
- It returns 0, the default for text it can't read
- It returns `None`
E: Read error messages from the bottom: the last line names the error and the lines above show where it happened.
:::

:::topic python il-python Python & NumPy
Q: `a` has shape `(32, 1)` and `b` has shape `(1, 10)`. What is the shape of `a + b`?
+ `(32, 10)`
- `(32, 1)`
- `(1, 10)`
- It raises an error
E: Broadcasting stretches every axis of size 1 to match: (32, 1) and (1, 10) give (32, 10).

Q: Which pair of shapes **cannot** be broadcast together?
+ `(4, 3)` and `(4,)`
- `(4, 3)` and `(3,)`
- `(4, 3)` and `(4, 1)`
- `(4, 3)` and `(1, 3)`
E: Shapes are compared from the right. `(4,)` lines up with the last axis, 3, and 4 ≠ 3 with neither being 1, so it fails. Reshape it to `(4, 1)` to broadcast across rows.

Q: `X` has shape `(100, 5)`. What does `X.mean(axis=0)` return?
+ The mean of each column: shape `(5,)`
- The mean of each row: shape `(100,)`
- A single number
- The same shape `(100, 5)` with each value centred
E: `axis=0` collapses the rows, leaving one value per column.

Q: What is the shape of `A @ B` when `A` is `(8, 64)` and `B` is `(64, 16)`?
+ `(8, 16)`
- `(64, 64)`
- `(8, 64)`
- `(16, 8)`
E: Matrix multiplication needs the inner dimensions to match (64 and 64) and keeps the outer ones: (8, 16).

Q: Why is a vectorised NumPy expression like `(x - x.mean()) / x.std()` usually far faster than a Python loop over the elements?
+ The loop runs in compiled code, not in the Python interpreter
- NumPy sends large arrays to the GPU automatically, where the work runs in parallel
- Python loops pause every 1,000 iterations so that memory can be cleaned up
- NumPy skips elements too close to the mean to change the result
E: The per-element interpreter overhead disappears, and the compiled loops use the CPU's caches and vector instructions. NumPy doesn't use the GPU by itself.

Q: What does this generator expression avoid compared with a list comprehension: `sum(x * x for x in range(10**8))`?
+ Building a list of 100 million numbers in memory
- Doing the multiplication for numbers that turn out not to be needed
- Using Python integers
- Iterating over the whole range
E: A generator produces values one at a time, so memory stays tiny. The list version would allocate all 100 million values first.

Q: In pandas, `df.groupby("country")["revenue"].mean()` returns what?
+ The average revenue for each country
- The overall average revenue
- The revenue column sorted by country
- The number of rows per country
E: Group-by splits the rows by country, applies `mean` to revenue within each group, and combines the results into one value per country.

Q: You left-join `orders` (10,000 rows) to `customers` on `customer_id`, and the result has 10,450 rows. What is the most likely cause?
+ Some customer ids appear more than once in `customers`
- Left joins always add a row of totals for each group of matching keys
- Some orders have no matching customer, so pandas added extra rows for them
- pandas added a header row
E: A left join keeps every left row once per match. Duplicate keys on the right multiply rows. Orders with no match stay as one row with missing values.

Q: Which line sets *both* the Python and NumPy random generators so a script gives the same random numbers every run?
+ `random.seed(0)` and `rng = np.random.default_rng(0)`, then draw everything from `rng`
- `np.random.seed()` with no argument
- `random.shuffle(data)`
- Seeding is unnecessary because NumPy is deterministic
E: Each source of randomness needs its own fixed seed. Passing an explicit generator (`rng`) around is the modern, clearer style.
:::

:::topic linalg il-linear-algebra Linear algebra
Q: What is the cosine similarity between $u = (1, 0)$ and $v = (1, 1)$?
= 1/sqrt(2) ~ 0.01
E: $\cos\theta = \frac{u \cdot v}{\lVert u\rVert\,\lVert v\rVert} = \frac{1}{1 \cdot \sqrt{2}} \approx 0.707$.

Q: Two embedding vectors have cosine similarity 0. What does that mean?
+ They point in perpendicular directions
- They're identical, because the difference between them is 0
- They point in exactly opposite directions
- One of them is the zero vector, which makes any product 0
E: Zero cosine means orthogonal. Identical directions give 1 and opposite directions give −1.

Q: A 2 × 2 matrix has determinant 3. What happens to the area of any shape it transforms?
+ It is multiplied by 3
- It is divided by 3
- It is unchanged
- It is multiplied by 9
E: The absolute value of the determinant is the factor by which areas (volumes in higher dimensions) scale.

Q: Which statement about a square matrix with determinant 0 is true?
+ It squashes space into a lower dimension, so it has no inverse
- It is the identity matrix
- It preserves lengths, but it flips the orientation of the space it acts on
- All its entries are zero
E: A zero determinant means the columns are linearly dependent: some direction collapses, information is lost, and no inverse can recover it.

Q: A layer computes $y = Wx$ with $x \in \R^{512}$ and $y \in \R^{128}$. How many parameters does $W$ have?
= 512*128 ~ 0
E: $W$ is $128 \times 512$, so it has 65,536 parameters (plus 128 more if there is a bias).

Q: If $v$ is an eigenvector of $A$ with eigenvalue $\lambda = 2$, what is $A^3 v$?
+ $8v$
- $6v$
- $2v$
- $v$
E: Each application of $A$ multiplies $v$ by 2, so three applications give $2^3 v = 8v$.

Q: What does keeping only the top $k$ singular values of a matrix's SVD give you?
+ The best rank-$k$ approximation of the matrix
- The matrix's inverse, as long as $k$ is at least the matrix's rank
- A random projection of the matrix onto $k$ dimensions
- The $k$ largest eigenvalues
E: The Eckart–Young theorem: the truncated SVD minimises the squared reconstruction error among all rank-$k$ matrices. It's the maths behind PCA and LoRA's low-rank idea.

Q: Matrix multiplication $AB$ applied to a vector means what geometrically?
+ Apply $B$ first, then $A$
- Apply $A$ first, then $B$
- Apply both at once, in either order
- Add the two transformations
E: $(AB)x = A(Bx)$: the matrix nearest the vector acts first. That's also why order matters, since in general $AB \ne BA$.

Q: For a symmetric matrix, which of these is guaranteed?
+ Real eigenvalues and perpendicular eigenvectors
- All its eigenvalues are positive, so it curves upwards everywhere
- It has an inverse, which is also a symmetric matrix
- All its eigenvalues are equal to the entries on its diagonal
E: The spectral theorem: symmetric matrices have real eigenvalues and an orthonormal set of eigenvectors. Positivity needs the extra condition of being positive definite.
:::

:::topic calculus il-calculus Calculus & optimisation
Q: $f(x) = x^2$ and $g(x) = 3x + 1$. What is the derivative of $f(g(x))$ at $x = 1$?
= 24 ~ 0
E: By the chain rule, $\frac{d}{dx} f(g(x)) = f'(g(x))\,g'(x) = 2(3x + 1)\cdot 3$. At $x = 1$: $2 \cdot 4 \cdot 3 = 24$.

Q: The gradient of a function at a point tells you what?
+ The direction of steepest increase, and how steep it is
- The direction of steepest decrease, and how far away the minimum is
- Where the minimum is
- The curvature of the function
E: The gradient points uphill. Gradient descent steps the opposite way.

Q: Gradient descent minimises $f(x) = x^2$ starting from $x = 10$ with learning rate 0.1. What is $x$ after one step?
= 8 ~ 0.0001
E: $f'(x) = 2x = 20$, so $x \leftarrow 10 - 0.1 \times 20 = 8$.

Q: With $f(x) = x^2$, which learning rate makes gradient descent diverge?
+ 1.5
- 0.01
- 0.1
- 0.5
E: Each step multiplies $x$ by $1 - 2\eta$. For $\eta = 1.5$ that's $-2$: $|x|$ doubles every step. Convergence needs $|1 - 2\eta| < 1$, so $0 < \eta < 1$ ($\eta = 0.5$ jumps straight to the minimum).

Q: Why does stochastic (mini-batch) gradient descent dominate deep learning?
+ Each step is cheap, and the noise in it is tolerable
- It always reaches a better minimum than full-batch descent
- It needs no learning rate, because the batches set the step size
- It computes exact gradients
E: Mini-batch gradients are cheap, unbiased estimates of the full gradient. Many noisy steps beat a few exact ones on large datasets, and the noise can help escape sharp minima.

Q: In high-dimensional non-convex problems like neural network training, which obstacle is usually more common than bad local minima?
+ Saddle points and flat regions
- Discontinuities in the loss
- Global minima that are too sharp
- Gradients that point the wrong way
E: In high dimensions, a point where the gradient is zero is far more likely to curve up in some directions and down in others (a saddle) than up in every direction.

Q: A convex function has which useful property?
+ Every local minimum is a global minimum
- It has exactly one minimum value at zero
- Gradient descent converges in one step
- It is always a quadratic
E: Convexity guarantees no misleading local minima, which is why linear and logistic regression are easy to optimise.

Q: You check your gradient code with a central difference $\frac{f(x + h) - f(x - h)}{2h}$. Why not use $h = 10^{-15}$?
+ Floating-point rounding error dominates when $h$ is that tiny
- Central differences only work for $h > 1$
- The formula needs $h$ to be negative
- Tiny steps make the function non-differentiable
E: Subtracting two nearly equal floating-point numbers loses most of their digits. Values around $10^{-5}$ to $10^{-6}$ balance truncation and rounding error in double precision.

Q: Long, narrow valleys slow plain gradient descent down. Which technique directly targets this?
+ Momentum, which averages away the zig-zag
- A larger batch size, which widens the valley it has to cross
- Removing the bias term, which flattens the steep direction
- A smaller model, because fewer weights make rounder valleys
E: In a narrow valley, the gradient mostly points across it. Momentum cancels those oscillations and accumulates progress along the valley floor.
:::

:::topic probability il-probability Probability & information
Q: A disease affects 1% of people. A test catches 90% of real cases and has a 9% false-positive rate. If you test positive, roughly how likely are you to have the disease?
= 0.009/(0.009+0.0891) ~ 0.01
E: $P(D\mid +) = \frac{0.9 \times 0.01}{0.9 \times 0.01 + 0.09 \times 0.99} \approx 0.092$. The rare base rate means most positives are false alarms.

Q: You roll two fair dice. What is the probability that the sum is 7?
= 1/6 ~ 0.001
E: Six of the 36 equally likely outcomes sum to 7: (1,6), (2,5), (3,4), (4,3), (5,2), (6,1).

Q: $X$ has variance 4. What is the variance of $3X + 2$?
= 36 ~ 0
E: $\Var(aX + b) = a^2 \Var(X) = 9 \times 4 = 36$. Shifting by a constant doesn't change the spread.

Q: Which distribution is the natural model for the number of website visits in a minute, when visits arrive independently at a steady average rate?
+ Poisson
- Bernoulli
- Uniform
- Normal with mean zero
E: Counts of independent events in a fixed interval at a constant rate follow a Poisson distribution.

Q: Fitting a regression by minimising mean squared error is maximum likelihood under which assumption?
+ The errors are Gaussian with constant variance
- The errors are uniform
- The data has no outliers
- The features are independent of each other and have unit variance
E: With Gaussian noise, the negative log-likelihood is (up to constants) the sum of squared errors.

Q: What is the entropy, in bits, of a fair coin flip?
= 1 ~ 0.0001
E: $H = -\sum p \log_2 p = -2 \times 0.5 \log_2 0.5 = 1$ bit.

Q: A classifier predicts probability 0.25 for the true class. What is its cross-entropy loss on that example, in nats?
= ln(4) ~ 0.01
E: The loss is $-\ln 0.25 = \ln 4 \approx 1.386$.

Q: Which statement about the KL divergence $D_{KL}(P \parallel Q)$ is true?
+ It is zero only when $P = Q$, and it is not symmetric
- It is symmetric in $P$ and $Q$, so it measures a true distance
- It can be negative, when $Q$ has less entropy than $P$ does
- It is the same as cross-entropy
E: KL is non-negative, zero exactly when the distributions match, and generally $D_{KL}(P\parallel Q) \ne D_{KL}(Q\parallel P)$. Cross-entropy equals entropy plus KL.

Q: A language model has a perplexity of 20 on some text. What does that mean intuitively?
+ It's as unsure as if choosing among 20 equally likely tokens
- It gets 20% of the tokens right, and ranks the right one second for most of the rest
- It makes about 20 mistakes in every sentence it's asked to complete
- Its loss is 20 nats per token, twenty times the loss of a perfect model
E: Perplexity is $e^{\text{cross-entropy}}$: an effective branching factor. A loss of $\ln 20 \approx 3.0$ nats per token gives perplexity 20.

Q: Maximum likelihood estimates the bias of a coin from 3 flips that all land heads. What is the estimate, and why is it worrying?
+ 1.0: it claims tails are impossible from very little data
- 0.5, because the estimate starts from the assumption that coins are fair
- 0.75, splitting the difference
- It cannot be computed from 3 flips
E: The MLE is the observed frequency, 3/3. With tiny samples MLE overfits, which is why priors or smoothing (as in MAP estimation) help.
:::

:::topic statistics il-statistics Statistics & experiments
Q: The standard error of a sample mean is $\sigma/\sqrt{n}$. To halve it, how many times more data do you need?
= 4 ~ 0
E: Halving $\sigma/\sqrt{n}$ means doubling $\sqrt{n}$, so $n$ must grow fourfold.

Q: What does a p-value of 0.03 mean?
+ If there were no effect, data at least this extreme would turn up 3% of the time
- There is a 3% chance that the null hypothesis is true, given the data that was collected
- There is a 97% chance that the effect is real and would show up again in a second experiment
- The effect size is 3%
E: A p-value is computed assuming the null hypothesis is true. It isn't the probability that the null is true, and it says nothing about effect size.

Q: You test 20 independent hypotheses at significance level 0.05, and none of the effects is real. About how many "significant" results should you expect by chance?
= 1 ~ 0
E: $20 \times 0.05 = 1$. That's the multiple-testing trap, and why corrections like Bonferroni exist.

Q: The bootstrap estimates the uncertainty of a statistic by doing what?
+ Recomputing it on many resamples of the data, drawn with replacement
- Collecting new data until it stabilises
- Assuming the data is normally distributed
- Splitting the data into training and test sets
E: Resampling with replacement mimics drawing new samples from the population, using only the data you have.

Q: An A/B test is planned for two weeks. After three days the new version looks significantly better. Why is stopping now a mistake?
+ Stopping at the first significant look inflates false positives
- Three days is always too short for any test, however many users it has
- The effect will certainly reverse once the novelty of the new version wears off
- Significance can only be computed at the end, when all the data has arrived
E: "Peeking" gives chance many opportunities to cross the line. Either fix the sample size in advance, or use a sequential method designed for repeated looks.

Q: What does statistical power measure?
+ The probability of detecting an effect when it really exists
- The probability of a false positive when there is no effect to find
- The size of the effect
- How many users are in the test
E: Power is $1 - \beta$, where $\beta$ is the Type II (missed effect) rate. Small samples and small effects mean low power.

Q: The central limit theorem says that, for large $n$, the sample mean is approximately what?
+ Normally distributed, whatever the shape of the original distribution
- Exactly equal to the population mean, because the errors in a large sample cancel out
- Uniformly distributed
- Distributed like the original data, only shifted so that it's centred on the true mean
E: That's why normal-based confidence intervals work for averages of skewed data such as revenue per user. It needs the original distribution to have a finite variance.

Q: Two models are evaluated on the *same* 1,000 test examples. Which test compares their accuracy properly?
+ A paired test such as McNemar's, which looks at the examples where they disagree
- An unpaired two-sample t-test on the two accuracies
- Comparing the accuracies by eye
- A chi-squared test on the class counts
E: The errors are paired by example. McNemar's test uses the discordant pairs, which is far more sensitive than treating the two accuracies as independent samples.

Q: An A/B test increases click-through but also increases page load time and complaints. What are load time and complaints called in experiment design?
+ Guardrail metrics
- Primary metrics
- Novelty effects
- Confounders
E: Guardrails are metrics that must not get worse, even if the primary metric improves.

Q: A 95% confidence interval for a conversion rate is [2.1%, 2.9%]. Which interpretation is right?
+ The procedure that built it captures the true rate in 95% of repeated experiments
- There's a 95% probability the true rate is in this particular interval
- 95% of users convert between 2.1% and 2.9% of the time
- The rate will be in this interval 95% of days
E: The frequentist interval is a statement about the procedure's long-run coverage. (A Bayesian credible interval supports the more intuitive reading.)
:::

:::topic toolkit il-toolkit Data & engineering habits
Q: You build training features from a table that is overwritten every night with the latest values. What problem will this cause?
+ Leakage: training rows will see values from the future
- The model will train more slowly, because the data keeps changing
- Nothing, as long as the labels are correct and no rows are lost
- The features will have too many missing values for the model to learn from
E: Features must be point-in-time correct: computed only from data available at the moment the prediction would have been made.

Q: Which SQL feature computes a 7-day rolling average of spend per user without collapsing the rows?
+ A window function: `AVG(spend) OVER (PARTITION BY user_id ORDER BY day …)`
- `GROUP BY user_id` with `AVG(spend)`
- `DISTINCT`
- A `LEFT JOIN` of the table to itself on `user_id`, with no condition on the day
E: Window functions compute over related rows while keeping one output row per input row. With one row per user and day, the frame for 7 days is `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW`.

Q: A "country" column contains "UK", "U.K.", "United Kingdom" and "uk". What should you do before training?
+ Map them all to one value, with the same code at serving time
- Drop the column, because inconsistent values can't be trusted at all
- One-hot encode all four as separate categories, so no information is lost
- Leave it: models handle this automatically
E: Unnormalised categories split the signal across fake classes. Doing the cleaning in versioned code keeps training and serving consistent.

Q: Why put random seeds, the data version and the code commit in every experiment log?
+ So a result can be reproduced and explained later
- Because a fixed seed makes the model train faster and score higher
- To make the results look more professional to outside readers
- Because version control systems refuse to store a run without them
E: Without them, you can't tell whether a change in results came from your idea, the data, the code or plain chance.

Q: Which is the best test for a data pipeline?
+ Automatic checks on schema, ranges and null rates for every batch
- Visually checking a sample once
- Trusting the upstream team
- Training a model on each batch and looking at whether its accuracy has fallen
E: Data bugs are silent. Automated checks at the boundaries catch them before they poison a model.

Q: Splitting users into train and test by hashing the user id (rather than drawing rows at random) guarantees what?
+ A user's rows always land on the same side, so they can't leak
- Perfectly balanced classes, because the hash spreads users evenly
- A faster split
- That the test set holds exactly 20% of the rows, however active each user is
E: A deterministic hash split is stable across reruns and keeps all of a user's rows together, preventing the model from "recognising" test users.

Q: Labels from human annotators disagree on 15% of examples. What is a sensible first step?
+ Measure agreement, review the disagreements and clarify the labelling guidelines
- Remove all the disputed examples silently
- Train a bigger model
- Ignore it: deep networks are robust to label noise
E: Disagreement often comes from unclear guidelines. Fixing the definition improves every future label, not just the current batch.
:::

:::exercise
id: exam-il-softmax
title: A numerically stable softmax
--- prompt
Write `softmax(x)` for a 2-D NumPy array `x` (one row per example) that returns probabilities along each row. It must not overflow: `softmax(np.array([[1000.0, 1000.0]]))` must return `[[0.5, 0.5]]`.
--- starter
import numpy as np


def softmax(x):
    """Row-wise softmax of a 2-D array, without overflow."""
    # TODO
    return x
--- solution
import numpy as np


def softmax(x):
    """Row-wise softmax of a 2-D array, without overflow."""
    shifted = x - x.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)
--- tests
import numpy as np

x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
p = softmax(x)
assert p.shape == (2, 3)
assert np.allclose(p.sum(axis=1), 1.0)
assert np.allclose(p[1], 1 / 3)
assert np.allclose(p[0], np.exp([1, 2, 3]) / np.exp([1, 2, 3]).sum())
big = softmax(np.array([[1000.0, 1000.0], [-1000.0, 0.0]]))
assert np.all(np.isfinite(big)), 'subtract the row maximum before exponentiating'
assert np.allclose(big[0], [0.5, 0.5]) and np.allclose(big[1], [0.0, 1.0])
:::

:::exercise
id: exam-il-cosine
title: Cosine similarity between two sets of vectors
--- prompt
Write `cosine_matrix(A, B)` where `A` is `(n, d)` and `B` is `(m, d)`. Return the `(n, m)` matrix whose entry `[i, j]` is the cosine similarity of `A[i]` and `B[j]`. Use matrix operations, not Python loops. You may assume no row is all zeros.
--- starter
import numpy as np


def cosine_matrix(A, B):
    # TODO
    return np.zeros((len(A), len(B)))
--- solution
import numpy as np


def cosine_matrix(A, B):
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return A @ B.T
--- tests
import numpy as np

A = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
B = np.array([[2.0, 0.0], [0.0, -3.0]])
S = cosine_matrix(A, B)
assert S.shape == (3, 2)
assert np.allclose(S, [[1.0, 0.0], [1 / np.sqrt(2), -1 / np.sqrt(2)], [0.0, -1.0]])
rng = np.random.default_rng(0)
X, Y = rng.normal(size=(5, 7)), rng.normal(size=(4, 7))
expected = np.array([[x @ y / np.linalg.norm(x) / np.linalg.norm(y) for y in Y] for x in X])
assert np.allclose(cosine_matrix(X, Y), expected)
:::

:::exercise
id: exam-il-numgrad
title: A numerical gradient
--- prompt
Write `numerical_gradient(f, x, h=1e-5)`. Here `f` takes a 1-D NumPy array and returns a number, and the function should return the gradient of `f` at `x` using **central differences**, $\frac{f(x + h e_i) - f(x - h e_i)}{2h}$ for each coordinate $i$. Don't modify the caller's `x`.
--- starter
import numpy as np


def numerical_gradient(f, x, h=1e-5):
    # TODO
    return np.zeros_like(x)
--- solution
import numpy as np


def numerical_gradient(f, x, h=1e-5):
    x = np.array(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = h
        grad[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad
--- tests
import numpy as np

x = np.array([1.0, -2.0, 3.0])
original = x.copy()
g = numerical_gradient(lambda v: (v ** 2).sum(), x)
assert np.allclose(g, 2 * original, atol=1e-6)
assert np.array_equal(x, original), 'the input must not be changed'
g2 = numerical_gradient(lambda v: np.sin(v[0]) * v[1], np.array([0.5, 2.0]))
assert np.allclose(g2, [np.cos(0.5) * 2.0, np.sin(0.5)], atol=1e-6)
:::
