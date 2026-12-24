---
track: backward-pass
title: Backward Pass qualifying exam
minutes: 60
questions: 27
coding: 1
coding_points: 3
pass: 70
---
This is the track's qualifying exam. It covers the mathematics that theory papers assume, optimisation, learning theory, graphical models and information theory, research methods, and the PhD path itself. Most questions ask you to apply a result rather than recall it, so you have an hour. The coding task is an algorithm you should be able to write from its definition.

:::topic math bp-math-maturity Mathematical maturity
Q: Which statement is the negation of "for every $\varepsilon > 0$ there is an $N$ such that $|a_n - L| < \varepsilon$ for all $n \ge N$"?
+ There is an $\varepsilon > 0$ such that for every $N$ some $n \ge N$ has $|a_n - L| \ge \varepsilon$
- For every $\varepsilon > 0$ there is an $N$ such that $|a_n - L| \ge \varepsilon$ for all $n \ge N$
- There is an $\varepsilon > 0$ and an $N$ such that $|a_n - L| \ge \varepsilon$ for all $n \ge N$
- For every $\varepsilon > 0$ and every $N$, $|a_n - L| \ge \varepsilon$
E: Negating swaps "for every" and "there is", and negates the innermost condition. The negation says the sequence keeps coming back at least $\varepsilon$ away from $L$, however far along you go.

Q: The Robbins–Monro conditions on SGD step sizes are $\sum_t \eta_t = \infty$ and $\sum_t \eta_t^2 < \infty$. Which schedule satisfies both?
+ $\eta_t = 1/t$
- $\eta_t = 1/\sqrt{t}$
- $\eta_t = 0.01$
- $\eta_t = 1/t^2$
E: $\sum 1/t$ diverges and $\sum 1/t^2$ converges. With $1/\sqrt{t}$ the squares sum like $\sum 1/t$, which diverges; with $1/t^2$ the steps sum to a finite distance, so SGD may stop short of the minimum.

Q: What is the smallest Lipschitz constant of $f(x) = 3 \sin(2x)$ on the real line?
= 6
E: $|f'(x)| = 6|\cos 2x| \le 6$, with equality at $x = 0$. For a differentiable function, the smallest Lipschitz constant is the supremum of $|f'|$.

Q: $f$ is $L$-smooth. By the descent lemma, a gradient step $x^+ = x - \frac{1}{L}\nabla f(x)$ lowers $f$ by at least how much?
+ $\lVert \nabla f(x) \rVert^2 / (2L)$
- $\lVert \nabla f(x) \rVert / L$
- $L \lVert \nabla f(x) \rVert^2$
- Nothing can be guaranteed without convexity
E: Smoothness gives $f(y) \le f(x) + \nabla f(x)^\top (y - x) + \frac{L}{2}\lVert y - x \rVert^2$. Substituting the step gives the bound, and convexity isn't needed. Summing it over steps proves that gradient descent finds approximate stationary points.

Q: A map $T$ satisfies $\lVert T(x) - T(y) \rVert \le 0.5 \lVert x - y \rVert$ for all $x, y$. You iterate it 10 times from some starting point. By at least what factor has the distance to its fixed point shrunk?
= 1024
E: Each step at least halves the distance, so 10 steps shrink it by $2^{10} = 1024$. The Bellman operator in reinforcement learning is a contraction with factor $\gamma$, which is why value iteration converges.

Q: What does the universal approximation theorem for networks with one hidden layer guarantee?
+ For any continuous function on a compact set and any tolerance, some finite-width network approximates it within that tolerance
- A network of a given width can approximate every continuous function
- Gradient descent will find a network that approximates the function
- Networks generalise well from finite data
E: It says nothing about how wide the network must be, which can be exponential in the dimension, nor whether training finds the approximation, nor how much data it needs.

Q: For a symmetric matrix $A$, what is the maximum of $x^\top A x$ over unit vectors $x$?
+ The largest eigenvalue of $A$
- The largest diagonal entry of $A$
- The trace of $A$
- The largest singular value of $A$, always
E: This is the Rayleigh quotient. Its maximum is attained at the top eigenvector. The largest singular value would be the answer only if the largest eigenvalue in absolute value is positive.

Q: A symmetric positive definite matrix has largest eigenvalue 100 and smallest 0.01. What is its condition number?
= 10000
E: For a symmetric positive definite matrix, the condition number is the ratio of the largest to the smallest eigenvalue: $100 / 0.01 = 10^4$. Solving systems with it can lose about 4 digits of accuracy, and gradient descent on the matching quadratic is slow.

Q: When is $D_{KL}(P \parallel Q)$ infinite?
+ When $P$ gives positive probability to some event that $Q$ gives zero probability
- When $Q$ gives positive probability to some event that $P$ gives zero probability
- When $P$ and $Q$ have different means
- Never: the KL divergence is always finite
E: Then $P$ isn't absolutely continuous with respect to $Q$, so the density ratio $dP/dQ$ doesn't exist. Importance sampling with $Q$ as the proposal fails for the same reason.

Q: When may you move a gradient inside an expectation, $\nabla_\theta \mathbb{E}[f(X, \theta)] = \mathbb{E}[\nabla_\theta f(X, \theta)]$?
+ If $X$'s distribution doesn't depend on $\theta$ and an integrable function bounds the gradients
- Always, because expectation is linear and so is differentiation, whatever the distribution or function
- Only when $X$ is discrete
- Only when $f$ is convex
E: If the distribution depends on $\theta$, you need the reparameterisation trick or the score-function estimator instead. The bound on the gradients is what lets dominated convergence apply.

Q: You average $n$ independent values in $[0, 1]$. Hoeffding's inequality gives $P(|\bar X - \mu| \ge t) \le 2e^{-2nt^2}$. What is the smallest $n$ that guarantees the average is within 0.05 of $\mu$ with probability at least 95%?
= 738 ~ 1
E: Solve $2e^{-2n(0.05)^2} \le 0.05$: $n \ge \ln(40) / (2 \times 0.0025) \approx 737.8$, so $n = 738$.

Q: You need accuracy estimates for 1,000 models, all within $t$ of the truth at the same time, with probability 95%. What does the union bound do to the sample size Hoeffding requires for one model?
+ It replaces $\delta$ by $\delta / 1000$, which adds $\ln 1000$ to the numerator, so the sample size grows only with the logarithm of the number of models
- It multiplies the sample size by 1,000
- It multiplies the sample size by $\sqrt{1000}$
- It doesn't change it, because the models are evaluated on the same data
E: Logarithmic dependence on the number of hypotheses is why finite classes generalise, and why reusing a test set for many models gradually erodes its guarantees.

Q: The Johnson–Lindenstrauss lemma says $n$ points can be mapped into how many dimensions while keeping every pairwise distance within a factor $1 \pm \varepsilon$?
+ $O(\log n / \varepsilon^2)$, whatever their original dimension
- $O(n)$
- $O(d / \varepsilon)$, where $d$ is the original dimension
- $O(\sqrt{n})$
E: A random Gaussian projection achieves it with high probability. It is why random projections and sketches work for nearest-neighbour search and compression.

Q: Two unit vectors are drawn uniformly at random in 10,000 dimensions. What is their cosine similarity most likely to be close to?
+ About 0
- 0.5, halfway between 0 and 1
- 1, because both of them have the same length
- −1
E: In $d$ dimensions the cosine of two random unit vectors has standard deviation about $1/\sqrt{d}$, which is 0.01 here. Random high-dimensional vectors are almost orthogonal, which is why an embedding space can hold far more nearly orthogonal directions than it has dimensions.
:::

:::topic optimisation bp-optimization Optimisation
Q: Which function is convex on the whole real line?
+ $f(x) = e^x + |x|$
- $f(x) = \sin x$
- $f(x) = x^3$
- $f(x) = -x^2$
E: Sums of convex functions are convex, and both $e^x$ and $|x|$ are convex. The others have regions where they curve downwards.

Q: For a twice-differentiable function, what do $\mu$-strong convexity and $L$-smoothness say about its Hessian?
+ $\mu I \preceq \nabla^2 f(x) \preceq L I$ everywhere
- Its eigenvalues are exactly $\mu$ and $L$
- Its determinant lies between $\mu$ and $L$
- Its diagonal entries lie between $\mu$ and $L$
E: Curvature is at least $\mu$ in every direction and at most $L$. Their ratio $\kappa = L/\mu$ controls how fast first-order methods converge.

Q: The proximal operator of $\lambda |x|$ is soft thresholding. What is its value at $v = 3$ with $\lambda = 1$?
= 2
E: Soft thresholding moves $v$ towards zero by $\lambda$ and stops at zero: $\mathrm{sign}(v)\max(|v| - \lambda, 0) = 2$. At $v = 0.5$ it would give 0, which is how the lasso produces exact zeros.

Q: For a minimisation problem, what does weak duality guarantee?
+ Every value of the dual function is at most the optimal value
- The primal and dual optimal values are always equal, whether or not the problem is convex
- The dual problem is always easier to solve, because it has fewer constraints
- The dual problem has the same number of variables as the primal problem
E: So if a feasible point's value equals some dual value, the point is optimal. A matching primal–dual pair is a certificate of optimality. Many solvers stop when the duality gap is small enough.

Q: For a convex problem, what does Slater's condition, the existence of a strictly feasible point, guarantee?
+ Strong duality: the primal and dual optimal values are equal
- That the problem has exactly one solution, because the feasible set is bounded
- That gradient descent converges linearly
- That the problem is unconstrained
E: The KKT conditions then characterise the solutions. With strong duality, the multipliers have a meaning: each says how fast the optimal value would change if its constraint were loosened.

Q: In the dual of a support vector machine, which training points have non-zero multipliers $\alpha_i$?
+ The support vectors, which lie on or inside the margin
- All the training points, each in proportion to its distance from the margin
- Only the points that are misclassified, so none at all if the data is separable
- Points chosen at random during training
E: Complementary slackness forces $\alpha_i = 0$ for every point strictly outside the margin. The solution is a weighted sum of the support vectors alone, and in the dual the data appears only in inner products, which is where the kernel trick comes in.

Q: Gradient descent with step $1/L$ on a $\mu$-strongly convex, $L$-smooth function shrinks $f(x_t) - f^*$ by a factor of at most $1 - \mu/L$ per step. With $L/\mu = 100$, about how many steps does it take to shrink the error by a factor of $e$?
= 100 ~ 3
E: $(1 - 1/\kappa)^\kappa \approx e^{-1}$, so about $\kappa = 100$ steps. Each further factor of $e$ costs another 100 steps.

Q: Gradient descent runs on $f(x) = 2x^2$. Above what step size does it diverge?
= 0.5
E: A step multiplies $x$ by $1 - 4\eta$, which grows in size when $\eta > 2/4 = 0.5$. In general, gradient descent on a quadratic diverges for $\eta > 2/\lambda_{\max}$.

Q: With a constant step size, where does SGD end up on a strongly convex problem?
+ In a neighbourhood of the minimum whose size grows with the step size and the variance of the gradient noise
- Exactly at the minimum
- At a random point anywhere in the domain
- At the minimum, but only after an exponential number of steps
E: Decaying the step size, averaging the iterates, or larger batches shrink that neighbourhood. If the model can fit every example exactly, the noise vanishes at the minimum and a constant step converges.

Q: On $L$-smooth, $\mu$-strongly convex problems, gradient descent needs a number of steps proportional to $\kappa = L/\mu$. What does Nesterov's accelerated method need?
+ A number proportional to $\sqrt{\kappa}$
- A number proportional to $\kappa^2$
- A number proportional to $\log \kappa$
- The same number, but cheaper steps
E: Lower bounds show no method that uses only gradients can do better than $\sqrt{\kappa}$ in general. With $\kappa = 10^4$ that's the difference between about 10,000 and 100 steps per factor of $e$.

Q: What does Adam divide each parameter's update by?
+ The root of a running average of its squared gradients
- The norm of the whole gradient, which is the same for every parameter
- The number of steps taken so far, so that later updates are smaller
- The parameter's current value, so that large weights change slowly
E: A small constant is added, so that the division is safe when the average is near zero. Parameters with consistently large gradients take smaller steps and those with small gradients larger ones. Shampoo and Muon go further, using matrices rather than one number per parameter.

Q: At a critical point of a loss, the Hessian has eigenvalues 3, 1 and −0.5. What kind of point is it?
+ A saddle point
- A local minimum
- A local maximum
- A global minimum
E: A negative eigenvalue gives a direction in which the loss decreases. In high dimensions most critical points with high loss are saddles, and gradient methods with a little noise escape them.

Q: Why is pure Newton's method risky far from a minimum of a non-convex function?
+ It can jump to a saddle or a maximum instead
- It needs the third derivative, which is noisy far from a minimum of the function
- It converges too slowly
- It only works in one dimension
E: Each step goes to the stationary point of a local quadratic model, which is a minimum only where the Hessian is positive definite. Damping, trust regions and cubic regularisation keep its fast convergence near a minimum while making it safe elsewhere.

Q: How can you compute a Hessian–vector product $Hv$ for a network with a billion parameters without forming $H$?
+ Differentiate the scalar $\nabla f(\theta)^\top v$ with respect to $\theta$
- Compute $H$ column by column and multiply
- Approximate $H$ by the identity, which is exact once the loss is close to its minimum
- It cannot be done for networks that large, because $H$ has a billion rows
E: This is called Pearlmutter's trick, and it costs about as much as two gradient computations. Hessian–vector products power conjugate-gradient Newton methods and estimates of the sharpness of the loss.
:::

:::topic theory bp-learning-theory Learning theory
Q: What does the empirical Rademacher complexity of a function class measure?
+ How well functions in the class can correlate with random ±1 labels on the sample
- The number of functions in the class
- The training error of the best function in the class
- How long training takes
E: A class that can fit random noise on these inputs can also fit noise in real labels, so a low complexity means the training error is a reliable estimate of the test error.

Q: By Massart's lemma, a class of $N$ functions with values in $[-1, 1]$ has Rademacher complexity at most $\sqrt{2 \ln N / n}$ on $n$ points. With $N = 10^6$ and $n = 10^4$, what is that bound?
= 0.0526 ~ 0.001
E: $\sqrt{2 \times 13.82 / 10^4} \approx 0.0526$. A million hypotheses cost only $\ln 10^6 \approx 13.8$ inside the square root.

Q: Why can margin bounds for linear classifiers ignore the number of input features?
+ They depend on the size of the data relative to the margin
- Linear classifiers always have fewer features than training examples
- They assume the features are independent, so their errors cancel out
- They only apply in two dimensions, where a margin can be drawn
E: That ratio bounds the norm of the weights, and the number of dimensions doesn't appear. That's why kernel methods with infinitely many features can still generalise when they separate the data with a large margin.

Q: Why are norm-based generalisation bounds for deep networks usually vacuous?
+ They multiply the layers' norms, which gives a bound above 1
- Deep networks don't generalise, so no honest bound on their error could be small
- The bounds only apply to linear models
- They need the test set to compute
E: An error rate can't exceed 1, so a bound above 1 says nothing. Real networks generalise well, so the bounds are loose, not wrong. That gap motivated PAC-Bayes and compression-based bounds for deep networks.

Q: Which condition makes a function $k(x, x')$ a valid kernel?
+ Its matrix on any finite set of points is positive semidefinite
- It is non-negative for all inputs, so that it can be read as a similarity score
- It equals 1 when $x = x'$, so that each point is perfectly similar to itself
- It is differentiable
E: The matrix has entries $k(x_i, x_j)$, and it must be symmetric too. That's exactly when $k$ is an inner product of some feature map. Sums, products and positive multiples of kernels are kernels.

Q: What does the representer theorem say about regularised empirical risk minimisation in an RKHS?
+ The solution is a weighted sum of kernels at the training points
- The solution is a linear function of the raw inputs, whichever kernel is used
- The solution can't be computed when the kernel has infinitely many features
- The solution interpolates the training data exactly, however noisy it is
E: So $f(x) = \sum_i \alpha_i k(x_i, x)$, and an infinite-dimensional problem becomes an $n$-dimensional one. For kernel ridge regression the weights are $\alpha = (K + \lambda I)^{-1} y$.

Q: Why does exact kernel ridge regression scale badly with the number of training examples $n$?
+ Solving with the $n \times n$ kernel matrix costs $O(n^3)$ time and $O(n^2)$ memory
- It needs a GPU for every training point
- The kernel must be recomputed after every prediction
- It only works for $n < 1000$
E: Random features and Nyström approximations replace the kernel matrix with a low-rank one, making the cost roughly linear in $n$.

Q: As the length-scale of an RBF kernel shrinks towards zero, what does kernel ridge regression do?
+ It memorises the training points and predicts about 0 elsewhere
- It becomes linear regression
- It predicts the mean of the training labels everywhere
- Nothing changes, because the kernel is normalised to 1 at zero distance whatever its length-scale
E: The kernel matrix approaches the identity. A tiny length-scale means every point is unrelated to every other. A huge one makes all points look alike. Both extremes generalise badly.

Q: In a PAC-Bayes bound, what measures the complexity of what was learned?
+ How far the learned distribution over models is from the prior
- The number of parameters, including those that training has set to zero
- The VC dimension of the class of models, whatever the training data was
- The training loss
E: It's the KL divergence between the posterior the learner outputs and a prior chosen before seeing the data. Posteriors that stay close to the prior, or that are spread wide around a flat minimum, get tight bounds. Dziugaite and Roy (2017) used this to give non-vacuous bounds for networks with far more parameters than training examples.

Q: An algorithm is uniformly stable with constant $\beta$: replacing any one training example changes its loss on any point by at most $\beta$. What does that imply?
+ Its expected generalisation gap is at most $\beta$
- Its training error is at most $\beta$
- It needs at most $1/\beta$ examples
- It always finds the global minimum
E: Ridge regression and SGD run for a limited number of steps are stable with $\beta = O(1/n)$, which gives bounds that look at the algorithm rather than the whole function class.

Q: In the infinite-width limit with the NTK parameterisation, how does a network trained by gradient descent with a small learning rate behave?
+ Like its linearisation around the initialisation
- Its features change a lot, more than in a narrow network
- It fails to train at all, because its gradients vanish
- It becomes a linear model of the raw inputs, whatever its activation
E: The tangent kernel stays fixed, and training amounts to kernel regression with it. Because the kernel is fixed, the network doesn't learn features in this regime, which is the main reason the NTK is an incomplete account of deep learning.

Q: In the kernel regime, which parts of the target function are learned fastest?
+ The components along the kernel's top eigenfunctions
- The highest-frequency components, because they have the largest gradients
- All components at the same rate
- Components in random order
E: These are usually smooth and low-frequency. Gradient descent on kernel regression reduces the error along each eigenfunction at a rate set by its eigenvalue. This is called spectral bias.

Q: What does the maximal update parameterisation (μP) make possible in practice?
+ Tuning a small model and reusing its learning rate on a wide one
- Training without any learning rate, because each layer sets its own step
- Training infinitely wide networks exactly
- Removing the need for normalisation layers, because activations never grow
E: The best values of such hyperparameters stay stable as width grows. μP chooses each layer's initialisation, multiplier and learning rate so that features move by the same amount at every width, keeping networks out of the lazy regime as they grow.

Q: One explanation of grokking, where a network generalises long after it has memorised its training set, is what?
+ A slow move from memorising to learning features
- A bug in the evaluation code that hides the early progress
- The learning rate rising during training until it escapes a minimum
- The test set leaking into training, a few examples at a time
E: The memorising phase is lazy and kernel-like, and weight decay often helps the network to leave it. Training starting far in the lazy regime, for example with large initial weights, delays the transition and makes the jump sharper.
:::

:::topic graphical bp-graphical-models Graphical models and information
Q: A Bayesian network over 5 binary variables is the chain $A \to B \to C \to D \to E$. How many free parameters does it need?
= 9
E: One for $P(A)$, then two for each of the four conditionals: $1 + 4 \times 2 = 9$. The full joint distribution needs $2^5 - 1 = 31$.

Q: In the graph $A \to C \leftarrow B$, which statement is true?
+ $A$ and $B$ are independent, but become dependent once you condition on $C$
- $A$ and $B$ are dependent, but become independent once you condition on $C$
- $A$ and $B$ are always independent
- $A$ and $B$ are always dependent
E: $C$ is a collider. Conditioning on it opens the path between its causes, which is the effect called explaining away.

Q: In a Bayesian network, what is a node's Markov blanket?
+ Its parents, its children and its children's other parents
- Its parents only
- Its parents and children only
- Every node it is connected to by any path
E: Given its Markov blanket, a node is independent of everything else in the network. Gibbs sampling only needs to look at the blanket to resample a node.

Q: What does the Hammersley–Clifford theorem say?
+ A positive distribution fits an undirected graph exactly when it factorises over its cliques
- Every distribution can be represented by a tree
- Directed and undirected graphs can represent the same independence properties, so each can be turned into the other
- Inference on undirected graphs is always tractable
E: Fitting the graph means having the independence properties it encodes, and the distribution has to be strictly positive. The theorem ties the two views of an undirected model together: separation in the graph and the form of the factorisation.

Q: Why is maximum likelihood learning of a Markov random field hard?
+ Every gradient step needs inference under the model
- The model has no parameters, so there is nothing for a gradient to change
- The likelihood is always convex, so it has many solutions
- The potentials must be integers
E: The gradient of the log partition function is an expectation under the model, which usually has to be estimated by sampling. Contrastive divergence, pseudo-likelihood and score matching are ways of avoiding the partition function or approximating its gradient cheaply.

Q: The cost of exact inference by variable elimination grows exponentially in what?
+ The number of variables in the largest factor
- The number of variables, whatever the graph looks like
- The number of edges, because each one adds a potential
- The number of observed variables, which all have to be summed over
E: For the best elimination order, that number is set by the graph's treewidth. Chains and trees have treewidth 1, so inference is cheap. A grid of $n \times n$ variables has treewidth $n$, which is why exact inference on large grids is hopeless.

Q: What does the Viterbi algorithm compute for a hidden Markov model?
+ The single most likely sequence of hidden states
- The probability of the observations
- The marginal probability of each hidden state, given all the observations
- The model's transition probabilities
E: It uses dynamic programming with a maximum in place of the sum. The forward algorithm sums over paths to get the likelihood; Viterbi maximises over them. Both cost $O(TK^2)$ for $T$ steps and $K$ states.

Q: What is true of loopy belief propagation on graphs with cycles?
+ It may not converge or be exact, but it often works well
- It always converges to the exact marginals, given enough iterations
- It cannot be run on graphs with cycles
- It is the same as the junction tree algorithm, which handles cycles exactly
E: Decoding error-correcting codes is its best-known success. Its fixed points correspond to stationary points of the Bethe free energy, which helps explain when it works.

Q: What does each iteration of the EM algorithm guarantee?
+ The log-likelihood never decreases
- The global maximum of the likelihood is found
- The log-likelihood increases by a fixed amount
- The number of clusters is chosen correctly
E: Each step maximises a lower bound that touches the likelihood at the current parameters. EM is coordinate ascent on the evidence lower bound. It can still converge to a poor local maximum, so it is usually run from several starting points.

Q: Why can maximum likelihood for a Gaussian mixture go badly wrong?
+ A component can shrink onto one point, so the likelihood grows without limit
- The likelihood is bounded above by 1, so the optimiser stops before it has fitted the data
- Gaussian mixtures can only have two components
- The EM updates have no closed form
E: The likelihood grows because the component's variance approaches zero. A floor on the variances, a prior on them, or restarting collapsed components avoids this degenerate solution.

Q: What is the entropy, in bits, of a fair 8-sided die?
= 3
E: $\log_2 8 = 3$ bits. Eight equally likely outcomes need 3 binary digits to label.

Q: A language model's cross-entropy on some text is 0.9 bits per character. Roughly how many bits would arithmetic coding with this model need to compress 1,000 characters of that text?
= 900 ~ 5
E: Arithmetic coding gets within a couple of bits of the model's total cross-entropy, $0.9 \times 1000 = 900$ bits. That's why a better language model is a better compressor.

Q: For a Markov chain $X \to Y \to Z$, what does the data processing inequality say?
+ $I(X; Z) \le I(X; Y)$
- $I(X; Z) \ge I(X; Y)$: processing can bring out more information
- $I(X; Y) = I(Y; Z)$: each step loses the same amount
- $H(Z) \le H(X)$
E: Processing $Y$ can't create information about $X$. No feature extractor can add information about the label that wasn't in the input. It can only make that information easier to use.

Q: Fitting an approximation $q$ to a distribution $p$ with two well-separated modes, how does minimising $D_{KL}(q \parallel p)$ behave compared with minimising $D_{KL}(p \parallel q)$?
+ It locks onto one mode, while the other covers both
- It covers both modes, while the other locks onto one
- The two give the same answer, because KL divergence is symmetric
- It always places $q$ between the modes, while the other picks one
E: Minimising $D_{KL}(q \parallel p)$ is mode-seeking, and minimising $D_{KL}(p \parallel q)$ is mass-covering. $D_{KL}(q \parallel p)$ heavily penalises $q$ for putting mass where $p$ has little, so $q$ stays inside one mode. Variational inference uses this direction, which is one reason it underestimates uncertainty.
:::

:::topic research bp-research-methods Research methods
Q: Why set kill criteria before starting a research project?
+ Deciding early what would make you stop protects you from sunk costs
- Funding agencies require them
- It guarantees the project will succeed, because weak ideas are dropped before they start
- It lets you skip pilot experiments
E: It also stops you moving the goalposts later. A pilot plus a clear stopping rule makes a project a cheap, bounded bet rather than an open-ended commitment.

Q: What is backward and forward snowballing in a literature search?
+ Following a paper's references (backward) and the later papers that cite it (forward)
- Searching first with broad keywords and then narrow ones
- Reading the newest papers first and then the oldest
- Asking the authors for their reading lists
E: Snowballing from a few strong seed papers finds work that keyword searches miss, especially when terminology varies between fields.

Q: An AI research assistant gives you a list of relevant papers with summaries. What must you do before citing any of them?
+ Find and read each paper yourself
- Nothing, if the assistant cites a DOI
- Check the titles sound right
- Cite them all, with a note that an AI found them
E: Assistants can invent plausible references or misstate what a paper says. Invented references in submitted papers have led to desk rejections and retractions. You are responsible for every citation.

Q: A model gets 80% accuracy on 1,000 independent test questions. What is the standard error of that accuracy, in percentage points?
= 1.26 ~ 0.03
E: $\sqrt{0.8 \times 0.2 / 1000} \approx 0.0126$, so about 1.26 points. Two models within a point or two of each other on this test can't be told apart from this alone.

Q: Test questions come in groups that share a reading passage. If you treat them as independent, what happens to the standard error?
+ It comes out too small
- It comes out too large, since there are fewer groups than questions
- It is unaffected, because the average score stays the same
- It becomes zero, because the groups cancel out
E: Questions in a group are correlated, and clustered standard errors account for that. The effective sample size is closer to the number of passages than the number of questions when questions on a passage behave alike.

Q: Two models are evaluated on the same test questions. Why compare them with a paired test rather than comparing their two accuracies independently?
+ Both models share the hard questions, and pairing cancels that variation
- Paired tests always give smaller p-values, whatever the data, so they find more differences
- Independent comparisons need more models
- Pairing removes the need for a test set
E: Real differences are then far easier to detect. The paired bootstrap resamples questions and recomputes the difference on each resample, which handles any metric.

Q: Why should a paper report how much tuning each method received?
+ The best of many runs is biased upwards, so more tuning looks better
- Reviewers need it to reproduce the hardware, down to the number of GPUs
- Tuning budgets determine the learning rate, which sets how long training takes
- It is required only for theory papers
E: Comparing at equal budgets removes that bias. Expected validation performance curves show each method's expected best score as a function of the number of tuning trials.

Q: What is the "garden of forking paths"?
+ Making analysis choices after seeing the data
- Running a training script with too many random seeds to compare
- Using too many datasets for a single paper to describe
- Splitting a test set into several parts, one for each model
E: Even without deliberately searching for significance, this inflates false positives, because different data would have led to different choices. Gelman and Loken (2014) named it. Preregistering the analysis, or clearly labelling analyses as exploratory, are the remedies.

Q: A new method beats a baseline on 3 of 5 datasets, by margins within the seed-to-seed noise. Which claim is justified?
+ The method performs comparably to the baseline on these datasets
- The method is better than the baseline
- The method is better on 60% of tasks in general
- The baseline is broken
E: Claims should be no stronger than the evidence. With intervals that include zero, "comparable" is the honest summary.

Q: Which sentence in a submission breaks double-blind review?
+ "In our previous work [12], we showed that the method converges."
- "Prior work [12] showed that the method converges."
- "We build on the method of [12]."
- "Our code will be released after review."
E: Refer to your own published work in the third person, as you would anyone else's.

Q: In the NeurIPS 2014 consistency experiment, two independent committees reviewed the same set of submissions. What did they find?
+ About half of the papers accepted by one committee were rejected by the other
- The committees agreed on almost every paper
- The committees disagreed on almost every paper
- Only the rejected papers differed
E: The 2021 repeat found much the same. Review is noisy near the acceptance threshold, so a rejection there says little about a paper's quality.

Q: As a reviewer, may you paste a submission into a public chatbot to help summarise it?
+ No: submissions are confidential
- Yes, if you check the summary yourself before using it
- Yes, if it's already on arXiv
- Yes, but only the abstract
E: Most venues forbid sharing submissions with outside services. Check each venue's current policy on language models, and assume confidentiality covers the whole submission.

Q: What is a model card?
+ A short document on a model's uses, data, test results and limits
- The licence file in a model repository, which says who may use the model
- A list of the model's hyperparameters, so that others can train it again
- A diagram of the architecture
E: It covers the intended uses, the training data, evaluation results including on different groups, and known limitations. Datasheets do the same job for datasets. Both help others judge whether a model or dataset fits their purpose.

Q: You set every random seed, yet a training run on a GPU gives slightly different results each time. Why?
+ Some GPU kernels add numbers in a different order each time
- The seeds are ignored on GPUs, which create their own random numbers
- The data loader always shuffles differently, whatever the seed is
- GPUs have random rounding errors in every operation they carry out
E: Floating-point addition isn't associative, so the order changes the result slightly. Frameworks offer deterministic modes at some cost in speed. Report results over several seeds rather than relying on bitwise reproducibility.
:::

:::topic phd bp-phd-path The PhD path
Q: What does a PhD mainly train you to do?
+ Find open problems, and produce new knowledge about them
- Pass advanced courses, so that you know more of the field than any single expert does
- Teach undergraduate classes
- Build production systems
E: The new knowledge has to convince other experts. Courses and teaching are usually part of it, but the degree is awarded for an original contribution to knowledge.

Q: How does a typical UK PhD in machine learning differ from a typical US one?
+ The UK PhD is shorter and starts on research sooner
- The UK PhD is usually longer, because it starts with two years of courses
- The US PhD has no coursework, because students arrive with a master's
- They are the same everywhere
E: A UK PhD usually takes 3 to 4 years, often after a master's. A US one usually takes 5 to 6, with coursework and a qualifying stage first. Doctoral training centres in the UK add a taught first year. Details vary, so check each programme.

Q: In much of continental Europe, how is a PhD student in machine learning typically funded?
+ As an employee with a salary
- By paying tuition fees out of a student loan
- By teaching full-time at the university
- Only by industry sponsors, who own the thesis
E: The salary comes from a research contract, often tied to a funded project. Being an employee usually brings pension contributions and the other rights of a job, but the project's topic may be fixed in advance.

Q: Why can a PhD be a poor investment in purely financial terms even if it raises your later salary?
+ Years of lower income come first, and the extra pay comes late
- PhD holders always earn less
- Stipends are taxed more heavily than salaries, which cancels out any later gain
- Employers don't value doctorates
E: Money that comes later is also worth less today, so the gain must be large and long-lasting to make up for the lean years. In net present value terms, the answer depends on the field, the country and the alternatives. Most people who do a PhD do it for the work, not the return.

Q: In the deferred acceptance (Gale–Shapley) algorithm with students proposing to advisors, what is guaranteed?
+ The result is the best stable matching for the students
- Every student gets their first choice
- The result is the best stable matching for the advisors, who make the final choice
- The result may be unstable if there are more students than places
E: Stable means that no student and advisor would both rather be matched to each other. The side that proposes does best among stable matchings. Medical residency matches use a version of this algorithm.

Q: What is a US qualifying exam ("quals") usually for?
+ Checking that a student is ready for the dissertation
- Admitting students to the PhD programme from a list of applicants
- Defending the finished thesis in front of two external examiners
- Choosing the student's advisor, based on the marks in each subject
E: It checks breadth of knowledge and readiness for research. Formats vary a lot: written exams, oral exams, or a research presentation. Some programmes have replaced exams with a research milestone.

Q: What is a viva in the UK?
+ An oral examination of the finished thesis by two examiners
- A public lecture given in the first year, after which the student chooses a topic
- The interview for admission
- A review of the student's teaching
E: One examiner is internal and one external, and the result can be a pass, corrections or resubmission. It is usually private and can last several hours. Minor corrections are the most common outcome.

Q: What is the most informative way to learn what working with a prospective advisor is like?
+ Talk privately with their current and former students
- Read their most cited paper
- Count their publications
- Look at their university's ranking
E: Ask how often students meet the advisor, how authorship is decided, how long PhDs take and where students go afterwards.

Q: In machine learning papers, what does the last author position usually signal?
+ The senior author, who often supervised the work
- The person who contributed least, because authors are listed by effort
- The alphabetically last author
- The corresponding author, who always answers questions about it
E: It's often the advisor or the head of the lab. The first author usually did most of the work. Many papers now mark equal contributions, and some list authors alphabetically.

Q: A researcher's papers have 50, 20, 9, 4, 4 and 2 citations. What is their h-index?
= 4
E: The h-index is the largest $h$ such that $h$ papers have at least $h$ citations each. Five papers have at least 4 citations, which is enough for $h = 4$, but only three have at least 5, so $h = 5$ fails.

Q: A paper has a 25% chance of acceptance at each submission, independently. What is the chance it is accepted within 3 submissions?
= 0.578 ~ 0.005
E: $1 - 0.75^3 \approx 0.578$. Because review is noisy, resubmitting an improved paper is normal, but each round costs months.

Q: Does posting a preprint on arXiv break double-blind review at most machine learning conferences?
+ No, most allow it
- Yes, always, because reviewers could find it
- Only if the preprint lists the authors
- Only for journal submissions
E: Most conferences allow preprints, though some restrict promoting them during review. Reviewers are asked not to search for the authors. Policies have changed over the years, so read the current call for papers.

Q: A simple career model says that each year 10% of postdocs move to industry, 15% get faculty jobs and the rest stay postdocs. What is the expected number of years spent as a postdoc?
= 4
E: 25% leave each year, so the time spent is geometric with mean $1 / 0.25 = 4$ years.
:::

:::exercise
id: exam-bp-forward
title: The forward algorithm
--- prompt
A hidden Markov model has initial probabilities `pi` (length $K$), transition matrix `A` (`A[i, j]` is the probability of moving from state `i` to state `j`) and emission matrix `B` (`B[i, o]` is the probability that state `i` emits symbol `o`). Write `log_likelihood(pi, A, B, obs)`, which returns the natural log of the probability of the list of symbols `obs`.

Use the forward algorithm, and rescale the forward vector to sum to 1 at every step, adding the log of each scale factor, so that long sequences don't underflow.
--- starter
import numpy as np


def log_likelihood(pi, A, B, obs):
    # TODO
    return float(np.sum(np.log(B[:, obs].max(axis=0))))
--- solution
import numpy as np


def log_likelihood(pi, A, B, obs):
    alpha = pi * B[:, obs[0]]
    total = 0.0
    for t in range(len(obs)):
        if t > 0:
            alpha = (alpha @ A) * B[:, obs[t]]
        c = alpha.sum()
        alpha = alpha / c
        total += np.log(c)
    return float(total)
--- tests
import itertools
import numpy as np

pi = np.array([0.6, 0.4])
A = np.array([[0.7, 0.3], [0.2, 0.8]])
B = np.array([[0.9, 0.1], [0.3, 0.7]])
obs = [0, 1, 1, 0]
brute = 0.0
for s in itertools.product(range(2), repeat=len(obs)):
    p = pi[s[0]] * B[s[0], obs[0]]
    for t in range(1, len(obs)):
        p *= A[s[t - 1], s[t]] * B[s[t], obs[t]]
    brute += p
assert np.isclose(log_likelihood(pi, A, B, obs), np.log(brute)), 'it must match summing over every sequence of states'
assert np.isclose(log_likelihood(pi, A, B, [1]), np.log(0.6 * 0.1 + 0.4 * 0.7)), 'one symbol: sum over the starting state'
ll = log_likelihood(pi, A, B, [0, 1] * 1000)
assert np.isfinite(ll) and ll < -500, 'a long sequence must not underflow'
:::

:::exercise
id: exam-bp-power
title: Power iteration
--- prompt
Write `top_eigen(A, iters=500)` for a symmetric matrix `A` whose eigenvalue of largest absolute value is positive and well separated. Start from the vector `np.random.default_rng(0).normal(size=len(A))`, and repeat `iters` times: multiply by `A` and normalise to unit length. Return the Rayleigh quotient $v^\top A v$ and the unit vector $v$.
--- starter
import numpy as np


def top_eigen(A, iters=500):
    # TODO
    v = np.ones(len(A)) / np.sqrt(len(A))
    return float(np.trace(A)), v
--- solution
import numpy as np


def top_eigen(A, iters=500):
    v = np.random.default_rng(0).normal(size=len(A))
    for _ in range(iters):
        v = A @ v
        v = v / np.linalg.norm(v)
    return float(v @ A @ v), v
--- tests
import numpy as np

rng = np.random.default_rng(1)
Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
A = Q @ np.diag([5.0, 2.0, 1.0, -1.0, 0.5]) @ Q.T
lam, v = top_eigen(A)
assert np.isclose(lam, 5.0, atol=1e-6), 'the largest eigenvalue is 5'
assert np.isclose(np.linalg.norm(v), 1.0), 'return a unit vector'
assert np.isclose(abs(v @ Q[:, 0]), 1.0, atol=1e-6), 'v must point along the top eigenvector'
assert np.allclose(A @ v, lam * v, atol=1e-5), 'A v = lambda v'
:::

:::exercise
id: exam-bp-lasso
title: The lasso by proximal gradient
--- prompt
Write `lasso(X, y, lam, steps=1000)`, which minimises
$$\frac{1}{2n}\lVert Xw - y \rVert^2 + \lambda \lVert w \rVert_1$$
by proximal gradient descent (ISTA). Let $L$ be the largest eigenvalue of $X^\top X / n$. Start from $w = 0$ and repeat `steps` times: take a gradient step of size $1/L$ on the squared loss, then apply soft thresholding with threshold $\lambda / L$, where soft thresholding maps $v$ to $\mathrm{sign}(v)\max(|v| - t, 0)$.
--- starter
import numpy as np


def lasso(X, y, lam, steps=1000):
    # TODO
    n = len(y)
    L = np.linalg.eigvalsh(X.T @ X / n).max()
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w = w - X.T @ (X @ w - y) / n / L
    return w
--- solution
import numpy as np


def lasso(X, y, lam, steps=1000):
    n = len(y)
    L = np.linalg.eigvalsh(X.T @ X / n).max()
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        v = w - X.T @ (X @ w - y) / n / L
        w = np.sign(v) * np.maximum(np.abs(v) - lam / L, 0.0)
    return w
--- tests
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 10))
y = X @ np.array([3.0, -2.0, 0, 0, 1.5, 0, 0, 0, 0, 0]) + rng.normal(0, 0.5, 200)
w = lasso(X, y, 0.1, steps=2000)
g = X.T @ (X @ w - y) / 200
nz = np.abs(w) > 1e-8
assert 3 <= nz.sum() < 10, 'the L1 penalty sets some weights exactly to zero'
assert np.allclose(g[nz], -0.1 * np.sign(w[nz]), atol=1e-4), 'optimality: a non-zero weight has gradient -lambda * sign(w)'
assert np.all(np.abs(g[~nz]) <= 0.1 + 1e-4), 'optimality: a zero weight has |gradient| at most lambda'
assert np.allclose(lasso(X, y, 100.0, steps=50), 0), 'a huge penalty sets every weight to zero'
:::
