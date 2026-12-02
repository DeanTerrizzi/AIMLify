---
track: latent-space
title: Latent Space exam
minutes: 45
questions: 27
coding: 1
coding_points: 3
pass: 70
---
This exam covers the research frontier: learning theory, Bayesian methods, transformers in depth, generative models, reinforcement learning, post-training and alignment, interpretability, and research practice. It's the hardest of the five. Questions favour understanding *why* methods work over remembering their names.

:::topic theory ls-theory Learning theory
Q: In classical learning theory, what does the VC dimension of a hypothesis class measure?
+ The largest number of points the class can shatter, that is, label in every possible way
- The number of parameters in the model
- The training error of the best hypothesis
- The dimension of the input space
E: VC dimension captures capacity: linear classifiers in $\R^d$ have VC dimension $d + 1$. Generalisation bounds grow with it.

Q: In the double descent curve, where does test error peak?
+ Near the interpolation threshold, where the model has just enough capacity to fit the training data exactly
- At the smallest model size
- At the largest model size
- Exactly where training error is highest
E: At the threshold there is essentially one way to fit the data, and it's very sensitive to noise. Past it, many solutions fit, and the training algorithm picks a smooth one.

Q: Why does test error fall again in the heavily overparameterised regime?
+ Among the many models that fit the data, gradient descent tends to find low-norm, smoother ones
- The training error goes back up
- Larger models stop fitting the noise entirely
- The test set becomes easier
E: Implicit regularisation: the optimiser's bias towards simple solutions keeps interpolating models from fitting noise wildly.

Q: Gradient descent on an underdetermined least-squares problem, started from zero, converges to which solution?
+ The minimum-norm solution that fits the data exactly
- A random solution
- The solution with the most zero weights
- No solution: it diverges
E: Starting at zero, updates stay in the row space of the data matrix, which picks out the minimum-$\ell_2$-norm interpolator.

Q: A classical generalisation bound for a finite hypothesis class $H$ scales with what?
+ $\sqrt{\log|H| / n}$: more hypotheses hurt only logarithmically, more data helps like $1/\sqrt{n}$
- $|H| / n$
- $n / \log|H|$
- It doesn't depend on $n$
E: Hoeffding plus a union bound over $H$ gives a gap of order $\sqrt{(\log|H| + \log(1/\delta))/n}$.

Q: What is the "edge of stability" phenomenon in neural network training?
+ The loss's sharpness rises until it hovers around $2/\eta$, and training keeps making progress even though classical theory predicts instability there
- Training is stable only with tiny learning rates
- Weights grow exponentially until training stops
- The network's edges are removed by pruning
E: Gradient descent self-regulates the curvature near the stability limit set by the learning rate, a behaviour classical analysis didn't predict.

Q: Why is it puzzling, from the classical point of view, that large neural networks generalise well?
+ They can fit random labels perfectly, so capacity-based bounds are vacuous, yet they generalise on real data
- They have too few parameters
- Their training error is always high
- They never fit the training data
E: The same network that memorises random labels learns generalisable patterns from real ones, so explanations must involve the data and the optimiser, not capacity alone.
:::

:::topic probabilistic ls-probabilistic Probabilistic & Bayesian ML
Q: With a Beta(2, 2) prior on a coin's heads probability and 8 heads out of 10 flips, what is the posterior?
+ Beta(10, 4)
- Beta(8, 2)
- Beta(2, 2)
- Beta(10, 10)
E: The Beta prior is conjugate to the binomial: add the heads to $\alpha$ and the tails to $\beta$, giving Beta(2 + 8, 2 + 2).

Q: What is the mean of the Beta(10, 4) posterior?
= 10/14 ~ 0.001
E: The mean of Beta($\alpha$, $\beta$) is $\frac{\alpha}{\alpha + \beta} = \frac{10}{14} \approx 0.714$, pulled from the MLE of 0.8 towards the prior's 0.5.

Q: MAP estimation with a Gaussian prior on the weights is equivalent to what?
+ L2-regularised (ridge) maximum likelihood
- L1 regularisation
- Plain maximum likelihood
- Dropout
E: The log of a Gaussian prior is $-\lVert w\rVert^2 / 2\sigma^2$ plus a constant: exactly an L2 penalty.

Q: Which kind of uncertainty can more data reduce?
+ Epistemic uncertainty, the model's uncertainty about its own parameters
- Aleatoric uncertainty, the noise inherent in the data
- Both equally
- Neither
E: Aleatoric noise (a fair die's outcome, sensor noise) remains however much data you collect. Epistemic uncertainty shrinks as evidence accumulates.

Q: What problem do MCMC methods such as Metropolis–Hastings solve?
+ Drawing samples from a posterior known only up to its normalising constant
- Finding the posterior's mode quickly
- Computing exact gradients
- Training neural networks faster
E: Acceptance ratios only need ratios of densities, so the intractable normalising constant cancels.

Q: What is the reparameterisation trick?
+ Writing a random sample as a deterministic function of the parameters plus independent noise, such as $z = \mu + \sigma\epsilon$, so gradients can flow through sampling
- Changing the units of the parameters
- Resampling the training data
- Replacing the prior with a uniform one
E: It's what makes VAEs and many variational methods trainable with ordinary backpropagation.

Q: A Gaussian process regression with $n$ training points costs what to fit exactly?
+ $O(n^3)$, from inverting (or factorising) an $n \times n$ kernel matrix
- $O(n)$
- $O(n \log n)$
- $O(1)$
E: The cubic cost limits exact GPs to a few thousand points without approximations such as inducing points.

Q: In Bayesian optimisation, what does the acquisition function balance?
+ Exploring where the model is uncertain against exploiting where it predicts good values
- Training speed against model size
- Bias against variance
- Precision against recall
E: Functions like expected improvement pick the next hyperparameters to try where the potential gain, given the uncertainty, is highest.
:::

:::topic transformers ls-transformers Transformers in depth
Q: Roughly how many parameters does one standard transformer block with model width $d$ have (attention plus a 4× MLP, ignoring biases and norms)?
+ $12d^2$
- $4d^2$
- $8d^2$
- $16d^2$
E: Attention has four $d \times d$ projections ($4d^2$), and the MLP has two $d \times 4d$ matrices ($8d^2$): $12d^2$ in total.

Q: A model has 32 layers with $d = 4096$. Using $12d^2$ per layer, roughly how many parameters are in the layers, in billions?
= 32*12*4096^2/1e9 ~ 2%
E: $32 \times 12 \times 4096^2 \approx 6.4 \times 10^9$. With embeddings, that's roughly a 7B model.

Q: What does the Chinchilla scaling result say about compute-optimal training?
+ Grow parameters and training tokens together, at roughly 20 tokens per parameter
- Train the largest model your hardware can hold for one epoch
- Use 1 token per parameter
- Data matters more than parameters, without limit
E: Many earlier large models were undertrained. For a fixed compute budget, a smaller model trained on more tokens did better.

Q: Why might a company train a model on far more than 20 tokens per parameter?
+ Inference cost: a smaller model trained longer is cheaper to serve at the same quality
- More tokens always lowers training cost
- Chinchilla's rule only applies to images
- Regulators require it
E: Chinchilla-optimal minimises training compute. When a model will serve billions of requests, over-training a smaller model pays back at inference.

Q: Rotary position embeddings (RoPE) encode position by doing what?
+ Rotating query and key vectors by angles proportional to their positions, so attention scores depend on relative position
- Adding a learned vector per position to the input
- Concatenating the position number to each token
- Sorting tokens by position before attention
E: After rotation, $q_m \cdot k_n$ depends only on $m - n$, a clean way to get relative position into attention.

Q: Why does a larger tokenizer vocabulary shorten sequences but cost something elsewhere?
+ More tokens per word fit in each id, but the embedding and output layers grow and rare tokens are seen less often in training
- It makes attention cheaper with no downside
- It removes the need for positions
- It only affects non-English text
E: Vocabulary size trades sequence length against parameter count and how well each token's embedding gets trained.

Q: In a mixture-of-experts layer, what does the router do?
+ Sends each token to a small number of expert MLPs, so only a fraction of the parameters run for each token
- Averages the outputs of all experts for every token
- Chooses which layer to skip
- Routes requests to different GPUs by user
E: Sparse activation decouples total parameters from compute per token. A load-balancing loss keeps the experts evenly used.

Q: What is grouped-query attention (GQA) designed to reduce?
+ The KV cache size, by sharing each key/value head across several query heads
- The number of layers
- The vocabulary size
- Training FLOPs to zero
E: Fewer KV heads mean a proportionally smaller cache and less memory bandwidth per decoded token, with little quality loss.

Q: State space models like Mamba are attractive for long sequences because of what?
+ Compute that grows linearly with sequence length, and constant memory per step during generation
- They have no parameters
- They use attention with no softmax
- They can't be trained on GPUs
E: They process sequences with a recurrent-style state instead of comparing every pair of positions, avoiding the quadratic cost of attention.
:::

:::topic generative ls-generative Generative models
Q: Why can't you generate convincing new samples by decoding random points with a plain autoencoder?
+ Its latent space has no enforced structure, so random points often fall in regions the decoder never learned
- Autoencoders can't decode at all
- The decoder only outputs zeros
- Random points are always outside the input range
E: VAEs fix this by pushing the latent codes towards a known prior, so sampling from that prior produces meaningful latents.

Q: The VAE training objective (the ELBO) balances which two terms?
+ Reconstruction quality and a KL term keeping the latent distribution close to the prior
- Generator loss and discriminator loss
- Precision and recall
- Forward and reverse diffusion
E: Too little KL weight and sampling breaks; too much and reconstructions blur. The β-VAE makes the trade-off explicit.

Q: In a GAN at the theoretical optimum of the discriminator, what does the generator's objective measure?
+ A Jensen–Shannon divergence between the real and generated distributions (up to constants)
- The mean squared error of the pixels
- The KL divergence from generated to real data
- The classification accuracy
E: With an optimal discriminator, the original minimax objective equals $2\,\mathrm{JSD} - \log 4$.

Q: What is mode collapse in GANs?
+ The generator produces only a few kinds of output, ignoring much of the data's variety
- The discriminator stops training
- Images become grey
- The loss becomes negative
E: Fooling the discriminator with a few convincing samples can beat covering the whole distribution, so diversity suffers.

Q: In a DDPM-style diffusion model, what does the network learn to predict?
+ The noise that was added to a noisy input at a given step
- The class label of the image
- The next pixel
- The original image's caption
E: Training on noise prediction at random noise levels gives the network everything it needs to reverse the noising, one step at a time.

Q: What does classifier-free guidance do?
+ Mixes the conditional and unconditional predictions to push samples harder towards the prompt, trading diversity for fidelity
- Removes the need for a prompt
- Trains a separate image classifier
- Speeds up training by 2×
E: Extrapolating from the unconditional towards the conditional prediction with a guidance scale above 1 strengthens prompt adherence.

Q: How does top-p (nucleus) sampling choose the next token?
+ It samples from the smallest set of tokens whose total probability reaches $p$
- It always picks the single most likely token
- It samples from the top $p$ tokens
- It samples uniformly from the vocabulary
E: The candidate set adapts: few tokens when the model is confident, many when it's uncertain.

Q: Lowering the sampling temperature below 1 does what?
+ Sharpens the distribution: likelier tokens get relatively more probability, so the text is more predictable
- Flattens the distribution
- Removes the softmax
- Changes the model's weights
E: Dividing the logits by $T < 1$ exaggerates their differences. As $T \to 0$, sampling approaches greedy decoding.
:::

:::topic rl ls-rl Reinforcement learning
Q: A state's value is $V(s) = \E[r + \gamma V(s')]$. With $r = 1$, $\gamma = 0.9$ and $V(s') = 10$ for the only next state, what is $V(s)$?
= 1 + 0.9*10 ~ 0.0001
E: $V(s) = 1 + 0.9 \times 10 = 10$.

Q: Q-learning is called "off-policy". Why?
+ Its update uses the best next action's value, whatever action the agent actually takes next
- It doesn't use a policy at all
- It can only learn from expert demonstrations
- It turns the policy off during training
E: The target $r + \gamma \max_{a'} Q(s', a')$ learns about the greedy policy while the agent explores with another one, such as ε-greedy.

Q: Q-learning update: $Q = 2$, $r = 1$, $\gamma = 0.9$, $\max_{a'} Q(s', a') = 5$, learning rate $\alpha = 0.5$. What is the new $Q$?
= 2 + 0.5*(1 + 0.9*5 - 2) ~ 0.0001
E: Target $= 1 + 4.5 = 5.5$, error $= 3.5$, so $Q \leftarrow 2 + 0.5 \times 3.5 = 3.75$.

Q: What is the "deadly triad" that can make reinforcement learning unstable?
+ Function approximation, bootstrapping, and off-policy learning together
- Large rewards, small discounts and long episodes
- Exploration, exploitation and planning
- Too many states, actions and agents
E: Any two are usually fine; all three can make value estimates diverge. DQN's target networks and replay buffers mitigate it.

Q: Why do policy-gradient methods subtract a baseline from the return?
+ It reduces the variance of the gradient estimate without biasing it
- It makes the rewards positive
- It increases the learning rate
- It removes the need for exploration
E: Subtracting a function of the state, such as a value estimate, leaves the expected gradient unchanged but makes it far less noisy.

Q: What does PPO's clipped objective prevent?
+ Policy updates that move too far from the policy that collected the data
- Exploration of new actions
- Using a value function
- Training on more than one batch
E: Clipping the probability ratio to $[1-\epsilon, 1+\epsilon]$ is a cheap trust region that keeps updates stable.

Q: In a multi-armed bandit, what does "regret" measure?
+ The total reward lost compared with always pulling the best arm
- The number of arms
- How often the agent explores
- The variance of the rewards
E: Good algorithms like UCB and Thompson sampling have regret growing only logarithmically with time.

Q: When is a bandit preferable to a fixed A/B test?
+ When you want to earn while learning, shifting traffic to the better option as evidence comes in, rather than measuring an effect precisely
- When you need an unbiased estimate of the effect size
- When there's only one option
- When results can't be measured
E: Bandits minimise the cost of exploration; A/B tests give cleaner inference. Choose based on which matters more.
:::

:::topic post-training ls-post-training Post-training & alignment
Q: What does supervised fine-tuning (SFT) on instruction data mainly teach a base model?
+ The format and behaviour of a helpful assistant, using knowledge it already has from pretraining
- Most of its world knowledge
- How to tokenise text
- How to run faster at inference
E: Knowledge comes from pretraining. SFT, often on a modest amount of high-quality data, shapes how the model responds.

Q: In RLHF, what does the reward model learn from?
+ Human comparisons between pairs of responses (which one is better)
- The pretraining corpus
- The model's own logits
- Unit tests
E: A Bradley–Terry model turns pairwise preferences into a scalar reward that RL can optimise.

Q: Why does RLHF add a KL penalty keeping the policy close to the reference model?
+ It limits reward hacking and over-optimisation of an imperfect reward model, and preserves fluency
- It speeds up sampling
- It increases the reward
- It's required for the tokenizer
E: Without it, the policy drifts to strange outputs that exploit the reward model's blind spots.

Q: How does DPO avoid training a separate reward model?
+ It shows that the optimal RLHF policy implies a reward expressible with log-probability ratios against the reference, and optimises the preference likelihood directly
- It uses no preference data
- It replaces preferences with unit tests
- It trains only on the chosen responses with SFT
E: The DPO loss is a logistic loss on the difference of policy-versus-reference log-ratios between the chosen and rejected answers.

Q: What is a "verifiable reward" in reasoning-model training?
+ A reward computed by an automatic checker, such as unit tests passing or a maths answer matching
- A reward judged by a human rater
- A reward that is always 1
- A reward from a learned reward model
E: Checkable rewards are hard to hack in the usual ways and scale cheaply, which is why RL with verifiable rewards works so well for maths and code.

Q: GRPO computes each response's advantage how?
+ By comparing its reward with the other responses sampled for the same prompt (normalising within the group), instead of using a value network
- From a learned critic
- From the response length
- By human ranking
E: Group-relative advantages remove the critic, saving memory, and work well when many samples per prompt are drawn.

Q: A model's pass@1 is 30%. Its pass@10 is much higher. What does that suggest?
+ It can often solve the problem but isn't reliable; reranking, verification or RL could turn more of those into first-try wins
- The benchmark is broken
- The model is overfitting
- Sampling more never helps
E: pass@k measures whether any of $k$ samples is right. The gap shows latent capability that better selection could unlock.

Q: Which is an example of reward hacking?
+ A summarisation policy learns that longer summaries score higher with the reward model, and starts padding them
- The model refuses harmful requests
- Training loss decreases steadily
- The model learns a new language
E: The policy optimises the reward model's flaws rather than the intended goal: Goodhart's law in action.
:::

:::topic interpretability ls-interpretability Interpretability & robustness
Q: What do Shapley values attribute?
+ Each feature's fair share of a prediction's difference from the baseline, averaged over all orders of adding features
- The model's accuracy to each feature
- The gradient of the loss
- The number of times a feature is used
E: Shapley values come from cooperative game theory and are the unique attribution satisfying efficiency, symmetry, dummy and additivity.

Q: What is superposition in neural networks?
+ Representing more features than there are dimensions, by using nearly orthogonal directions for features that are rarely active together
- Two networks trained on the same data
- Adding two weight matrices
- Running a model on two GPUs
E: Sparse features can share dimensions with little interference, which is one reason individual neurons are often polysemantic.

Q: What are sparse autoencoders used for in mechanistic interpretability?
+ Decomposing a model's activations into many sparsely active, often human-interpretable features
- Compressing the model for deployment
- Generating new training data
- Measuring accuracy
E: The sparsity pressure encourages each learned direction to capture one concept, untangling superposition.

Q: What is an adversarial example?
+ An input with a small, often imperceptible change that makes a model predict something wrong with confidence
- A mislabelled training example
- An example from a different dataset
- A random input
E: In high dimensions, many tiny changes aligned with the gradient add up to a big change in the output.

Q: Why is adversarial training only a partial defence?
+ It mainly protects against the attacks used in training, often costs clean accuracy, and stronger or different attacks can still succeed
- It makes models less accurate on adversarial examples
- It can't be done with neural networks
- It removes all vulnerabilities
E: Robustness is attack-specific and expensive. Certified methods give guarantees, but only for small perturbation sizes.

Q: A saliency map highlights the same pixels whether the model's weights are trained or random. What does that tell you?
+ The method reflects the input (edges, say) more than the model, so it fails a basic sanity check
- The model is perfectly interpretable
- The random model is as good as the trained one
- Saliency maps always work
E: "Sanity checks for saliency maps" showed several popular methods were insensitive to the model's parameters.
:::

:::topic research ls-research Research rigour
Q: Your new method beats the baseline by 0.3 points, using one seed each. What's missing?
+ Several seeds and an estimate of variance, to show the gain isn't noise
- A bigger font in the results table
- More hyperparameters
- A larger test set only
E: Seed-to-seed variation often exceeds small gains. Report means with confidence intervals across seeds.

Q: What is an ablation study?
+ Removing or changing one component at a time to measure how much each contributes
- Training the model longer
- Comparing with as many baselines as possible
- Cleaning the dataset
E: Ablations turn "our system works" into "this part is why", which is the evidence reviewers want.

Q: You tuned your method's hyperparameters for 100 trials but the baseline's for 5. What's the problem?
+ An unfair comparison: part of your "improvement" is extra tuning effort
- None, as long as the test set is fixed
- The baseline was overfitted
- 100 trials is too few
E: Give baselines a comparable tuning budget, or report results across budgets.

Q: What is benchmark contamination?
+ Test examples (or close variants) appearing in a model's training data, inflating its score
- Benchmarks with noisy labels
- Running benchmarks on the wrong hardware
- Benchmarks that are too hard
E: Web-scale training data makes contamination likely. Check overlaps, use fresh or held-out sets, and be sceptical of sudden jumps.

Q: In the three-pass method for reading a paper, what is the first pass for?
+ A quick skim (title, abstract, figures, conclusions) to decide whether, and how deeply, to read it
- Re-deriving every equation
- Reimplementing the method
- Checking the references
E: Most papers don't deserve a full read. The first pass sorts them quickly; later passes go deeper.

Q: Goodhart's law in benchmarks says what?
+ When a measure becomes a target, it stops being a good measure
- Bigger models always score higher
- Benchmarks become harder over time
- Leaderboards are always accurate
E: Optimising hard for a benchmark rewards its quirks, so scores rise faster than real capability.
:::

:::exercise
id: exam-ls-attention
title: Causal attention in NumPy
--- prompt
Write `causal_attention(Q, K, V)` for 2-D arrays of shape `(T, d)` (a single head, no batch). Compute `softmax(Q Kᵀ / sqrt(d))` with position `i` allowed to attend only to positions `j <= i`, then multiply by `V`. Use a numerically stable softmax. Return a `(T, d)` array.
--- starter
import numpy as np


def causal_attention(Q, K, V):
    # TODO
    return V
--- solution
import numpy as np


def causal_attention(Q, K, V):
    T, d = Q.shape
    scores = Q @ K.T / np.sqrt(d)
    scores = np.where(np.triu(np.ones((T, T)), k=1) == 1, -np.inf, scores)
    w = np.exp(scores - scores.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return w @ V
--- tests
import numpy as np

rng = np.random.default_rng(0)
Q, K, V = rng.normal(size=(4, 3)), rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
out = causal_attention(Q, K, V)
assert out.shape == (4, 3)
assert np.allclose(out[0], V[0]), 'the first position can only attend to itself'
s = Q[2] @ K[:3].T / np.sqrt(3)
w = np.exp(s - s.max())
w /= w.sum()
assert np.allclose(out[2], w @ V[:3])
V2 = V.copy()
V2[3] += 100
assert np.allclose(causal_attention(Q, K, V2)[:3], out[:3]), 'earlier positions must not see later ones'
:::

:::exercise
id: exam-ls-qlearning
title: A Q-learning update
--- prompt
Write `q_update(Q, s, a, r, s_next, alpha, gamma, done)`. `Q` is a 2-D NumPy array of shape `(states, actions)`. Apply one Q-learning update to `Q[s, a]` in place: the target is `r` if `done`, otherwise `r + gamma * max(Q[s_next])`. Move `Q[s, a]` a fraction `alpha` of the way towards the target. Return the updated `Q`.
--- starter
import numpy as np


def q_update(Q, s, a, r, s_next, alpha, gamma, done):
    # TODO
    return Q
--- solution
import numpy as np


def q_update(Q, s, a, r, s_next, alpha, gamma, done):
    target = r if done else r + gamma * Q[s_next].max()
    Q[s, a] += alpha * (target - Q[s, a])
    return Q
--- tests
import numpy as np

Q = np.zeros((3, 2))
Q[1] = [5.0, 2.0]
Q[0, 1] = 2.0
q_update(Q, 0, 1, 1.0, 1, 0.5, 0.9, False)
assert np.isclose(Q[0, 1], 3.75)
q_update(Q, 2, 0, 4.0, 1, 0.5, 0.9, True)
assert np.isclose(Q[2, 0], 2.0), 'at the end of an episode the target is just the reward'
assert Q[1].tolist() == [5.0, 2.0]
:::

:::exercise
id: exam-ls-dpo
title: The DPO loss
--- prompt
Write `dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta)`. Each argument except `beta` is a 1-D array of **log-probabilities** for a batch of preference pairs. The loss is the mean over the batch of $-\log \sigma\big(\beta[(\pi_c - r_c) - (\pi_r - r_r)]\big)$, where $\sigma$ is the logistic function. Compute it stably: $-\log\sigma(z) = \log(1 + e^{-z})$, which `np.logaddexp(0, -z)` gives without overflow.
--- starter
import numpy as np


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta):
    # TODO
    return 0.0
--- solution
import numpy as np


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta):
    z = beta * ((np.asarray(pi_chosen) - ref_chosen) - (np.asarray(pi_rejected) - ref_rejected))
    return float(np.mean(np.logaddexp(0.0, -z)))
--- tests
import numpy as np

zero = np.zeros(4)
assert np.isclose(dpo_loss(zero, zero, zero, zero, 0.1), np.log(2)), 'no preference yet: the loss is ln 2'
loss = dpo_loss(np.array([-1.0]), np.array([-3.0]), np.array([-2.0]), np.array([-2.0]), 0.5)
assert np.isclose(loss, np.log(1 + np.exp(-1.0)))
assert dpo_loss(np.array([-1.0]), np.array([-3.0]), zero[:1], zero[:1], 0.1) < np.log(2), 'preferring the chosen answer lowers the loss'
big = dpo_loss(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([5000.0]), 1.0)
assert np.isfinite(big) and big < 1e-6, 'compute it stably'
:::
