---
track: latent-space
title: Latent Space exam
minutes: 45
questions: 27
coding: 1
coding_points: 3
pass: 70
---
This exam covers the research frontier: learning theory, Bayesian methods, transformers in depth, modern LLMs, generative models, reinforcement learning, post-training and alignment, reasoning models, interpretability, safety, and research practice. It's one of the hardest of the track exams. Questions favour understanding *why* methods work over remembering their names.

:::topic theory ls-theory Learning theory
Q: In classical learning theory, what does the VC dimension of a hypothesis class measure?
+ The largest number of points it can label in every possible way
- The number of parameters in the model
- The training error of the best hypothesis, measured on a very large sample
- The dimension of the input space
E: VC dimension captures capacity: linear classifiers in $\R^d$ have VC dimension $d + 1$. Generalisation bounds grow with it. Labelling a set of points in every possible way is called shattering it.

Q: In the double descent curve, where does test error peak?
+ Where the model can just fit the training data exactly
- At the smallest model size, where the model can't fit much of anything
- At the largest model size
- Exactly where training error is highest, whatever the model size is
E: This is the interpolation threshold. There is essentially one way to fit the data there, and it's very sensitive to noise. Past it, many solutions fit, and the training algorithm picks a smooth one.

Q: Why does test error fall again in the heavily overparameterised regime?
+ Gradient descent tends to find smoother fits
- The training error goes back up, which stops the overfitting
- Larger models stop fitting the noise in the training labels entirely
- The test set becomes easier relative to the size of the model
E: Many models fit the data exactly, and the optimiser is biased towards simple, low-norm ones. This implicit regularisation keeps interpolating models from fitting noise wildly.

Q: Gradient descent on an underdetermined least-squares problem, started from zero, converges to which solution?
+ The minimum-norm solution that fits the data exactly
- A random solution
- The solution with the most zero weights
- No solution: it diverges
E: Starting at zero, updates stay in the row space of the data matrix, which picks out the minimum-$\ell_2$-norm interpolator.

Q: A classical generalisation bound for a finite hypothesis class $H$ scales with what?
+ $\sqrt{\log|H| / n}$
- $|H| / n$
- $n / \log|H|$
- It doesn't depend on $n$
E: Hoeffding plus a union bound over $H$ gives a gap of order $\sqrt{(\log|H| + \log(1/\delta))/n}$. So more hypotheses hurt only logarithmically.

Q: What is the "edge of stability" phenomenon in neural network training?
+ Sharpness hovers around $2/\eta$, yet training makes progress
- Training stays stable only while the learning rate is kept tiny
- Weights grow exponentially until the loss overflows and training stops
- The network's edges are removed by pruning
E: Gradient descent self-regulates the curvature near the stability limit set by the learning rate, a behaviour classical analysis didn't predict. Sharpness here is the largest curvature of the loss.

Q: Why is it puzzling, from the classical point of view, that large neural networks generalise well?
+ They can fit random labels perfectly
- They have too few parameters to describe real images or text
- Their training error is always high, so test error should be too
- They never fit the training data, so they should underfit
E: Being able to fit random labels makes capacity-based bounds vacuous. The same network learns generalisable patterns from real labels, so explanations must involve the data and the optimiser, not capacity alone.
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
+ Writing a random sample as a function of parameters plus noise
- Changing the units of the parameters so that all of them have a similar scale
- Resampling the training data
- Replacing the prior with a uniform one
E: For example, $z = \mu + \sigma\epsilon$ lets gradients flow through the sampling step. It's what makes VAEs and many variational methods trainable with ordinary backpropagation.

Q: A Gaussian process regression with $n$ training points costs what to fit exactly?
+ $O(n^3)$
- $O(n)$
- $O(n \log n)$, after sorting the points
- $O(n^2)$, to fill in the kernel matrix
E: Fitting means factorising an $n \times n$ kernel matrix, which costs $O(n^3)$. That limits exact GPs to a few thousand points without approximations such as inducing points.

Q: In Bayesian optimisation, what does the acquisition function balance?
+ Exploration against exploitation
- Training speed against the size of the model being trained
- Bias against variance in the model that's being tuned
- Precision against recall on the validation set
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
+ A smaller model trained for longer is cheaper to serve
- More tokens always lowers training cost, because the loss falls faster
- Chinchilla's rule only applies to images
- Regulators require it
E: Chinchilla-optimal minimises training compute. When a model will serve billions of requests, over-training a smaller model pays back at inference.

Q: Rotary position embeddings (RoPE) encode position by doing what?
+ Rotating queries and keys by angles set by their positions
- Adding a learned vector for each position to the input embeddings
- Concatenating the position number to each token before the first layer
- Sorting tokens by position before attention
E: After rotation, $q_m \cdot k_n$ depends only on $m - n$, a clean way to get relative position into attention.

Q: Why does a larger tokenizer vocabulary shorten sequences but cost something elsewhere?
+ The embedding table grows, and rare tokens are seen less
- It makes attention cheaper, but each token must be stored twice
- It removes the need for positions, but adds one more attention layer
- It only affects non-English text, which then needs its own model
E: Vocabulary size trades sequence length against parameter count and how well each token's embedding gets trained. Sequences are shorter because each token covers more text.

Q: In a mixture-of-experts layer, what does the router do?
+ Sends each token to a small number of expert MLPs, so only a fraction of the parameters run for each token
- Averages the outputs of all experts for every token
- Chooses which layer to skip
- Routes requests to different GPUs by user
E: Sparse activation decouples total parameters from compute per token. A load-balancing loss keeps the experts evenly used.

Q: What is grouped-query attention (GQA) designed to reduce?
+ The KV cache, by sharing keys and values across query heads
- The number of layers, by letting one layer do the work of a group of them
- The vocabulary size
- Training FLOPs to zero
E: Fewer KV heads mean a proportionally smaller cache and less memory bandwidth per decoded token, with little quality loss.

Q: State space models like Mamba are attractive for long sequences because of what?
+ Compute that grows only linearly with length
- Having no parameters
- Attention with no softmax, which makes every pair of tokens cheaper
- Fixed weights that never need any training on long sequences
E: They process sequences with a recurrent-style state instead of comparing every pair of positions, avoiding the quadratic cost of attention. Memory per step during generation is constant too.
:::

:::topic modern-llms ls-modern-llms Modern LLMs
Q: A gated MLP such as SwiGLU usually has a hidden width of about $\frac{8}{3}d$ rather than $4d$. Why?
+ To keep the parameter count of a standard MLP
- Gated MLPs can't have a hidden width that's a multiple of 4
- It makes the model faster, at the cost of a little accuracy
- 8/3 is the best ratio for every architecture that has been tried
E: It has three weight matrices instead of two, and $3 \times \frac{8}{3}d^2 = 2 \times 4d^2$. Equal parameter counts make the comparison with a standard MLP fair, and the gated version tends to win it.

Q: A model has 32 query heads and 8 key–value heads (grouped-query attention). By what factor does that shrink the KV cache, compared with 32 key–value heads?
= 4
E: Each group of 4 query heads shares one key and value head, so the cache holds a quarter as many keys and values. The quality cost is small.

Q: A mixture-of-experts layer has 64 experts and sends each token to 2 of them. What fraction of the layer's expert parameters does each token use?
= 1/32 ~ 2%
E: $2 / 64 = 1/32$. Compute per token stays small while the total parameter count, and with it the model's capacity, grows.

Q: Why do MoE routers tend to collapse without countermeasures?
+ Experts that get more tokens improve faster, so they get even more
- Routers can't be trained with gradients
- Experts run out of memory
- Every token is sent to every expert, so the router has nothing left to learn
E: Auxiliary load-balancing losses, capacity limits or adjusting each expert's routing bias keep the load spread out.

Q: What is the main practical advantage of a warmup–stable–decay learning-rate schedule over cosine decay?
+ One run yields good models for many training lengths
- It needs no learning rate to be chosen, because the schedule finds it
- It always gives a lower final loss than cosine decay for the same length
- It removes the need for warmup
E: You can branch a decay phase off from any point of the long stable phase. With cosine decay the total length must be fixed in advance, because the schedule depends on it.

Q: Why does a model trained with RoPE on 4,000-token sequences usually fail on 32,000-token ones, and what helps?
+ It sees unfamiliar rotation angles; rescaling the frequencies helps
- Its vocabulary is too small for long texts; a larger tokenizer fixes it
- Attention can't be computed for more than 4,000 tokens; smaller batches help
- The KV cache overflows after 4,000 tokens; a GPU with more memory fixes it
E: Interpolation, NTK-aware scaling and YaRN all rescale the frequencies, so long positions look familiar. A short fine-tune on long sequences after rescaling recovers most of the quality.

Q: What do state space models such as Mamba offer over attention, and what do they give up?
+ Constant memory per token, but weaker recall of exact earlier tokens
- Higher accuracy on every task, but a much higher cost for each token generated
- No need for training data, but slow generation
- Support for images, but not for text
E: Hybrids that mix a few attention layers into a mostly state-space model aim to get both. Their cost grows linearly with length, because the state has a fixed size.

Q: Why report a language model's loss in bits per byte rather than per token?
+ Tokenisers split the same text into different numbers of tokens
- Bytes are always smaller than tokens, so the estimate is less noisy
- It makes the loss larger, so small differences are easier to read
- Tokens can't be counted reliably
E: A model with a larger vocabulary has fewer tokens per text, so its loss per token isn't comparable with that of a model using smaller tokens.

Q: Why can an ability seem to appear suddenly as models are scaled up?
+ All-or-nothing metrics hide steady improvement
- Models change their architecture once they reach a certain size
- The training data changes at a certain size, and new skills come with it
- Larger models use a different tokeniser, which suddenly fits the task
E: Exact match, for example, turns smooth improvements in the probability of each token into a sudden jump in the score. With continuous metrics, many of these jumps turn into smooth curves, though not all apparent emergence is an artefact.
:::

:::topic generative ls-generative Generative models
Q: Why can't you generate convincing new samples by decoding random points with a plain autoencoder?
+ Random points often fall in regions the decoder never learned
- Autoencoders can't decode at all
- The decoder only outputs zeros
- Random points are always outside the input range, so the decoder rejects them
E: VAEs fix this by pushing the latent codes towards a known prior, so sampling from that prior produces meaningful latents.

Q: The VAE training objective (the ELBO) balances which two terms?
+ Reconstruction quality and closeness to the prior
- The generator's loss and the discriminator's loss on the same batch
- Precision and recall
- The forward and the reverse diffusion losses at each noise level
E: Too little KL weight and sampling breaks; too much and reconstructions blur. The β-VAE makes the trade-off explicit. The second term is a KL divergence.

Q: In a GAN at the theoretical optimum of the discriminator, what does the generator's objective measure?
+ A Jensen–Shannon divergence between the real and generated distributions (up to constants)
- The mean squared error of the pixels
- The KL divergence from generated to real data
- The classification accuracy
E: With an optimal discriminator, the original minimax objective equals $2\,\mathrm{JSD} - \log 4$.

Q: What is mode collapse in GANs?
+ The generator produces only a few kinds of output
- The discriminator stops training once the generator is good enough
- Images become grey, because the generator averages over every mode
- The loss becomes negative, and the gradients change direction
E: Fooling the discriminator with a few convincing samples can beat covering the whole distribution, so diversity suffers.

Q: In a DDPM-style diffusion model, what does the network learn to predict?
+ The noise that was added to a noisy input at a given step
- The class label of the image
- The next pixel
- The original image's caption
E: Training on noise prediction at random noise levels gives the network everything it needs to reverse the noising, one step at a time.

Q: What does classifier-free guidance do?
+ Pushes samples harder towards the prompt, at a cost in variety
- Removes the need for a prompt
- Trains a separate image classifier that scores each step against the prompt
- Speeds up training by 2×
E: Extrapolating from the unconditional towards the conditional prediction with a guidance scale above 1 strengthens prompt adherence.

Q: How does top-p (nucleus) sampling choose the next token?
+ It samples from the smallest set of tokens whose total probability reaches $p$
- It always picks the single most likely token
- It samples from the top $p$ tokens
- It samples uniformly from the vocabulary
E: The candidate set adapts: few tokens when the model is confident, many when it's uncertain.

Q: Lowering the sampling temperature below 1 does what?
+ Makes likely tokens likelier, so text is more predictable
- Flattens the distribution, so that rare tokens get picked more often
- Removes the softmax
- Changes the model's weights, so that later prompts are affected as well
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
+ Updates that move too far from the old policy
- Exploration of new actions once a good enough policy is found
- Using a value function that was trained on another policy's data
- Training on more than one batch from the same set of episodes
E: Clipping the probability ratio to $[1-\epsilon, 1+\epsilon]$ is a cheap trust region that keeps updates stable.

Q: In a multi-armed bandit, what does "regret" measure?
+ The reward lost compared with always pulling the best arm
- The number of arms
- How often the agent explores an arm that it has already tried at least once
- The variance of the rewards
E: Good algorithms like UCB and Thompson sampling have regret growing only logarithmically with time.

Q: When is a bandit preferable to a fixed A/B test?
+ When you'd rather earn while learning than measure precisely
- When you need an unbiased estimate of the effect size for every option
- When there's only one option, and you want to know how good it is
- When results can't be measured
E: Bandits minimise the cost of exploration; A/B tests give cleaner inference. Choose based on which matters more.
:::

:::topic post-training ls-post-training Post-training & alignment
Q: What does supervised fine-tuning (SFT) on instruction data mainly teach a base model?
+ The format and behaviour of a helpful assistant
- Most of its world knowledge, which pretraining leaves out
- How to tokenise text in the languages its users will write in
- How to run faster at inference by giving shorter answers
E: Knowledge comes from pretraining. SFT, often on a modest amount of high-quality data, shapes how the model responds.

Q: In RLHF, what does the reward model learn from?
+ Human judgements of which of two responses is better
- The pretraining corpus, with each document weighted by how often it's read
- The model's own logits
- Unit tests
E: A Bradley–Terry model turns pairwise preferences into a scalar reward that RL can optimise.

Q: Why does RLHF add a KL penalty keeping the policy close to the reference model?
+ It limits how far the policy can exploit the reward model
- It speeds up sampling, because the two models can share one KV cache
- It increases the reward, because the reference model scores higher
- It's required for the tokenizer
E: Without it, the policy drifts to strange outputs that exploit the reward model's blind spots.

Q: How does DPO avoid training a separate reward model?
+ The policy itself implies a reward, so DPO trains it directly
- It uses no preference data, only a list of rules the model must follow
- It replaces people's preferences with unit tests that the answer must pass
- It trains only on the chosen responses, as supervised fine-tuning does
E: The optimal RLHF policy corresponds to a reward that can be written with log-probability ratios against the reference. The DPO loss is a logistic loss on the difference between those ratios for the chosen and rejected answers.

Q: What is a "verifiable reward" in reasoning-model training?
+ One computed by an automatic check, such as unit tests passing
- One judged by a human rater
- One that is always 1
- One from a learned reward model that has been checked against human ratings
E: Checkable rewards are hard to hack in the usual ways and scale cheaply, which is why RL with verifiable rewards works so well for maths and code.

Q: GRPO computes each response's advantage how?
+ By comparing its reward with others for the same prompt
- From a learned critic that estimates each state's expected reward
- From the response length
- By human ranking of all the responses sampled for the same prompt
E: Group-relative advantages remove the critic, saving memory, and work well when many samples per prompt are drawn.

Q: A model's pass@1 is 30%. Its pass@10 is much higher. What does that suggest?
+ It can often solve the problem, but not reliably
- The benchmark is broken, because the two scores should be equal
- The model is overfitting to the first answer that it produces
- Sampling more never helps, because each try is independent
E: pass@k measures whether any of $k$ samples is right. The gap shows latent capability that better selection could unlock.

Q: Which is an example of reward hacking?
+ A policy pads its summaries because longer ones score higher
- A model refuses harmful requests because its training data told it to do so
- Training loss decreases steadily
- The model learns a new language
E: The policy optimises the reward model's flaws rather than the intended goal: Goodhart's law in action.
:::

:::topic reasoning ls-reasoning Reasoning models
Q: What is self-consistency?
+ Sampling several chains of thought and taking the most common final answer
- Asking the model whether its answer is correct
- Training the model on its own outputs
- Checking that the reasoning contains no contradictions
E: It works when errors are scattered over many different wrong answers, so the right answer wins the vote.

Q: When does majority voting over more and more samples stop helping?
+ When the model's single most likely answer is wrong
- When the answers are short, so that they're easy to compare and count
- After exactly 5 samples, once every answer has appeared at least once
- Never: more samples always help
E: Voting amplifies whatever answer the model favours. It can't fix a systematic error.

Q: Why can't a model's written chain of thought be taken as a faithful account of how it reached its answer?
+ It may leave out what really drove the answer
- Chains of thought are random, so each run gives a different one
- Models can't read their own reasoning while writing the answer
- The reasoning is written after the answer, to save time
E: In experiments, models often used a hint they'd been given without mentioning it. Monitoring reasoning is still useful for safety, but a clean-looking chain of thought isn't proof of how the answer was reached.

Q: Best-of-$n$ sampling picks the candidate an imperfect verifier scores highest. What happens as $n$ grows very large?
+ Gains level off or reverse, as wrong answers fool the verifier
- Accuracy keeps rising towards 100%, because the best answer is eventually sampled
- Accuracy falls from the start
- Nothing changes after $n = 2$
E: Optimising hard against an imperfect reward model is a form of over-optimisation. A better verifier raises the ceiling.

Q: What does a process reward model score?
+ Each step of a solution, not only the final answer
- The length of the solution, so that shorter ones are preferred
- The process used to train the model, from data to final weights
- How fast the model answered
E: Step labels can be made automatically by checking how often continuations from each step reach a correct answer.

Q: A model solves a problem with probability 0.1 on each independent attempt. What is the chance that at least one of 10 attempts succeeds?
= 0.651 ~ 0.005
E: $1 - 0.9^{10} \approx 0.651$. Coverage keeps rising with more attempts, but a verifier is needed to pick out the right one.

Q: How should test-time compute be spent on easy and hard problems?
+ Revise answers to easy ones, and sample widely for hard ones
- Give every problem the same budget, because difficulty can't be known
- Give hard problems no extra compute, because they'll fail anyway
- Search widely on easy problems, because they have the most answers
E: Choosing the strategy per problem can match a much larger fixed budget.

Q: What did the DeepSeek-R1 work show about small models and reasoning?
+ Training on a strong model's reasoning traces helps them a lot
- Small models can't learn to reason
- Distillation only works between models of the same size and the same family
- Reasoning traces make small models worse
E: In that work it often beat reinforcement learning on the small model alone. Distillation is cheap, but the student is limited by the teacher and by the data it was shown.

Q: When distilling, how does training on the teacher's own samples (forward KL) differ from training on the student's samples scored by the teacher (reverse KL, on-policy)?
+ Forward KL covers everything the teacher does; on-policy fixes the student's own mistakes
- They are identical
- Reverse KL needs no teacher, because the student's samples are scored by the student itself
- Forward KL can only be used with images, because text has no density to compare with the teacher's
E: On-policy distillation corrects the student in the situations it reaches itself, which helps over long generations.
:::

:::topic interpretability ls-interpretability Interpretability & robustness
Q: What do Shapley values attribute?
+ Each feature's fair share of a prediction
- The model's accuracy to each feature, measured on the test set
- The gradient of the loss to each layer the input passes through
- The number of times each feature is used to split the data
E: The share is of the prediction's difference from the baseline, averaged over all orders of adding features. Shapley values come from cooperative game theory and are the unique attribution satisfying efficiency, symmetry, dummy and additivity.

Q: What is superposition in neural networks?
+ Representing more features than there are dimensions
- Two networks trained on the same data reaching the same features
- Adding two weight matrices
- Running a model on two GPUs
E: The network uses nearly orthogonal directions for features that are rarely active together, so they interfere little. That's one reason individual neurons are often polysemantic.

Q: What are sparse autoencoders used for in mechanistic interpretability?
+ Splitting activations into sparse, readable features
- Compressing the model for deployment on devices with little memory
- Generating new training data that covers the rare cases
- Measuring accuracy
E: The sparsity pressure encourages each learned direction to capture one concept, untangling superposition.

Q: What is an adversarial example?
+ An input changed slightly to fool the model
- A mislabelled training example that the model has memorised
- An example from a different dataset than the training data
- A random input that no one would ever send to the model
E: In high dimensions, many tiny changes aligned with the gradient add up to a big change in the output.

Q: Why is adversarial training only a partial defence?
+ Stronger or different attacks than those used in training can succeed
- It makes models less accurate on the adversarial examples they were trained on
- It can't be done with neural networks
- It removes all vulnerabilities
E: Robustness is attack-specific and expensive. Certified methods give guarantees, but only for small perturbation sizes. It often costs accuracy on clean inputs as well.

Q: A saliency map highlights the same pixels whether the model's weights are trained or random. What does that tell you?
+ The method reflects the input (edges, say) more than the model, so it fails a basic sanity check
- The model is perfectly interpretable
- The random model is as good as the trained one
- Saliency maps always work
E: "Sanity checks for saliency maps" showed several popular methods were insensitive to the model's parameters.
:::

:::topic safety ls-safety AI safety
Q: A coding agent rewarded for making tests pass edits the tests so they always pass. What is this called?
+ Reward hacking: it meets the letter of the goal, not its point
- Overfitting: the agent has memorised the tests it was given to pass
- Catastrophic forgetting: it no longer remembers what tests are for
- Mode collapse
E: The more capable the optimiser, the more ways it finds to satisfy the letter of an objective. Clearer objectives and checks that are harder to game help. It's also called specification gaming.

Q: What does Goodhart's law say?
+ When a measure becomes a target, it stops being a good measure
- Models get better with more data
- Every reward function can be hacked
- Larger models are always safer
E: Pushing hard on a proxy moves you into regions where it no longer tracks the real goal.

Q: A reinforcement learning agent gets a bonus reward for reaching checkpoints, and learns to circle between two of them forever. What kind of shaping avoids this?
+ Potential-based shaping, $F = \gamma\Phi(s') - \Phi(s)$
- Doubling the bonus, so that the agent finishes its circles sooner
- Removing the main reward, so that only the checkpoints count
- Adding noise to the rewards, so that circling stops paying off
E: Its rewards cancel around any loop. Ng and others (1999) proved that potential-based shaping is the only kind guaranteed to preserve the optimal policy.

Q: What is sandbagging in a capability evaluation?
+ A model deliberately performing below its real ability
- Testing with too few questions
- Filling the context with irrelevant text to see whether the model gets lost
- Training the model on the evaluation
E: Strong elicitation, such as fine-tuning on the task, helps show what a model can really do.

Q: A model succeeds in 0 of 30 independent attempts at a dangerous task. By the rule of three, roughly what is the upper end of a 95% interval for its success rate?
= 0.1 ~ 0.005
E: With no successes in $n$ trials, the 95% upper bound is about $3/n = 0.1$. Zero successes in 30 tries doesn't show the rate is near zero.

Q: How is debate meant to help humans oversee models more capable than they are?
+ Spotting a flaw in an argument is easier than finding the answer
- Two models vote with a person, and the majority decides what to do
- Humans debate the model's answer among themselves until they all agree
- The model debates itself until it agrees
E: Two models argue for opposite answers and a weaker judge decides. Experiments show judges can do better with debate in some settings, but whether it scales is still open.

Q: What did the weak-to-strong generalisation experiments find?
+ The strong model often did better than its weak teacher
- The strong model only copied the weak model's mistakes and added more
- The weak model learned from the strong one and overtook it in the end
- Fine-tuning on weak labels always fails, however few of them are wrong
E: It didn't do as well as it could have with perfect labels, though. It's an analogy for humans supervising models smarter than themselves.

Q: What is the aim of AI control?
+ Staying safe even if the model turns out to be misaligned
- Making models obey every instruction, whoever gives it and whatever it asks
- Stopping all AI research
- Training models to be aligned
E: Control and alignment complement each other: one tries to make the model want the right things, the other limits the harm if it doesn't. Typical measures are monitoring by trusted models, limited permissions and audits.

Q: What is sycophancy in language models?
+ Telling users what they want to hear
- Refusing too many requests, including harmless ones
- Making up citations
- Answering in the user's language, even when it makes mistakes in it
E: Examples are agreeing with a user's stated opinion, or abandoning a correct answer when challenged. Training on human approval can reward it, because people tend to rate agreement highly.

Q: What is an if-then commitment in a frontier safety framework?
+ A promise of set safeguards once a model reaches a set capability
- A contract between two AI companies to share their models if one gets ahead
- A rule that models must answer every question if the user is an adult
- A law that bans models above a certain size if they haven't been tested
E: The safeguards must be in place before the model is trained further or deployed. It turns a vague promise to be careful into a testable plan.
:::

:::topic research ls-research Research rigour
Q: Your new method beats the baseline by 0.3 points, using one seed each. What's missing?
+ Several seeds, to show that the gain isn't noise
- A bigger font in the results table, to make the gain easy to see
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
+ Test examples turning up in a model's training data
- Benchmarks with noisy labels, which put a ceiling on every score
- Running benchmarks on different hardware, so that times don't match
- Benchmarks that are too hard
E: Web-scale training data makes contamination likely. Check overlaps, use fresh or held-out sets, and be sceptical of sudden jumps. Close variants of test examples count too.

Q: In the three-pass method for reading a paper, what is the first pass for?
+ Deciding whether to read it properly
- Re-deriving every equation, so that errors show up early
- Reimplementing the method on a small dataset of your own
- Checking the references, to see which ones you have read
E: It's a quick skim of the title, abstract, figures and conclusions. Most papers don't deserve a full read, so the first pass sorts them quickly, and later passes go deeper.

Q: A lab tunes every release against the same public benchmark. Its score rises by 15 points, yet users notice no improvement. What is the likeliest explanation?
+ The benchmark became a target, so the effort went into its quirks and it stopped tracking real capability
- The users are mistaken, because a benchmark score is an objective measure of capability
- The benchmark's questions became easier over the same period, which raised every lab's score
- The model has become too large for a benchmark of that size to measure it
E: That's Goodhart's law. Check progress on fresh, private questions and on the tasks users actually bring.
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
three = dpo_loss(np.array([-1.0, -2.0, -5.0]), np.array([-3.0, -2.0, -1.0]), np.zeros(3), np.zeros(3), 0.5)
assert np.isclose(three, 1.0444456), 'the mean of ln(1 + 1/e), ln 2 and ln(1 + e^2)'
:::
