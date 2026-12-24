---
track: the-forge
title: The Forge exam
minutes: 45
questions: 27
coding: 1
coding_points: 3
pass: 70
---
This exam covers ML engineering: frameworks and autograd, LLM applications, AI engineering, agents, fine-tuning, data and features, training at scale, inference and serving, MLOps, production ML, system design, and responsible ML. Several questions ask for back-of-the-envelope numbers. Round sensibly; the answers accept a reasonable margin.

:::topic framework fg-framework Frameworks & autograd
Q: In reverse-mode autodiff, after `loss.backward()`, a tensor used in two places in the computation gets what gradient?
+ The sum of the gradients from both uses
- The gradient from the first use only
- The average of the two gradients
- An error is raised
E: By the multivariable chain rule, contributions along every path add up. That's why autograd engines accumulate gradients.

Q: In PyTorch, why must you call `optimizer.zero_grad()` (or equivalent) every training step?
+ Gradients accumulate across `backward()` calls
- To free the GPU memory that the last step's activations are using
- To reset the learning rate
- Because `backward()` fails otherwise
E: Accumulation is deliberate (it enables gradient accumulation over micro-batches), so clearing gradients is your job.

Q: Why wrap evaluation in `torch.no_grad()`?
+ It skips recording the computation graph, saving memory and time
- It makes predictions more accurate
- It turns off dropout
- It's required to call the model
E: No graph is needed when you won't call backward. Dropout and batch norm behaviour is controlled separately, by `model.eval()`.

Q: Your training loss doesn't go down at all, even on a single batch of 8 examples. What's the most useful next step?
+ Look for a bug in the data, loss, gradients or optimiser step
- Train for 100 more epochs, because small batches converge slowly
- Add more layers, so the model has enough capacity to learn from it
- Use a bigger dataset
E: A capable model should memorise a tiny batch. Failing to means something is broken (labels misaligned, a missing `step()`, a detached graph), not that it needs more data.

Q: The loss becomes NaN after a few hundred steps. Which is the most likely cause?
+ The learning rate is too high
- The dataset is too small for a model of this size
- There's too much regularisation, which shrinks the loss to zero
- The batch size is a power of two, which makes rounding errors add up
E: NaNs usually come from numerical blow-ups. Lower the learning rate, clip gradients, use stable functions like log-softmax, and check the inputs.

Q: A classifier's validation accuracy is stuck at the frequency of the most common class. What's a likely cause?
+ A learning-rate, label or loss bug made it predict only that class
- The validation set is too large, so small improvements don't show up in it
- The model is overfitting
- Accuracy is the wrong metric for all problems
E: Predicting a constant is the easiest way to get majority-class accuracy. Check that the labels line up with the inputs, and look at the predicted class distribution.

Q: What does `model.eval()` change in a typical PyTorch model?
+ Layers like dropout and batch norm switch to inference behaviour
- It disables gradient computation
- It moves the model to the CPU
- It freezes the weights permanently
E: `eval()` changes layer behaviour; `no_grad()` stops graph recording. In evaluation you usually want both.

Q: Moving a model to the GPU but leaving the input batch on the CPU causes what?
+ An error about tensors being on different devices
- Silent slow training
- Automatic copying with no error
- NaN outputs
E: Frameworks require operands on the same device. Move each batch to the model's device.

Q: Why is gradient checking with finite differences useful when writing a new operation's backward pass?
+ It catches mistakes in hand-written gradient formulas
- It speeds up training, because fewer gradients have to be computed
- It is how PyTorch computes all gradients, so the results will match
- It removes the need for unit tests
E: Numerical gradients are too slow for training but perfect for verifying custom backward code on small inputs.
:::

:::topic llm-apps fg-llm-apps LLM engineering
Q: A RAG system gives a wrong answer. The right passage exists in the documents. What should you check first?
+ Whether retrieval returned that passage
- Whether the model is large enough to understand the documents
- The temperature setting, which may be making it guess
- Whether the prompt and the documents are in the same language
E: If the passage never reached the model, no prompt or bigger model can fix the answer. Measure retrieval recall separately from answer quality.

Q: Why combine keyword (BM25) and embedding search in a "hybrid" retriever?
+ Each catches what the other misses: exact terms, or paraphrases
- It halves the index size
- Embeddings can't be computed for short queries, so keyword search handles those
- BM25 is the only search that supports filters
E: Fusing the rankings (with reciprocal rank fusion, for example) is robust because each method covers the other's blind spots.

Q: What is the most reliable way to get valid JSON from an LLM API that supports it?
+ Use its structured-output feature with a JSON schema
- Ask for JSON in the prompt, and say that nothing else is acceptable
- Set the temperature to 2
- Ask for YAML instead, and convert it to JSON once it arrives
E: A strict structured-output mode guarantees the structure, unless the token limit cuts the output off. Still validate the content: valid JSON can hold wrong values.

Q: Why should you usually build a fixed, step-by-step workflow before an autonomous agent?
+ Workflows are more predictable and easier to test
- Agents can't call tools, so they can only suggest what to do next
- Workflows don't need an LLM, which makes them free to run
- Agents are always slower to write, because they need far more code
E: Use an agent loop only when the steps truly can't be known in advance, and give it guardrails and limits.

Q: What is a prompt injection attack?
+ Content the model reads, such as a web page, gives it instructions it follows
- Sending too many prompts per second
- A bug in the tokenizer
- Fine-tuning a model on malicious data so that it misbehaves when it sees a trigger
E: Any text the model reads can try to give it orders. Separate trusted from untrusted content, limit tool permissions, and confirm risky actions.

Q: You need to evaluate an LLM feature before launch. What should come first?
+ A golden dataset of real-looking inputs with expected outputs or grading criteria
- A public leaderboard score for the model
- A survey of the team's opinions
- Measuring token latency
E: Without your own task-specific test set you can't compare prompts, models or retrieval changes. Leaderboards measure someone else's task.

Q: Which is a known weakness of using an LLM as a judge?
+ It tends to prefer longer answers, whatever their quality
- It can't read answers that are longer than its own training examples
- It's always slower than a human grader, so it can't be used at scale
- It only works for code
E: Mitigations include swapping positions, length controls, clear rubrics, and checking agreement with human labels on a sample. Judges also favour whichever answer comes first, and their own model family's style.

Q: LoRA fine-tuning freezes the base weights and learns $\Delta W = BA$ with rank $r$. For a $4096 \times 4096$ matrix with $r = 8$, how many trainable parameters does LoRA add?
= 2*4096*8 ~ 0
E: $B$ is $4096 \times 8$ and $A$ is $8 \times 4096$: $65{,}536$ parameters, versus 16.8 million in the full matrix.

Q: When is RAG usually a better choice than fine-tuning for a company's knowledge?
+ When the facts change often or must be traceable to sources
- When you need the model to adopt a new writing style
- When you have no documents
- When latency must be as low as possible
E: RAG keeps knowledge updatable and citable. Fine-tuning suits behaviour, format and style more than frequently changing facts.
:::

:::topic ai-engineering fg-ai-engineering AI engineering
Q: A coding model is sampled 10 times on a task and 2 of the samples pass the tests. Using the unbiased estimator $1 - \binom{n-c}{k} / \binom{n}{k}$, what is pass@5?
= 0.778 ~ 0.005
E: $1 - \binom{8}{5} / \binom{10}{5} = 1 - 56/252 \approx 0.778$: the chance that a random set of 5 of the 10 samples contains at least one that passes.

Q: Which is a well-documented bias of using a language model as a judge of two answers?
+ It tends to prefer whichever answer is shown first
- It always prefers the shorter answer, because it costs less to read
- It can't compare answers written in two different languages
- It gives every answer the same score unless it's told the right one
E: Judges also tend to favour longer answers and answers written by themselves. Validate a judge against human labels before trusting it. Swap the order and compare the two verdicts.

Q: In an Elo system, model A is rated 400 points above model B. What is A's expected win rate against B?
= 0.909 ~ 0.005
E: $1 / (1 + 10^{-400/400}) = 1 / 1.1 \approx 0.909$.

Q: What is a model cascade?
+ A cheap model tries first, and an expensive one takes over if a check fails
- Several models answer every request, and their answers are averaged into one at the end
- A model is trained on the outputs of a larger model
- Requests are split randomly between models
E: If most requests are easy, a cascade gets close to the big model's quality at a fraction of its cost. The check must be reliable.

Q: What is indirect prompt injection?
+ Instructions hidden in content the model reads, such as an email
- A user typing instructions that persuade the model to ignore its system prompt
- Fine-tuning a model on harmful data so that it learns to obey attackers
- Guessing a model's system prompt
E: The model can't reliably tell instructions from data. Anything it reads may be trying to steer it.

Q: An assistant can read your private email, browse the web and send messages. Why is that combination dangerous?
+ A web page could tell it to read your private data and send it out
- It will be much slower than an assistant with fewer tools to choose from
- Email and browsing tools can't be used together without sharing a password
- It will run out of context, because emails and web pages are both long
E: Defences such as filters help, but none is perfect. Limiting what the assistant can do when it has read untrusted content is the reliable fix. Taking away any one of the three abilities breaks the attack.

Q: A document ranks 1st in keyword search and 3rd in vector search. With reciprocal rank fusion and $k = 60$, what is its fused score?
= 0.0323 ~ 0.0005
E: $1/(60 + 1) + 1/(60 + 3) \approx 0.0164 + 0.0159 = 0.0323$. RRF only uses ranks, so it can combine scores that aren't on the same scale.

Q: Why evaluate retrieval and generation separately in a RAG system?
+ They fail in different ways, and separate metrics show which to fix
- Retrieval can't be evaluated together with generation
- It halves the cost of evaluation
- Generation metrics already include retrieval quality, so this saves running both
E: Measure recall of the right passages for retrieval, and faithfulness to the retrieved passages for generation.

Q: Each request uses 1,000 input tokens and 500 output tokens. Input costs 3 dollars and output 15 dollars per million tokens. What do 1,000 requests cost, in dollars?
= 10.5
E: Per request: $1000 \times 3 / 10^6 + 500 \times 15 / 10^6 = 0.003 + 0.0075 = 0.0105$ dollars, so 1,000 requests cost 10.50. Output tokens usually cost several times more than input tokens.
:::

:::topic agents fg-agents Agents
Q: An agent gets each step right with probability 0.95, independently. What is the chance it completes a 20-step task without any error?
= 0.358 ~ 0.005
E: $0.95^{20} \approx 0.358$. Reliability compounds badly over long tasks, which is why agents need ways to notice and recover from errors.

Q: A support agent must work every time a customer uses it. Which measure matters most?
+ pass^k, the chance that all $k$ attempts at a task succeed
- pass@k, the chance that at least one of $k$ attempts succeeds
- The average number of steps per task
- The number of tools it can use
E: With a 90% success rate per attempt, pass^3 is only $0.9^3 \approx 0.73$. pass@k suits tasks where you can check the answers and keep the best.

Q: A tool call fails because the agent passed a date in the wrong format. What is the best way to report the error to the model?
+ Say what was wrong and what format is expected
- Stop the whole run, because the agent can't be trusted any more
- Return an empty result
- Retry the same call automatically until it works
E: Error messages are part of a tool's interface. Written for the model, they turn failures into feedback.

Q: What is the Model Context Protocol (MCP)?
+ An open standard for connecting AI applications to tools
- A compression format that fits long contexts into fewer tokens
- A way of training models on recorded examples of tool use
- A rule for how much context each agent in a team is allowed to use
E: Before shared protocols, every application needed its own integration for every tool. With MCP, a server written once works with many clients.

Q: Why not put everything that might be relevant into an agent's long context window?
+ Irrelevant material distracts models, and every token adds cost
- Long contexts are always truncated, so the agent loses its earliest instructions
- Models ignore everything after the first page
- Tool results can't be put in the context
E: Strategies for long tasks: write notes outside the context, select what's relevant, compress old history, and isolate subtasks in their own contexts.

Q: When does a team of agents tend to beat a single agent?
+ When the task splits into parts that can run in parallel
- Always, because more agents bring more intelligence to the problem
- When the task's steps depend tightly on each other and must stay in order
- When the budget is small
E: Coordination costs tokens and adds failure modes. Tightly coupled work, such as most coding, usually goes better with one agent holding the whole picture.

Q: An agent can run shell commands it writes itself. What is the most important safeguard?
+ Run them in a sandbox with no access to secrets
- Ask the model to be careful, and to explain each command first
- Limit the agent to 10 commands, so that little can go wrong
- Log the commands after they run, so that mistakes can be traced
E: Assume that the model will sometimes do the wrong thing, possibly because of injected instructions, and limit the damage it can do. Risky actions should also need a person's approval.

Q: An agent runs on a durable execution engine that retries steps after a crash. Why should its actions be idempotent?
+ A step may run twice after a crash, and the repeat must be harmless
- Idempotent actions run faster, because their results can be kept in memory
- Retries are impossible otherwise
- It lets the agent skip steps
E: Charging a card or sending an email twice is the classic failure. Actions that can't be repeated safely need a key or a check before acting.

Q: Why grade an agent on the final state of its environment rather than on whether it followed an expected sequence of steps?
+ Many different paths can complete a task correctly
- Step sequences can't be recorded without slowing the agent down
- Final states are always easier to check than a list of steps
- It hides the agent's mistakes
E: Traces are still invaluable for finding why failures happen, so collect them, but grade the outcome.
:::

:::topic fine-tuning fg-fine-tuning Fine-tuning
Q: LoRA with rank 16 is applied to a 4096 × 4096 weight matrix. How many trainable parameters does that add for this matrix?
= 131072
E: Two thin matrices, $4096 \times 16$ and $16 \times 4096$: $2 \times 4096 \times 16 = 131{,}072$, under 1% of the matrix's 16.8 million.

Q: Why does LoRA need so much less memory than full fine-tuning?
+ Only the small adapters need gradients and optimizer states
- It trains on fewer examples, so fewer activations have to be stored
- It removes layers from the model and puts them back after training
- It uses a smaller vocabulary, which shrinks the embedding table
E: In full fine-tuning with Adam, the gradients and optimizer states take several times the memory of the weights themselves.

Q: What does QLoRA add to LoRA?
+ The frozen base model is stored in 4 bits
- The adapters are quantised to 1 bit while the base stays as it was
- The model is pruned before training
- Training uses quantised gradients only
E: That lets a model with tens of billions of parameters be fine-tuned on a single large GPU. The adapters themselves are trained in higher precision.

Q: When fine-tuning a chat model, why are the user's prompt tokens usually masked out of the loss?
+ So the model learns to write answers, not users' messages
- To make training faster, because masked tokens skip the forward pass
- Because prompts contain private data that the model mustn't repeat
- Because prompt tokens have no gradients
E: The prompt is still in the context; it just doesn't contribute to the loss.

Q: What is decontamination of fine-tuning data?
+ Removing examples that overlap with the benchmarks
- Removing toxic examples, so the model doesn't learn to repeat them
- Removing duplicated examples, so no example counts more than once
- Removing examples whose labels were wrong when people checked them
E: It's usually done by matching long overlapping word sequences. Paraphrased test items are much harder to catch. Otherwise, memorised test items would inflate the scores.

Q: What is model collapse?
+ Training on model-made data, again and again, loses the rare content
- A model forgetting everything after one bad update
- A mixture-of-experts model sending every token to one expert until the rest are idle
- A model refusing every request
E: Mixing in real data and filtering synthetic data for quality and diversity slow it down.

Q: In task arithmetic, what is a task vector?
+ The fine-tuned weights minus the base model's weights
- The embedding of a task description, used to pick the right model
- A vector of hyperparameters for a task
- The gradient at the last training step, saved for the next task
E: Task vectors from several fine-tunes of the same base can be added together, with some interference between them. Adding one to the base model adds the skill, and subtracting it can remove one.

Q: Why does averaging the weights of two fine-tuned models work at all?
+ Both usually stay in the same low-loss region
- Any two networks can be averaged, as long as their shapes match
- Averaging always improves accuracy, because it removes noise
- The weights of fine-tuned models are identical in all but the last layer
E: Averaging two models trained from different random initialisations usually fails, because their hidden units don't line up. Starting from the same pretrained model is what keeps them in one region.

Q: How does TIES-merging reduce interference when combining several fine-tuned models?
+ It keeps each model's largest changes and averages only those that agree in sign
- It trains a new model on the outputs of all of them, starting from the largest one's weights
- It chooses one model at random for each layer
- It averages the models' outputs instead of their weights
E: Small changes are mostly noise, and changes with opposite signs cancel out when averaged.
:::

:::topic data fg-data Data & features
Q: What is training–serving skew?
+ A feature is computed differently in training and in production
- A difference in class balance between the training set and the test set
- Slower inference than training
- Using different hardware for training and serving, so results differ slightly
E: Different code paths, different data sources or different time windows all cause skew. Sharing one feature definition prevents it.

Q: Why must training features be "point-in-time correct"?
+ An example must use only what was known at its prediction time
- Features must be computed in real time, or the model will run too slowly
- All features must have the same timestamp, or the join will drop rows
- Old features must be deleted once newer values have replaced them
E: Joining today's values onto last year's events leaks the future and inflates offline metrics.

Q: What problem does a feature store mainly solve?
+ Defining each feature once, for both training and serving
- Storing raw images cheaply
- Training models faster by keeping every dataset close to the GPUs that need it
- Replacing the data warehouse
E: Feature stores pair an offline store for point-in-time training data with an online store for fast lookups, from one definition.

Q: Approximate nearest neighbour (ANN) search trades what for what?
+ A little recall (sometimes missing a true nearest neighbour) for much faster search
- Accuracy of the embeddings for smaller vectors
- Memory for exactness
- Latency for perfect recall
E: Indexes like HNSW or IVF check only part of the data. Measure recall@k against exact search to tune the trade-off.

Q: 10 million embeddings of dimension 768 are stored as float32. Roughly how many gigabytes is that?
= 10e6*768*4/1e9 ~ 3%
E: $10^7 \times 768 \times 4$ bytes $\approx 30.7$ GB. That's why vector databases compress with quantisation.

Q: A training pipeline should validate incoming data. Which check catches an upstream bug that started sending `age` in months instead of years?
+ A range and distribution check on `age` against expected values
- Checking that the file isn't empty
- Checking the column order
- Counting the rows
E: Schema checks catch type changes; distribution checks catch semantic changes like a change of units.

Q: Why version datasets as well as code?
+ To know exactly which data a past model was trained on
- Because Git requires it for any repository that trains a model
- To make the data smaller
- To speed up loading, since old versions can be kept in memory
E: A model is a function of code, data and configuration. Losing any of them makes results unreproducible.

Q: When is streaming feature computation worth its complexity compared with daily batch jobs?
+ When predictions need the last few minutes of behaviour
- Whenever the dataset exceeds 1 GB, which batch jobs can't process
- For every recommendation system, whatever its users are doing
- When the model is a neural network, because those need fresh inputs
E: Freshness only matters if the decision depends on it. Many features are fine computed daily. Fraud detection is the classic example.
:::

:::topic training fg-training Training at scale
Q: A model with $N = 7 \times 10^9$ parameters is trained on $D = 2 \times 10^{12}$ tokens. Using $6ND$, roughly how many FLOPs is that?
= 6*7e9*2e12 ~ 1%
E: $6 \times 7\times10^9 \times 2\times10^{12} = 8.4 \times 10^{22}$ FLOPs.

Q: Training with plain Adam in mixed precision needs about 16 bytes per parameter for weights, gradients and optimiser state. Roughly how much memory is that for a 7-billion-parameter model, in GB?
= 7e9*16/1e9 ~ 3%
E: $7 \times 10^9 \times 16 = 112$ GB, before activations. That's why a 7B model doesn't train on a single 80 GB GPU without sharding.

Q: Which technique splits optimiser states, gradients and parameters across data-parallel GPUs to save memory?
+ ZeRO / fully sharded data parallel (FSDP)
- Gradient clipping
- Pipeline parallelism
- Mixed precision
E: Plain data parallelism keeps a full copy of everything on every GPU. Sharding removes the redundancy at the cost of extra communication.

Q: Why does bf16 usually need no loss scaling, unlike fp16?
+ bf16 has the same exponent range as fp32
- bf16 has more mantissa bits than fp16, so small values keep their precision
- bf16 is only used for inference
- bf16 is slower, so errors average out
E: fp16's narrow range makes small gradients round to zero, which loss scaling works around. bf16 trades mantissa precision for range.

Q: In the roofline model, a kernel with low arithmetic intensity (few FLOPs per byte moved) is limited by what?
+ Memory bandwidth
- Peak compute
- The number of layers
- Disk speed
E: If each byte loaded supports only a few operations, the GPU waits on memory. Fusing operations raises intensity.

Q: What does activation checkpointing (rematerialisation) trade?
+ Extra compute for much less activation memory
- A little accuracy for a much faster backward pass
- Memory for faster convergence
- Extra communication between GPUs for less compute on each of them
E: Storing only some activations and recomputing the rest during backward lets bigger models or batches fit.

Q: You double the batch size. A common heuristic for SGD-like optimisers is to change the learning rate how?
+ Increase it, roughly in proportion (with warm-up), up to a point
- Halve it
- Leave it unchanged
- Set it to zero for the first epoch
E: Larger batches give less noisy gradients and fewer steps per epoch. Scaling the learning rate up, with warm-up, often keeps the training dynamics similar, until returns diminish.

Q: Tensor parallelism splits what across GPUs?
+ The individual weight matrices within each layer
- Different layers onto different GPUs
- Different batches of data
- The optimiser state only
E: Each GPU holds a slice of every big matrix and they communicate inside each layer, which needs fast links. Pipeline parallelism splits by layer instead.

Q: A GPU delivers $10^{15}$ FLOP/s at 40% utilisation. How many days does $8.4 \times 10^{22}$ FLOPs take on 512 such GPUs?
= 8.4e22/(512*0.4e15)/86400 ~ 3%
E: $8.4\times10^{22} / (512 \times 4\times10^{14}) \approx 4.1\times10^5$ seconds, about 4.7 days.
:::

:::topic inference fg-inference Inference & serving
Q: In LLM inference, what is the prefill phase?
+ Processing the whole prompt in one parallel pass
- Generating the answer's tokens one at a time, each from the last
- Loading the weights from disk before the first request arrives
- Tokenising the output and checking it for unsafe content
E: Prefill builds the KV cache and produces the first token. It's compute-bound and parallel. Decoding then produces one token per step, and is usually memory-bandwidth-bound.

Q: A model has 32 layers, 8 KV heads of dimension 128, and stores the cache in fp16 (2 bytes). How many bytes of KV cache does one token need?
= 2*32*8*128*2 ~ 0
E: Keys and values (2) × 32 layers × 8 heads × 128 dims × 2 bytes = 131,072 bytes, about 128 KiB per token.

Q: At about 128 KiB per token, roughly how many GiB of KV cache does a 32,768-token context need?
= 32768*131072/2^30 ~ 1%
E: $32{,}768 \times 128$ KiB $= 4$ GiB, for a single sequence. Long contexts are expensive, which is why grouped-query attention and cache quantisation matter.

Q: Why does batching many requests together raise decode throughput so much?
+ Every step reads all the weights, and a batch shares that cost
- It makes each request faster, because the requests share their attention scores
- It reduces the model size
- It avoids computing attention
E: Decoding is memory-bound, so a larger batch adds compute nearly for free, up to the compute limit. The cost is a little extra latency per request.

Q: What does continuous (in-flight) batching improve over static batching?
+ New requests can join as soon as others finish
- It makes every request finish at the same time, so none is left waiting
- It removes the need for a KV cache, which frees memory for more requests
- It only helps prefill
E: Static batches waste slots on finished sequences. Continuous batching keeps the batch full.

Q: Speculative decoding speeds up generation by doing what?
+ Drafting several tokens and checking them all at once
- Skipping every other token and filling the gaps in afterwards
- Lowering the temperature, so that the next token is easier to pick
- Running the big model on the CPU while the GPU prepares the next step
E: A small model writes the draft, and the big model accepts the prefix it agrees with. When the draft is often right, several tokens are accepted per big-model pass, and the output distribution is preserved.

Q: Weights of a 70-billion-parameter model in int4 take roughly how many GB?
= 70e9*0.5/1e9 ~ 3%
E: Half a byte per parameter: about 35 GB, versus 140 GB in fp16. Quality usually drops a little; measure it on your own task.

Q: Why does quantising weights to int8 usually need per-channel (or per-group) scales rather than one scale for the whole tensor?
+ Otherwise a few outliers use up the precision for every channel
- int8 can't represent negative numbers
- Per-tensor scales are slower
- Per-channel scales remove the need for calibration, which is the slowest part
E: One large outlier forces a coarse scale on the whole tensor. Finer-grained scales keep most values precise.

Q: Which metric best captures how responsive a chat product feels?
+ Time to first token, plus a steady stream
- Total tokens served per day, across all of the users
- GPU utilisation, averaged over the busiest hour of the day
- Model parameter count
E: Users feel the wait before anything appears, then the reading speed. Throughput matters for cost, not perceived speed.
:::

:::topic mlops fg-mlops MLOps & production
Q: What is the main purpose of a shadow deployment?
+ Comparing a new model on real traffic without using its answers
- Hiding the new model from competitors until the day it's announced
- Deploying to a backup region, so that an outage can't take it down
- Training on production data while the current model keeps serving
E: Shadow mode reveals real-world behaviour and errors before any user is affected.

Q: A churn model's inputs drift, but labels only arrive two months later. What can you monitor in the meantime?
+ The inputs' and predictions' distributions, and data quality
- Nothing until the labels arrive, because accuracy can't be known before then
- Only GPU utilisation
- The training loss
E: Drift in inputs or predictions doesn't prove accuracy dropped, but it's the earliest available signal to investigate.

Q: What does a population stability index (PSI) of 0.4 on a feature usually indicate?
+ The feature has shifted a lot since training
- No change: values under 0.5 are within normal variation
- The model's accuracy on that feature has fallen to 40%
- A small, harmless change
E: Common rules of thumb: under 0.1 stable, 0.1 to 0.25 moderate, over 0.25 a significant shift worth investigating.

Q: Which is the best example of a release gate for a new model version?
+ Block any version that doesn't beat the current one on a fixed test set
- Deploy on Fridays only, so that the weekend can be used to watch for problems
- Deploy if the training loss went down compared with the version in production
- Ask the author whether it's ready, and let them press the button themselves
E: Gates turn "is it better?" into checks that run every time, against an evaluation set you keep fixed. Latency and fairness checks belong in the gate too.

Q: Why use a canary release for a new model?
+ A problem reaches only a small share of users before you roll back
- To test it on synthetic data only
- To speed up training
- To deploy it to every region at once, so that all users get the same version
E: Limiting the blast radius makes mistakes cheap to undo.

Q: Feedback loops are a risk for which kind of system?
+ Recommenders, whose own recommendations shape the clicks they later train on
- Weather forecasts
- Image compression
- Spell checkers with fixed dictionaries
E: When predictions influence future training data, the model can reinforce its own biases. Exploration and logging propensities help.

Q: An ML service must answer within 100 ms at the 99th percentile. Why monitor p99, not the average?
+ The average hides slow tails; the users hitting the slowest 1% of requests are the ones who notice
- Averages can't be computed for latency
- p99 is always lower than the average
- The SLO mentions percentiles only for compliance reasons
E: A good average can coexist with painful tail latency, and tails grow under load.

Q: Why save a model as a plain format (weights plus JSON or safetensors) rather than a pickle in production?
+ Loading a pickle can run arbitrary code
- Pickles are always larger, because they store the class as well
- Pickles can't store NumPy arrays, which hold the weights
- JSON is faster to train
E: Treat model files as untrusted input. Safe formats contain data only.
:::

:::topic production fg-production Production ML
Q: A news feed is optimised for click-through rate. How can that hurt the business?
+ Clickbait can win clicks and lose readers' trust
- Click-through rate can't be measured accurately on small screens
- It makes the model too slow, because every click has to be logged
- It reduces the number of clicks that each article gets on average
E: Clicks are only a proxy for satisfaction and retention. Pair a proxy metric with guardrail metrics, such as hides, complaints and retention, and check the long-term effect.

Q: A service promises 99.9% availability over 30 days. How many minutes of downtime does its error budget allow?
= 43.2
E: $30 \times 24 \times 60 \times 0.001 = 43.2$ minutes. Teams spend the budget on risky releases and slow down when it runs low.

Q: When is batch prediction, computed ahead of time, a good fit?
+ When the inputs are known in advance and don't need the latest data, such as nightly recommendations for every user
- When each prediction depends on what the user just did
- When there are too many possible inputs to compute ahead
- When predictions must reflect data from the last few seconds
E: Batch prediction is cheap and simple but stale. Online prediction is fresh but needs low latency.

Q: A feature is computed with a SQL query for training and with separate application code at serving time. What is the risk?
+ The two versions drift apart, so the model sees unfamiliar values
- The SQL query will be too slow
- The model can't use features from two sources unless they share a primary key
- It makes the model easier to explain
E: This is training–serving skew. Define each feature once and use the same definition for training and serving, for example through a feature store.

Q: Which is an invariance test for a sentiment model?
+ Changing a person's name in a review shouldn't change the predicted sentiment
- Adding "not good" should make the sentiment more negative
- The model should get 90% accuracy on the test set
- The model should load in under a second
E: The other kind of behavioural test is a directional expectation, where a change should move the prediction one way.

Q: A model's overall accuracy is good, but users in one region complain. What would have caught this earlier?
+ Evaluating on slices, such as regions and new users
- A larger test set, drawn at random from the same population
- Training for more epochs, until every region has converged
- Checking the training loss
E: An average can hide a small group where the model does much worse. Choose slices that matter to the business and to fairness.

Q: What is the trade-off between continuing to train a model on fresh data and retraining it from scratch?
+ Continuing is cheaper but can forget older patterns
- Retraining from scratch is always better, but few teams can afford it
- Continuing training is impossible for neural networks with dropout
- There is no difference, as long as the learning rate stays the same
E: Many teams continue training often and retrain from scratch now and then, comparing the two.

Q: What does a model registry provide?
+ Versioned models with metadata, so deployments can be traced
- A store of training data
- A way to train models faster
- A dashboard of live predictions, with the inputs that produced each one of them
E: Being able to answer "which model made this prediction, trained on what data?" matters for debugging and audits.

Q: A model's predictions are sometimes wrong. How should the product be designed around that?
+ Make predictions easy to check, correct or ignore
- Hide the fact that a model is involved, so that users keep trusting it
- Only launch once the model is never wrong on the test set
- Ask users to report every error by email
E: Suggestions that are easy to ignore, such as autocomplete, tolerate errors well. Decisions that are hard to undo need more care. Where mistakes are costly, keep a person in the loop.
:::

:::topic system-design fg-system-design ML system design
Q: In an ML system design interview, what should you do first?
+ Clarify the goal, the users and how success is measured
- Choose the model architecture, because everything else depends on it
- Draw the database schema, starting with the table of training examples
- Estimate the GPU count, so that you know the design is affordable
E: Requirements drive every later choice. Jumping to a model before defining success is the most common mistake.

Q: Why do large recommender systems use a two-stage design: candidate generation, then ranking?
+ A heavy model is too slow for millions of items, but not for hundreds
- Ranking models can't handle more than 100 items
- It removes the need for features
- Candidate generation is more accurate than ranking, so it should always go first
E: Retrieval favours speed and recall; ranking favours precision with rich features on a few candidates.

Q: A search ranking model is trained on clicks. What bias must you account for?
+ Position bias: higher-ranked results get more clicks regardless of how relevant they are
- Users never click
- Clicks are always perfectly reliable labels
- Clicks only measure latency
E: Clicks reflect where results were shown as much as their quality. Use randomisation, propensity weighting or click models.

Q: For a ranked list with binary relevance $[1, 0, 1]$, what is DCG@3 using $\mathrm{DCG} = \sum_i \frac{rel_i}{\log_2(i + 1)}$?
= 1 + 1/log2(4) ~ 0.001
E: $\frac{1}{\log_2 2} + 0 + \frac{1}{\log_2 4} = 1 + 0.5 = 1.5$.

Q: In fraud detection, why is "the model's accuracy" a poor headline metric?
+ Fraud is rare, and the two kinds of mistake cost different amounts
- Accuracy can't be computed for fraud, because the labels come from customers
- Fraud models don't make predictions
- Accuracy stays at about 50% for fraud, however good the model has become
E: Choose thresholds by business cost: the value of caught fraud against the cost of false declines and manual reviews.

Q: Fraud labels (chargebacks) arrive weeks after the transaction. What does this mean for training and evaluation?
+ Recent fraud still looks legitimate, so wait or correct for it
- The labels can be ignored, because the model will learn fraud by itself
- Only the oldest data should be used, because its patterns are the most stable
- The model should be trained on its own predictions instead of the labels
E: Fresh transactions look clean only because their chargebacks haven't arrived yet. Training on them would teach the model that fraud is normal.

Q: A design needs 5,000 predictions per second, and each model replica handles 250 per second at the latency target. Allowing 2× headroom, how many replicas do you need?
= 2*5000/250 ~ 0
E: 5,000 / 250 = 20 replicas, doubled for headroom: 40.

Q: Which is a strong way to end an ML system design answer?
+ Explain how you'd evaluate, monitor and improve it, and name the risks
- List every model you know
- Say the system is finished
- Ask the interviewer for the answer they had in mind, and compare it with yours
E: Interviewers look for an engineer who will own the system after launch, not just pick a model.
:::

:::topic responsible fg-responsible Responsible ML
Q: Why doesn't removing a protected attribute, such as ethnicity, from the features make a model fair?
+ Other features, such as postcode, can stand in for it
- The model will crash without it, because its input shape has changed
- It always makes the model less accurate for everyone, including that group
- Protected attributes are never in the data anyway
E: Fairness has to be measured, which usually needs the attribute, even if the model doesn't use it.

Q: When groups have different base rates, which two properties can an imperfect classifier generally not have at the same time?
+ The same precision in every group, and the same false positive and false negative rates
- High accuracy and fast predictions
- Equal true positive rates and equal sample sizes
- Calibration and high accuracy
E: Chouldechova (2017) proved this for a classifier's decisions, and Kleinberg and others (2016) proved a similar result for risk scores. So choosing a fairness criterion is a choice about values.

Q: What does equal opportunity require of a classifier?
+ Equal true positive rates across groups: qualified people in every group are equally likely to be accepted
- Equal rates of positive predictions across groups
- Equal accuracy across groups
- Equal numbers of people from each group in the training data
E: Equal rates of positive predictions is demographic parity, a different and often conflicting criterion.

Q: Why does removing names from a dataset often fail to anonymise it?
+ Ordinary attributes, taken together, still identify people
- Names can be recovered from the file's metadata, even after they're deleted
- Anonymised data can't be used for training, so the names are put back
- Names are needed to link records, so a copy is always kept somewhere
E: Sweeney showed that ZIP code, birth date and sex alone identify most Americans. Differential privacy offers a guarantee that doesn't depend on guessing what attackers know.

Q: A counting query, whose answer changes by at most 1 when one person is added or removed, is answered with the Laplace mechanism at $\varepsilon = 0.5$. What is the scale $b$ of the noise?
= 2
E: $b = \Delta / \varepsilon = 1 / 0.5 = 2$. A smaller $\varepsilon$ means more privacy and more noise.

Q: What does DP-SGD do?
+ It clips each example's gradient and adds noise to the sum
- It trains on encrypted data
- It removes personal data from the training set before the first step of training
- It adds noise to the model's outputs only
E: Clipping limits how much any one example can change the model, and noise hides what's left. The algorithm also tracks the total privacy loss over training.

Q: What is a membership inference attack?
+ Working out whether a record was in the training data
- Stealing a model by querying it until a copy gives the same answers
- Adding poisoned examples to the training data to plant a hidden trigger
- Guessing a model's architecture
E: Overfit models are the most exposed. Membership itself can be sensitive, for example in a model trained on patients with one disease. Attackers often look for unusually confident predictions on the record.

Q: What is a backdoor attack on a model?
+ Poisoned training examples teach the model to behave normally except when a secret trigger appears in the input
- Guessing a password to the training server
- Querying the model until it reveals its weights
- Making small changes to an input at test time to fool the model
E: Backdoors are hard to find by testing, because the model behaves normally on ordinary inputs.

Q: What does contestability mean for an automated decision?
+ People affected can challenge it and have it changed
- The model can be retrained by anyone who disagrees with its outputs
- The decision is made twice by different models, and ties go to a person
- Users can see the model's weights and check the arithmetic themselves
E: It's a common requirement in regulation and governance frameworks for consequential decisions. People also need to be told that a decision was made, and its main reasons.
:::

:::exercise
id: exam-fg-topk
title: Top-k vector search
--- prompt
Write `top_k(query, matrix, k)`. `query` is a 1-D vector and `matrix` holds one document vector per row. Return the indices of the `k` rows with the highest **cosine similarity** to the query, best first. Break ties by lower index. Return a Python list of ints.
--- starter
import numpy as np


def top_k(query, matrix, k):
    # TODO
    return []
--- solution
import numpy as np


def top_k(query, matrix, k):
    q = np.asarray(query, dtype=float)
    m = np.asarray(matrix, dtype=float)
    sims = (m @ q) / (np.linalg.norm(m, axis=1) * np.linalg.norm(q))
    return [int(i) for i in np.argsort(-sims, kind='stable')[:k]]
--- tests
import numpy as np

docs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [10.0, 0.1], [-1.0, 0.0]])
assert top_k([1.0, 0.0], docs, 2) == [0, 3], 'cosine ignores length: [10, 0.1] is nearly as aligned as [1, 0]'
assert top_k([0.0, 2.0], docs, 3) == [1, 2, 3]
assert top_k([1.0, 1.0], docs, 1) == [2]
assert top_k([1.0, 0.0], np.array([[2.0, 0.0], [3.0, 0.0]]), 2) == [0, 1]
tied = np.array([[1.0 + i % 5, 0.0] if i % 2 else [0.0, 1.0] for i in range(60)])
assert top_k([1.0, 0.0], tied, 6) == [1, 3, 5, 7, 9, 11], 'every odd row points exactly along the query: break ties by the lower index'
:::

:::exercise
id: exam-fg-int8
title: Symmetric int8 quantisation
--- prompt
Write `quantize(w)` and `dequantize(q, scale)`. `quantize` returns `(q, scale)` with `scale = max(|w|) / 127` and `q = round(w / scale)` as an `int8` array, so the largest magnitude maps to ±127. If `w` is all zeros, use `scale = 1.0`. `dequantize` returns `q * scale` as floats.
--- starter
import numpy as np


def quantize(w):
    # TODO
    return np.zeros_like(w, dtype=np.int8), 1.0


def dequantize(q, scale):
    # TODO
    return q.astype(float)
--- solution
import numpy as np


def quantize(w):
    w = np.asarray(w, dtype=float)
    m = np.abs(w).max()
    scale = m / 127 if m > 0 else 1.0
    return np.round(w / scale).astype(np.int8), float(scale)


def dequantize(q, scale):
    return q.astype(float) * scale
--- tests
import numpy as np

w = np.array([0.5, -1.27, 0.0, 1.0])
q, s = quantize(w)
assert q.dtype == np.int8 and np.isclose(s, 0.01)
assert list(q) == [50, -127, 0, 100]
assert np.allclose(dequantize(q, s), w, atol=s / 2 + 1e-12)
q0, s0 = quantize(np.zeros(3))
assert s0 == 1.0 and not q0.any()
rng = np.random.default_rng(0)
big = rng.normal(size=1000)
qb, sb = quantize(big)
assert np.abs(dequantize(qb, sb) - big).max() <= sb / 2 + 1e-12, 'rounding error is at most half a step'
q, s = quantize(np.array([0.05, -0.2]))
assert np.isclose(s, 0.2 / 127) and list(q) == [32, -127], 'small weights use the full range too'
:::

:::exercise
id: exam-fg-psi
title: Population stability index
--- prompt
Write `psi(expected, actual, eps=1e-4)` for two lists of bin shares (each sums to 1). Clip every share to at least `eps`, then return $\sum_i (a_i - e_i)\ln(a_i / e_i)$ as a float.
--- starter
import numpy as np


def psi(expected, actual, eps=1e-4):
    # TODO
    return 0.0
--- solution
import numpy as np


def psi(expected, actual, eps=1e-4):
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))
--- tests
import math

assert psi([0.25, 0.25, 0.5], [0.25, 0.25, 0.5]) == 0.0
assert math.isclose(psi([0.5, 0.5], [0.9, 0.1]), 0.4 * math.log(1.8) + 0.4 * math.log(5))
value = psi([1.0, 0.0], [0.5, 0.5])
assert math.isfinite(value) and value > 1
assert psi([0.2, 0.8], [0.8, 0.2]) == psi([0.8, 0.2], [0.2, 0.8]), 'PSI is symmetric in its two arguments'
assert math.isclose(psi([0.5, 0.5], [1.0, 0.0]), 4.604318, abs_tol=1e-6), 'an empty bin counts as a share of eps, in either argument'
:::
