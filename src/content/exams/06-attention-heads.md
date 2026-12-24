---
track: attention-heads
title: Attention Heads exam
minutes: 45
questions: 27
coding: 1
coding_points: 3
pass: 70
---
This exam covers the specialist domains: vision, language, multimodal models, time series, recommender systems, graphs and causal inference. Questions are drawn from every module, so a pass shows breadth across the field rather than depth in one corner of it. Expect some arithmetic, some design judgement and one coding task.

:::topic vision ah-vision Computer vision
Q: A 3×3 convolution maps 64 input channels to 128 output channels, with a bias for each output channel. How many parameters does it have?
= 73856
E: Each of the 128 filters has $3 \times 3 \times 64 = 576$ weights and one bias: $128 \times 577 = 73{,}856$.

Q: Two 3×3 convolutions with stride 1 are stacked. What is the receptive field of one output pixel, in pixels along each side?
= 5
E: Each 3×3 layer widens the receptive field by 2: $1 + 2 + 2 = 5$. Two stacked 3×3 layers see as much as one 5×5 layer, with fewer weights ($18C^2$ against $25C^2$) and an extra nonlinearity.

Q: Why is a depthwise separable convolution so much cheaper than a standard one?
+ It filters each channel on its own, then mixes channels with a 1×1 convolution
- It halves the number of output channels
- It skips every other pixel, like a stride of 2
- It removes the bias terms, which make up most of the cost when there are many channels
E: Splitting spatial filtering from channel mixing is the idea behind MobileNet and Xception. With $k = 3$ and many channels, it cuts compute by roughly 8 to 9 times. The cost per position falls from about $k^2 C C'$ to $k^2 C + C C'$.

Q: A predicted box and a ground-truth box overlap in an area of 20. The predicted box has area 40 and the ground-truth box area 30. What is their IoU?
= 0.4
E: IoU is the intersection over the union: $20 / (40 + 30 - 20) = 20/50 = 0.4$.

Q: What problem does the focal loss solve in one-stage detectors?
+ Easy background swamps the loss, so it down-weights easy examples
- Boxes for the same object overlap, so it merges them during training
- Small objects disappear at low resolution, so it upsamples the feature map
- Inference is slow, so it prunes the anchors first
E: Lin and others (2017) showed that the imbalance, not the one-stage design itself, was why one-stage detectors trailed two-stage ones. The focal loss closed the gap. It works by scaling each example's loss by $(1-p_t)^\gamma$.

Q: What does non-maximum suppression do?
+ It keeps the best of several overlapping boxes
- It removes boxes whose score is below the class's average score
- It merges all boxes in an image into one box per class
- It suppresses the background class during training
E: Detectors fire several times on one object. Among boxes of the same class that overlap by more than a threshold IoU, NMS keeps the highest-scoring one and discards the rest.

Q: DETR needs no non-maximum suppression. Why not?
+ It's trained to match each object with exactly one prediction
- It uses so many anchors that duplicates cancel out
- It can only detect one object per image
- Its transformer backbone never produces boxes that overlap with one another
E: The Hungarian matching assigns each ground-truth object to exactly one prediction. A second prediction of the same object is matched to "no object" and pushed to predict nothing.

Q: A Vision Transformer splits a 224 × 224 image into 16 × 16 patches. How many patch tokens does it process, not counting the class token?
= 196
E: $224/16 = 14$ patches per side, and $14^2 = 196$. Halving the patch size to 8 would give 784 tokens, and attention cost grows with the square of that.

Q: Why did the original Vision Transformer need far more pretraining data than a ResNet to match it?
+ It has to learn locality, which a convolution has built in
- Transformers can't be trained with data augmentation, so need real images
- Its patches discard most of the pixels
- It has far fewer parameters than a ResNet, so it learns less per image
E: Weaker inductive biases cost data. DeiT later reached good results on ImageNet alone with strong augmentation, regularisation and distillation from a CNN teacher.

Q: In SimCLR-style contrastive learning, which pairs are treated as positives?
+ Two differently augmented views of the same image
- Two images with the same label
- An image and its caption
- Two images with similar colour histograms
E: There are no labels. The other images in the batch serve as negatives, which is why large batches help.

Q: BYOL and SimSiam learn without negative pairs. What stops them collapsing to a constant output?
+ An asymmetry between the two branches
- A very large set of negatives stored in a memory bank
- Weight decay alone, which keeps the outputs from shrinking
- Labels from a small annotated subset, used every few steps
E: Without negatives, the trivial solution is to output the same vector for everything. One branch has a predictor, and the other has a stop-gradient or a slowly updated target network. That makes the trivial solution unstable in practice, as the SimSiam ablations showed.

Q: MAE pretraining masks out about 75% of an image's patches, far more than BERT's 15% of tokens. Why so many?
+ With few gaps, copying from neighbouring patches would be enough
- To save memory, since the loss is computed only on the visible patches
- Because a ViT cannot process more than a quarter of the patches
- To make the task as easy as BERT's
E: Images are highly redundant, so a low mask ratio could be solved by interpolation. A high one forces the model to learn about objects and scenes. It also makes pretraining cheap, because MAE's encoder processes only the visible quarter.
:::

:::topic language ah-language Language
Q: Why does TF-IDF give a word like "the" a weight near zero?
+ It appears in nearly every document, so its IDF is close to 0
- It is on a stop-word list that TF-IDF removes before it counts anything
- It is too short to carry meaning, and TF-IDF divides by word length
- Its term frequency is always 1
E: IDF rewards words that distinguish documents. A word in every document distinguishes none.

Q: BM25 improves on raw TF-IDF scoring in two main ways. Which pair?
+ Term frequency saturates, so each extra occurrence adds less, and scores are normalised by document length
- It uses word embeddings, and it weights words by attention
- It stems words, and it removes punctuation
- It weights words by their position, and it ignores rare words
E: BM25's $k_1$ controls saturation and $b$ controls length normalisation. It remains a strong first-stage retriever and a standard baseline.

Q: A bigram language model reaches a perplexity of 50 on a test set. Roughly what does that mean?
+ It's as unsure as if choosing among 50 equally likely words
- It gets 50% of the next words right, the same as tossing a coin
- It has seen 50 distinct bigrams that start with the current word
- Its loss is 50 nats per word, averaged over the whole test set
E: Perplexity is the exponential of the average cross-entropy per word. Lower is better.

Q: Training a seq2seq decoder with teacher forcing can cause which problem?
+ Exposure bias: it never practises continuing from its own mistakes
- Vanishing gradients in the encoder
- The decoder learns to copy the input
- Length bias: the model can only produce outputs exactly as long as the input
E: Errors at test time can compound because the model never practised recovering from them. Scheduled sampling and sequence-level training are attempts to address it.

Q: With beam search, a wider beam sometimes produces worse translations, often ones that are too short. Why?
+ The model favours short outputs, and a wider beam finds them
- A wider beam falls back to greedy decoding whenever two scores tie
- A wider beam ignores the model's probabilities
- Beam search adds random noise, which grows with the width of the beam
E: Every extra token multiplies in a probability below 1, so short outputs score well. A wider beam makes fewer search errors, which exposes this model error: too much probability on short or empty outputs. Length normalisation divides the log probability by a function of the length.

Q: In BERT's masked language modelling, 15% of tokens are chosen for prediction. What happens to those tokens in the input?
+ 80% are replaced by [MASK], 10% by a random token, and 10% are left unchanged
- All are replaced by [MASK]
- All are deleted from the sequence
- Half are replaced by [MASK] and half by random tokens
E: The [MASK] token never appears when the model is fine-tuned, so keeping some tokens unchanged or random stops the model from only learning to handle [MASK].

Q: For which job is a fine-tuned encoder such as BERT usually a better choice than a large generative LLM?
+ Classifying millions of short texts a day into a fixed set of labels, cheaply and quickly
- Writing long, fluent answers to open-ended questions
- Holding a multi-turn conversation
- Following new instructions without any training examples
E: A small encoder fine-tuned on labelled data is fast, cheap and often as accurate as a much larger model for classification, tagging and extraction.

Q: Why can bi-encoders search millions of documents in milliseconds while cross-encoders can't?
+ They embed every document once, ahead of time
- They use smaller vocabularies, so each document takes less time to read
- They can process documents longer than one sentence, and cross-encoders can't
- They don't use transformers, so they need no GPU at query time
E: At query time a bi-encoder only compares vectors. A cross-encoder must run the whole model on every query–document pair. That's why the usual pipeline retrieves candidates with a bi-encoder (or BM25) and reranks the top few with a cross-encoder.

Q: A sentence-embedding model is trained contrastively with in-batch negatives. Why does a larger batch usually help?
+ Each query is contrasted with more negatives, a harder task
- A larger batch uses less memory per example
- Larger batches remove the need for a temperature, which is hard to tune by hand
- The positives become easier to find
E: With in-batch negatives, the batch size sets the number of negatives. Mined hard negatives help for the same reason.

Q: A reference transcript has 10 words. The recogniser's output has 2 substituted words, 1 deleted word and 1 inserted word. What is the word error rate?
= 0.4
E: WER $= (S + D + I)/N = (2 + 1 + 1)/10 = 0.4$. Because insertions count, WER can exceed 1.

Q: What problem does CTC solve in speech recognition?
+ Training without knowing which frame belongs to which letter
- Removing background noise from the audio before it reaches the model
- Converting the waveform into a log-mel spectrogram the model can read
- Translating speech into another language
E: The audio is far longer than the text, and nobody labels the frames. CTC sums over every possible alignment, with a blank symbol between repeats.
:::

:::topic multimodal ah-multimodal Multimodal models
Q: How does CLIP classify an image into one of several classes without any training on those classes?
+ By comparing the image with a text prompt for each class
- By generating a caption and searching it for the class names
- By fine-tuning a small head on a few examples of each class
- By comparing the image with stored example images of each class
E: It picks the class whose prompt, such as "a photo of a dog", has the embedding most similar to the image's. Prompt engineering and averaging several prompts per class (prompt ensembling) improve zero-shot accuracy noticeably.

Q: What objective trains CLIP?
+ Matching each image to its own caption among a whole batch's
- Predicting each caption word by word from the image, as a captioning model does
- Reconstructing the image from its caption
- Classifying images into the 1,000 ImageNet classes
E: The loss is contrastive and symmetric: every caption must pick out its own image too. This was far more efficient than predicting the exact caption text, which is what made training on hundreds of millions of pairs feasible.

Q: SigLIP replaces CLIP's softmax over the batch with what?
+ A separate yes-or-no loss on each image–text pair
- A mean squared error between the image and the text embeddings
- A triplet loss with one hard negative for each image in the batch
- A generative captioning loss
E: Each pair gets its own sigmoid loss: match or no match. Without a batch-wide softmax, the loss is simpler to distribute and works well even at smaller batch sizes.

Q: How does a typical open vision-language model (LLaVA-style) feed an image to its language model?
+ As extra tokens, made from the image's patch features
- As a text caption, written by a separate captioning model
- As pixel values, which are added to the language model's vocabulary
- As a single token that summarises the whole image in one vector
E: A vision encoder produces the patch features, and a small projector maps them into the language model's embedding space. Other designs use a resampler with learned queries (to cap the number of visual tokens) or cross-attention layers inside the language model.

Q: What is the usual two-stage recipe for training such a model?
+ Train the projector alone first, then fine-tune it with the language model
- First train the language model from scratch on images, then on text
- Train everything end to end from random initialisation in one stage
- First fine-tune the vision encoder on ImageNet, then freeze it and train everything else
E: Stage one uses image–caption pairs to align the two spaces cheaply, with the encoder and language model frozen. Stage two uses visual instruction data to teach the model to follow instructions about images.

Q: Why do vision-language models often split a high-resolution image into tiles?
+ So that they can read fine detail, such as small text
- So that they need no vision encoder, which is the slowest part
- So that every input is square, the only shape a language model accepts
- To reduce the number of visual tokens
E: The vision encoder works at a fixed, small resolution, so tiles keep the detail. The cost is many more visual tokens, which means longer sequences and slower inference.

Q: In classifier-free guidance, raising the guidance scale typically does what?
+ Makes images follow the prompt more closely and look more saturated, while reducing their diversity
- Makes generation faster
- Makes images more diverse but less faithful to the prompt
- Has no effect once the model is trained
E: Guidance extrapolates from the unconditional prediction towards the conditional one. Too much produces oversaturated, stereotyped images.

Q: Why do most image generators run diffusion in the latent space of an autoencoder rather than on pixels?
+ The denoising network has far fewer positions to process
- Pixels can't be noised, because their values are whole numbers
- Latent spaces remove the need for a text encoder and its prompts
- It makes images sharper than pixel-space diffusion ever could
E: Compressing a 512 × 512 image to a 64 × 64 latent cuts the number of positions by 64, which is what made high-resolution text-to-image models practical.

Q: What does FID measure?
+ How far apart the features of generated and real images are
- The fraction of generated images that a classifier labels correctly
- How closely each image matches its prompt
- The pixel-wise error between generated and real images
E: It's the distance between the mean and covariance of Inception-network features of the two sets, and lower is better. FID captures both quality and diversity, but not prompt alignment, which CLIP score or human preference studies measure.
:::

:::topic time-series ah-time-series Time series
Q: Which of these series is most likely to be stationary?
+ The day-to-day percentage changes of a stock's price
- A stock's price itself
- Monthly sales with a strong yearly pattern
- A country's population over a century
E: Prices behave like a random walk, and trends or seasons make a series's mean change over time. Returns are much closer to stationary.

Q: For monthly data, what does a seasonal naive forecast predict for next March?
+ The value from last March
- The average of all past values
- The value from last month
- A straight-line extrapolation of the last year
E: It's the baseline every seasonal forecasting model must beat, and it is surprisingly hard to beat.

Q: Why is it risky to regress one trending series on another unrelated trending series?
+ They look strongly correlated even when they're unrelated
- Trending series always have missing values at the start and the end
- The regression can't be fitted when both of the series trend upwards
- The coefficients will always be zero
E: Difference the series, or test whether the residuals are stationary, before believing such a relationship.

Q: Holt–Winters exponential smoothing updates which three components?
+ Level, trend and seasonality
- Mean, variance and skewness of the last season's values
- The AR, I and MA terms, one after the other at each step
- The input, forget and output gates of a small network
E: Each component has its own smoothing parameter. The ETS framework generalises the method, with additive or multiplicative errors, trends and seasons, and gives prediction intervals.

Q: A series's partial autocorrelation function cuts off sharply after lag 2, while its autocorrelation function decays gradually. Which model does that suggest?
+ AR(2)
- MA(2)
- White noise
- A random walk
E: An AR($p$) process has a PACF that cuts off after lag $p$; an MA($q$) process has an ACF that cuts off after lag $q$.

Q: You forecast daily demand 7 days ahead with a gradient-boosted model. Which feature leaks the future?
+ A rolling mean of demand over the 7 days ending on the target day
- Demand exactly 7 days before the target day
- The target day's day of the week
- A promotion that was scheduled in advance for the target day
E: At forecast time, the 6 days before the target haven't happened yet. Features must use only what is known at the moment the forecast is made.

Q: Why is MAPE a misleading error measure for many forecasting problems?
+ It explodes near zero, and it punishes over-forecasts more
- It cannot be computed for more than one series
- It ignores the size of the errors
- It is always lower than the mean absolute error, which hides the largest mistakes
E: For one actual value, an under-forecast can cost at most 100% but an over-forecast can cost any amount. So models tuned to it tend to under-forecast.

Q: MASE divides a forecast's mean absolute error by what?
+ The in-sample error of a naive forecast
- The mean of the actual values
- The standard deviation of the series over the test period
- The error of the best model in the comparison
E: A MASE below 1 beats that naive (or seasonal naive) baseline. It is scale-free, so it can be averaged across series of very different sizes, and it doesn't break down near zero.

Q: What does rolling-origin evaluation (backtesting) do?
+ It trains up to a cutoff, tests after it, and moves on
- It shuffles the observations and runs k-fold cross-validation
- It evaluates the model only on the first year of the data
- It trains on the most recent data and tests on the oldest
E: The cutoff moves forward, so the model never trains on the future. Shuffled cross-validation would leak it. A gap between the training data and the forecast period can mimic data that arrives late.

Q: In a quantile forecast at the 0.9 quantile, the pinball loss penalises an under-forecast how heavily, compared with an over-forecast of the same size?
= 9
E: Under-forecasts cost $0.9$ per unit and over-forecasts $0.1$ per unit, a ratio of 9. Minimising it gives the 90th percentile of the predictive distribution.
:::

:::topic recsys ah-recsys Recommender systems
Q: How does implicit feedback, such as views or clicks, differ most importantly from explicit ratings?
+ A missing interaction isn't a negative: the user may simply never have seen the item
- Implicit feedback is always more accurate
- Implicit feedback includes negative ratings
- There is less of it than explicit feedback
E: That's why implicit-feedback methods weight observed and unobserved items differently, or sample negatives, rather than treating every missing cell as a dislike.

Q: In implicit ALS (Hu, Koren and Volinsky, 2008), what confidence does each user–item cell get in the loss?
+ $1 + \alpha r_{ui}$ for items they used, and 1 for all the others
- 1 for the items they interacted with, and 0 for the rest, which are ignored
- The user's rating of the item
- A random weight resampled each epoch
E: Here $r_{ui}$ counts the interactions. Counting every cell, with low confidence for the missing ones, is what lets ALS learn from implicit data without sampling.

Q: What does BPR (Bayesian personalised ranking) train on?
+ Triples: a user, an item they chose and one they didn't
- The user's explicit ratings, with squared error on each one
- Pairs of users with similar histories
- The position of each item in the user's history, as a sequence
E: It pushes the first item's score above the second's. BPR optimises a smooth version of the AUC for each user, which suits ranking with implicit feedback.

Q: A two-tower retrieval model trained with in-batch negatives tends to under-recommend popular items. Why, and what's the standard fix?
+ They turn up as negatives too often; subtract the log of their frequency
- Popular items have shorter embeddings; normalising the embeddings fixes it
- The batch is too large for them; halving it and training for longer fixes it
- Popular items are cold-start items; adding content features for them fixes it
E: In-batch negatives are sampled in proportion to frequency, so the softmax is biased against frequent items unless it's corrected. This is called the logQ correction.

Q: A click-through model was trained after keeping only 10% of the non-clicked examples. For one ad it outputs 0.5. What is the calibrated click probability?
= 1/11 ~ 2%
E: Downsampling negatives by $w = 0.1$ multiplies the odds by 10. Correct with $p = q / (q + (1-q)/w) = 0.5 / (0.5 + 5) = 1/11 \approx 0.091$.

Q: How do factorisation machines model every pairwise feature interaction in linear time?
+ They give each feature a short vector and rewrite the sum over pairs
- They only model interactions between adjacent features
- They hash pairs of features into a fixed number of buckets, and sum over those
- They sample a random subset of pairs at each step
E: The sum over all pairs of dot products equals half of a square of sums minus a sum of squares. That turns an $O(k n^2)$ sum into $O(k n)$, which is what made FMs practical for sparse data with many features.

Q: Why can metrics computed by ranking the held-out item against 100 randomly sampled items mislead?
+ They can rank models in a different order than the full ones do
- They take much longer to compute than rankings of the full catalogue
- They always favour the popularity baseline over every trained model
- They can only be used for explicit ratings
E: Krichene and Rendle (2020) showed sampled metrics can be inconsistent with the full metrics they approximate. The sampled scores are also inflated.

Q: Why should recommender data usually be split by time rather than at random?
+ Otherwise the model trains on events after its test cases
- Random splits are slower to compute when there are many users
- Time splits produce larger test sets, so the scores vary less
- A random split removes all cold-start users from the test set
E: Training on later events leaks the future and inflates scores. In deployment the model always predicts the future from the past, so the evaluation should do the same.

Q: Items at the top of a list get more clicks whatever their relevance. How can a model learn from such logs without simply learning position?
+ Weight each click by how rarely its position gets looked at
- Remove all clicks on the first position, and train on whatever else remains
- Show items in random order forever
- Count only items that were never clicked
E: This is inverse propensity weighting, with the propensities estimated from small randomised experiments. Alternatively, include position as a feature during training and set it to a fixed value when scoring.

Q: How does interleaving compare two ranking models?
+ It mixes both rankings in one list and sees which gets the clicks
- It shows half of the users one model and half of them the other model
- It averages the two models' scores
- It asks users to rate both of the rankings when shown them side by side
E: Each user effectively compares both rankers at once, which removes the variation between users from the comparison. So it can detect differences with far fewer users than an A/B test.
:::

:::topic graphs ah-graphs Graph learning
Q: A graph convolutional network layer computes $\sigma(\tilde D^{-1/2} \tilde A \tilde D^{-1/2} H W)$. What is $\tilde A$?
+ The adjacency matrix with self-loops added, $A + I$
- The graph Laplacian
- The adjacency matrix squared
- A learned attention matrix
E: Self-loops let each node keep its own features, and the symmetric normalisation by degrees keeps high-degree nodes from dominating.

Q: Adding more and more GCN layers usually makes node classification worse. What is the main reason?
+ Repeated averaging makes all the nodes look alike
- The weight matrices become too large to fit in memory
- The graph gains new edges at each layer, until all nodes are linked
- The gradients explode because of the self-loops at every node
E: This is called over-smoothing, and it's one reason GNNs are usually shallow, with two or three layers, unlike CNNs.

Q: What does over-squashing refer to?
+ Too much distant information squeezed through a few edges
- Node features being normalised until the rare ones vanish from the graph
- The adjacency matrix being too sparse to store
- Too many self-loops in the graph
E: Information from exponentially many distant nodes has to fit into fixed-size vectors. That limits how well message passing can use long-range interactions. Graph rewiring and graph transformers are two responses.

Q: Standard message-passing GNNs can tell apart at most the graphs that which test can tell apart?
+ The 1-dimensional Weisfeiler–Lehman test (colour refinement)
- The graph isomorphism test, exactly
- The spectral clustering test
- A depth-first search
E: Xu and others (2019) proved the bound and showed that GIN, with sum aggregation and an MLP, reaches it.

Q: Why does GIN aggregate neighbours with a sum rather than a mean or a max?
+ A sum can count neighbours, which a mean or a max can't
- A sum is cheaper to compute than a mean, which needs a division
- A sum keeps the representation from growing as layers are added
- A mean cannot be differentiated
E: Mean and max lose the count of neighbours, so they can't distinguish some multisets. For example, one neighbour with a feature looks the same to them as two neighbours with it.

Q: How does GraphSAGE make GNNs practical on graphs with billions of edges?
+ It samples a fixed number of neighbours for each node
- It precomputes a power of the full adjacency matrix and stores it
- It ignores the node features and uses only the graph's structure
- It trains one embedding per node, like a very large lookup table
E: Sampling bounds the cost per node, and the learned aggregators also work for nodes the model hasn't seen. PinSage used the same idea at Pinterest, with random walks to choose important neighbours.

Q: GATv2 was proposed because the original GAT's attention is "static". What does that mean?
+ Every query node ranks its possible neighbours in the same order
- The attention weights never change during training
- Each node attends only to itself
- The attention is computed once before training starts, and then it's reused
E: The two nodes' contributions are combined linearly before the nonlinearity. Moving the nonlinearity before the final dot product lets the ranking depend on the query node, which Brody and others (2022) called dynamic attention.

Q: In TransE, when is a triple (head, relation, tail) scored as plausible?
+ When the head's embedding plus the relation's vector lies close to the tail's embedding
- When the head and tail embeddings are orthogonal
- When the relation's matrix maps the head exactly onto the tail
- When the head and tail have the same degree
E: Its simplicity is also a weakness: a symmetric relation would need its vector to be zero, which is why models such as RotatE and ComplEx followed.

Q: What do "filtered" ranking metrics change when evaluating knowledge graph completion?
+ Other true triples are removed before the test one is ranked
- Only the most frequent relations are evaluated
- Triples with rare entities are filtered out of the test set beforehand
- Predictions below a confidence threshold are discarded as uncertain
E: For a query like (France, shares a border with, ?), several entities are correct. Without filtering, ranking any of them above the test answer counts as an error.

Q: When splitting a graph's edges for link prediction, what must happen to the test edges during training?
+ They must be taken out of the message-passing graph
- They must be duplicated, so that the model sees each of them twice
- They must be kept but given a weight of zero in the loss only
- Nothing, because message passing can't leak information about edges
E: Otherwise the model sees the very links it's asked to predict. It's an easy leak to miss, because the test edges never appear in the loss.
:::

:::topic causal ah-causal Causal inference
Q: What is the fundamental problem of causal inference?
+ We see only one potential outcome for each unit
- Randomised experiments are always too expensive to run on enough people
- Correlations are never zero
- Every treatment has side effects
E: The other outcome, the counterfactual, is missing for everyone. Causal methods are ways of estimating averages of the missing outcomes under assumptions.

Q: In a causal graph, what happens if you condition on a collider, a variable caused by two others?
+ It opens a path between its two causes, creating an association between them even if they're independent
- It blocks every path through it
- It removes confounding between them
- Nothing, because colliders don't affect associations
E: Restricting to admitted students, for example, can make test scores and interview skill look negatively related even if they're unrelated in all applicants.

Q: You want the total effect of a new feature on user retention. Which variable should you NOT adjust for?
+ How much users engaged with the product after they received the feature
- The users' activity in the month before the experiment
- The users' country
- The device each user had before the feature launched
E: Engagement after treatment is a mediator: part of the effect flows through it. Adjusting for it removes that part of the effect, and can open collider paths too.

Q: An A/B test's metric has a correlation of 0.6 with the same metric measured before the test. By what fraction can CUPED reduce the variance of the estimated effect?
= 0.36
E: Adjusting with the pre-experiment covariate multiplies the variance by $1 - \rho^2 = 1 - 0.36$, so it removes 36%. That is like running the test with about 56% more users.

Q: An A/B test was designed as a 50/50 split, but 50.8% of 200,000 users landed in the treatment. What should you do?
+ Look for a bug: a split this uneven is far too unlikely by chance
- Nothing: 50.8% is close enough to 50%
- Reweight the groups to 50/50 and analyse the experiment as you usually would
- Stop the test and declare the treatment the winner, since more users chose it
E: This is a sample ratio mismatch. With 200,000 users, the standard deviation of the treatment share is about 0.11 percentage points, so 0.8 points is about 7 standard deviations from 50%. Don't trust any results until you've found the cause in the assignment or the logging.

Q: Why is it a problem to check an A/B test's p-value every day and stop as soon as it falls below 0.05?
+ Each look is another chance for noise to cross the line
- p-values can't be computed before the test has ended, only estimated
- It makes the test take longer than one with a fixed sample size
- The effect estimate becomes biased towards zero with every look
E: The false positive rate ends up far above 5%. Sequential tests are designed for monitoring. They keep the false positive rate at its stated level over all the planned looks or, for always-valid methods, however often you look.

Q: How does inverse probability weighting estimate an average treatment effect from observational data?
+ It weights each unit by the inverse of its treatment's probability
- It drops every unit whose propensity score is below 0.5
- It matches each treated unit to the untreated unit with the closest outcome
- It weights units by how much their outcomes changed
E: Treated units get $1/e(x)$ and untreated ones $1/(1-e(x))$, where $e(x)$ is the propensity score. In the weighted population, treatment no longer depends on the measured covariates. Extreme propensities give extreme weights, which is why checking overlap matters and weights are sometimes trimmed.

Q: What does a doubly robust estimator of a treatment effect need, to be consistent?
+ Either the outcome model or the propensity model to be right
- Both the outcome model and the propensity model to be exactly right
- Neither model to be right, as long as there are enough observations
- The treatment to have been randomised
E: It combines both models so that one can make up for errors in the other, and it's the basis of double machine learning.

Q: What assumption does difference-in-differences rely on?
+ Without treatment, both groups would have changed equally
- The two groups had identical outcomes before the treatment began
- The treatment was assigned at random, with equal group sizes
- The outcome doesn't change over time unless there's a treatment
E: This is the parallel trends assumption. The groups can differ in level, but not in trend. Plotting the trends before treatment is the usual first check.

Q: What must a valid instrumental variable do?
+ Affect the outcome only through the treatment
- Be correlated with the outcome, but not with the treatment itself
- Be measured after the treatment
- Perfectly predict who gets the treatment
E: It must also affect the treatment, and share no causes with the outcome. With a binary instrument it estimates the effect for compliers, those whose treatment the instrument changes: the local average treatment effect.

Q: How does a T-learner estimate heterogeneous treatment effects?
+ It fits one outcome model on treated units and another on untreated units, and estimates each unit's effect as the difference between their predictions
- It fits one model with the treatment as a feature and reads off its coefficient
- It trains a classifier to predict who was treated
- It compares the average outcomes of the two groups
E: An S-learner uses a single model with the treatment as a feature; an X-learner adds a second stage that helps when the groups differ greatly in size.
:::

:::exercise
id: exam-ah-nms
title: Non-maximum suppression
--- prompt
Write `nms(boxes, scores, threshold)`. `boxes` is an `(n, 4)` NumPy array of boxes `[x1, y1, x2, y2]` (with `x1 < x2` and `y1 < y2`) and `scores` an array of `n` scores. Go through the boxes from the highest score to the lowest. Keep a box unless its IoU with a box already kept is **greater than** `threshold`. Return the indices of the kept boxes as a list, highest score first.
--- starter
import numpy as np


def nms(boxes, scores, threshold):
    # TODO
    return list(np.argsort(-np.asarray(scores)))
--- solution
import numpy as np


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def nms(boxes, scores, threshold):
    keep = []
    for i in np.argsort(-np.asarray(scores), kind='stable'):
        if all(iou(boxes[i], boxes[j]) <= threshold for j in keep):
            keep.append(int(i))
    return keep
--- tests
import numpy as np

boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0, 0, 10, 10.5]], dtype=float)
scores = np.array([0.9, 0.8, 0.7, 0.95])
assert nms(boxes, scores, 0.5) == [3, 2], 'boxes 0 and 1 overlap box 3, the best, too much'
assert nms(boxes, scores, 0.99) == [3, 0, 1, 2], 'with a high threshold nothing is suppressed'
assert nms(boxes[[0, 2]], scores[[0, 2]], 0.0) == [0, 1], 'boxes that do not touch are both kept'
assert nms(boxes[:2], np.array([0.1, 0.2]), 0.6) == [1], 'their IoU is 81/119, about 0.68, so the lower-scoring box goes'
assert nms(boxes[:2], np.array([0.1, 0.2]), 0.7) == [1, 0], 'an IoU of 0.68 is below 0.7, so both stay'
mixed = np.array([[0, 0, 4, 2], [1, 1, 7, 2], [0, 5, 4, 6], [3, 1, 5, 7]], dtype=float)
order = np.array([0.9, 0.8, 0.7, 0.6])
assert nms(mixed, order, 0.28) == [0, 1, 2, 3], 'the largest IoU is 3/11, about 0.27, so all four stay'
assert nms(mixed, order, 0.26) == [0, 2, 3], 'box 1 overlaps box 0 by 3/11; box 2 is above both and touches neither'
assert nms(mixed, order, 0.06) == [0, 2], 'box 3 overlaps box 2 by 1/15'
assert nms(mixed[[0, 3]], order[:2], 0.05) == [0] and nms(mixed[[0, 3]], order[:2], 0.06) == [0, 1], 'the IoU of boxes 0 and 3 is 1/19'
assert nms(mixed[[1, 3]], order[:2], 0.12) == [0] and nms(mixed[[1, 3]], order[:2], 0.13) == [0, 1], 'the IoU of boxes 1 and 3 is 2/16'
assert nms(mixed[[2, 3]], order[:2], 0.08) == [0, 1], 'the IoU of boxes 2 and 3 is 1/15, about 0.067'
:::

:::exercise
id: exam-ah-gcn
title: A graph convolution layer
--- prompt
Write `gcn_layer(A, H, W)`. `A` is an `(n, n)` symmetric adjacency matrix of 0s and 1s with no self-loops, `H` the `(n, d)` node features and `W` a `(d, k)` weight matrix. Add self-loops ($\tilde A = A + I$), compute each node's degree in $\tilde A$, and return $\mathrm{ReLU}(\tilde D^{-1/2} \tilde A \tilde D^{-1/2} H W)$.
--- starter
import numpy as np


def gcn_layer(A, H, W):
    # TODO
    return np.maximum(A @ H @ W, 0)
--- solution
import numpy as np


def gcn_layer(A, H, W):
    A_hat = A + np.eye(len(A))
    d = A_hat.sum(axis=1)
    norm = A_hat / np.sqrt(np.outer(d, d))
    return np.maximum(norm @ H @ W, 0)
--- tests
import numpy as np

A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
H = np.array([[1.0], [2.0], [3.0]])
W = np.array([[1.0, -1.0]])
out = gcn_layer(A, H, W)
assert out.shape == (3, 2)
expected0 = 1 / 2 * 1 + 1 / np.sqrt(2 * 3) * 2
assert np.isclose(out[0, 0], expected0), 'node 0 has degree 2 with its self-loop, node 1 has degree 3'
assert np.allclose(out[:, 1], 0), 'negative values are cut by the ReLU'
lonely = gcn_layer(np.zeros((2, 2)), np.array([[2.0], [5.0]]), np.eye(1))
assert np.allclose(lonely, [[2.0], [5.0]]), 'a node with no neighbours keeps its own features'
:::

:::exercise
id: exam-ah-cuped
title: CUPED
--- prompt
Write `cuped(y, x)`, which applies CUPED variance reduction. `y` is each user's metric during an experiment and `x` the same users' metric before it, both 1-D NumPy arrays. Compute $\theta = \mathrm{cov}(x, y) / \mathrm{var}(x)$ and return $y - \theta\,(x - \bar x)$. Use the same normalisation for the covariance and the variance.
--- starter
import numpy as np


def cuped(y, x):
    # TODO
    return y - (x - x.mean())
--- solution
import numpy as np


def cuped(y, x):
    theta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean())
--- tests
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(10, 2, 5000)
y = 0.5 * x + rng.normal(0, 1, 5000)
adjusted = cuped(y, x)
assert np.isclose(adjusted.mean(), y.mean()), 'CUPED must not change the mean'
assert adjusted.var() < 0.6 * y.var(), 'most of the variance comes from x and should be removed'
assert abs(np.corrcoef(adjusted, x)[0, 1]) < 1e-6, 'what is left is uncorrelated with x'
assert np.allclose(cuped(np.array([2.0, 4, 6, 8]), np.array([1.0, 2, 3, 4])), 5.0), 'y = 2x here, so theta is 2 and every value becomes the mean, 5'
:::
