---
topic: system-design
---

:::problem
id: sd-two-stage
title: Ranking a Billion Items
difficulty: 1
tags: recommendation, retrieval, ranking
source: Classic
--- prompt
A video platform must pick 20 videos for each feed request from a catalogue of a billion, within 200 ms. What architecture fits?
--- choices
+ Fast candidate retrieval (for example, two-tower embeddings with approximate nearest-neighbour search) narrowing to hundreds of candidates, then a heavier ranking model, then re-ranking for diversity and business rules
- Score every video with a large neural ranker on every request
- Show the globally most popular videos to everyone
- Sort the catalogue alphabetically and paginate
--- hint
How many items can an expensive model score in 200 ms?
--- solution
Scoring a billion items per request is impossible. Multi-stage funnels trade accuracy for speed at each stage: cheap retrieval reduces a billion to a few thousand or hundred candidates, a rich ranker orders them, and a final layer handles diversity, freshness and policy. This pattern underlies feeds, search and ads.
:::

:::problem
id: sd-cold-start
title: The Brand-New Item
difficulty: 1
tags: recommendation, cold start
source: Classic
--- prompt
A marketplace's collaborative-filtering recommender never recommends newly listed items. What is the best remedy?
--- choices
+ Add content-based features (text, images, category, price) so new items get sensible scores, plus a small exploration budget to gather interactions
- Wait until each item has 1,000 views
- Remove new items from the catalogue
- Retrain the same model more often
--- hint
What does collaborative filtering know about an item with no interactions?
--- solution
Collaborative filtering learns from interactions, so items without any are invisible: the cold-start problem. Content features let the model score them from day one, and explicit exploration (for example, bandit-style boosts) collects the data to learn their true appeal.
:::

:::problem
id: sd-position-bias
title: Learning from Clicks
difficulty: 2
tags: search, ranking, position bias
source: Classic
--- prompt
You train a search ranker on click logs. Results shown at position 1 get far more clicks than equally relevant results at position 5. If you ignore this, what happens?
--- choices
+ The model learns that whatever was ranked highly before is relevant, reinforcing the old ranking (position bias and a feedback loop)
- Nothing; clicks are an unbiased relevance signal
- The model ranks results randomly
- Training fails to converge
--- hint
Were users choosing the best result or the most visible one?
--- solution
Clicks mix relevance with visibility. Counter it by adding position as a training feature (set to a fixed value at serving time), with inverse-propensity weighting using estimated examination probabilities, by randomising the top results for a small slice of traffic, and with human relevance judgements for evaluation.
:::

:::problem
id: sd-fraud-labels
title: Labels That Arrive Late
difficulty: 2
tags: fraud, labels, training data
source: AIMLify
--- prompt
Chargebacks confirming fraud arrive up to 90 days after a transaction. You retrain a fraud model weekly on all transactions up to yesterday, labelling those without a chargeback as legitimate. What's wrong?
--- choices
+ Recent transactions are labelled legitimate before their chargebacks could arrive, so recent fraud is systematically mislabelled
- Weekly retraining is too frequent for any model
- Fraud models should never be retrained
- Nothing; that's the standard approach
--- hint
How long must you wait before "no chargeback" means "not fraud"?
--- solution
Labels mature with time. Train only on transactions old enough for their labels to be reliable (or weight by label maturity), use faster partial signals such as customer reports and analyst decisions for recent data, and evaluate on matured labels. Otherwise the model learns that recent-looking patterns are safe.
:::

:::problem
id: sd-point-in-time
title: Features as of When?
difficulty: 2
tags: feature store, leakage
source: AIMLify
--- prompt
Your offline training set joins each historical prediction with the **current** value of "user's total purchases". The offline metrics look superb but online performance is poor. What should the feature pipeline do instead?
--- choices
+ Use point-in-time joins: for each training example, take the feature's value as it was at that example's timestamp
- Use the current value for both training and serving
- Drop all user features
- Average the current and historical values
--- hint
At serving time, the model only ever sees the past.
--- solution
Current values include purchases made after the prediction, so training sees the future: leakage. Feature stores provide point-in-time-correct joins, and logging the exact features used at serving time removes training–serving skew altogether.
:::

:::problem
id: sd-offline-online-gap
title: Better Offline, Worse Online
difficulty: 2
tags: evaluation, a/b testing
source: AIMLify
--- prompt
A new recommender raises offline NDCG by 4%, but an A/B test shows lower engagement. Which explanation is **least** likely?
--- choices
- The offline data was collected under the old model's rankings, so it can't evaluate items that model never showed
- The offline metric doesn't capture what users value, such as diversity or freshness
- Serving latency increased and hurt engagement
+ The A/B test must be wrong, because offline metrics are always more reliable
--- hint
Which explanation assumes a measurement is infallible?
--- solution
Offline metrics on logged data are biased by the logging policy, can miss what users value, and ignore serving effects like latency. The online experiment measures what actually happened to users, so investigate the gap (and check the test for sample ratio mismatch) rather than dismissing it.
:::

:::problem
id: sd-search-qps
title: Queries per Second
difficulty: 1
tags: napkin math, traffic
answer: 50e6*10/86400
tolerance: 2%
source: AIMLify
--- prompt
A search product has 50 million daily active users who each search 10 times a day. Roughly how many queries per second does it serve on average?
--- hint
There are 86,400 seconds in a day.
--- solution
$5 \times 10^8 / 86{,}400 \approx 5{,}800$ queries per second on average. Plan capacity for a peak of perhaps two to three times that.
:::

:::problem
id: sd-embedding-storage
title: Storing a Billion Embeddings
difficulty: 1
tags: napkin math, embeddings, storage
answer: 1e9*256*4/1e12
tolerance: 0.5%
source: AIMLify
--- prompt
A catalogue of 1 billion items each has a 256-dimensional float32 embedding. How many terabytes ($10^{12}$ bytes) do the raw vectors occupy?
--- hint
Each float32 takes 4 bytes.
--- solution
$10^9 \times 256 \times 4 \approx 1.02 \times 10^{12}$ bytes, about 1 TB. That's beyond a single machine's memory, so production systems shard the index or compress vectors (product quantisation, 8-bit scalars).
:::

:::problem
id: sd-ab-sample-size
title: Sizing the Experiment
difficulty: 2
tags: a/b testing, sample size
answer: 16*0.1*0.9/0.01^2
tolerance: 5%
source: Rule of thumb
--- prompt
The baseline click-through rate is 10% and you want to detect an absolute lift of 1 percentage point with 80% power at a 5% significance level. Using the rule of thumb $n \approx 16\,p(1-p)/\delta^2$ users per variant, how many users does each variant need?
--- hint
Here $p = 0.1$ and $\delta = 0.01$.
--- solution
$16 \times 0.1 \times 0.9 / 0.0001 = 14{,}400$ users per variant. Halving the detectable effect quadruples the sample, which is why small improvements need large experiments.
:::

:::problem
id: sd-eta-loss
title: Choosing a Loss for Delivery Times
difficulty: 2
tags: regression, loss functions, design
source: AIMLify
--- prompt
A food-delivery app shows customers an estimated arrival time. Being late annoys customers much more than being early. Which training objective fits best?
--- choices
+ A quantile (pinball) loss at a high quantile, such as the 80th percentile, so estimates are rarely too early
- Mean squared error, predicting the mean
- Accuracy
- Cross-entropy over minutes
--- hint
Which loss lets you penalise under-prediction more than over-prediction?
--- solution
The pinball loss at quantile $q$ penalises under-prediction with weight $q$ and over-prediction with weight $1 - q$, so the model learns the $q$-th percentile of arrival time. Mean squared error targets the mean, which is late about half the time for skewed distributions. Pick $q$ with product data on how lateness affects satisfaction.
:::

:::problem
id: sd-moderation-thresholds
title: Moderation at Scale
difficulty: 2
tags: content moderation, thresholds, human review
source: AIMLify
--- prompt
A content-moderation classifier scores posts for policy violations. Reviewers can check 10,000 posts a day out of 50 million. How should the system use the scores?
--- choices
+ Auto-remove only at very high confidence, send the next band of scores to human review (sized to reviewer capacity), and leave the rest, auditing samples from every band
- Remove every post with a score above 0.5
- Send all 50 million posts to human review
- Ignore the scores and review random posts
--- hint
Automated decisions need high precision; reviewers are a scarce resource.
--- solution
Thresholds should reflect the cost of each error and the review capacity: automate where precision is very high, route uncertain cases to people, and audit random samples (including low scores) to estimate what's being missed. Reviewer decisions also become fresh training labels.
:::
