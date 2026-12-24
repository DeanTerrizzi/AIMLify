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
+ Fast retrieval of a few hundred candidates, then a ranker
- Score every video with a large neural ranker on every request
- Show the globally most popular videos, refreshed every few minutes
- Sort the catalogue by upload date and rank the 20 newest videos
--- hint
How many items can an expensive model score in 200 ms?
--- solution
Retrieval is often done with two-tower embeddings and approximate nearest-neighbour search. Scoring a billion items per request is impossible. Multi-stage funnels trade accuracy for speed at each stage: cheap retrieval reduces a billion to a few thousand or hundred candidates, a rich ranker orders them, and a final layer handles diversity, freshness and policy. This pattern underlies feeds, search and ads.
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
+ Add content features, and show some new items to gather data
- Wait until each item has 1,000 views before it can be recommended to anybody at all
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
+ It learns that whatever was ranked highly before is relevant
- Nothing; clicks are an unbiased relevance signal once there are enough of them
- The model ranks results randomly, because the clicks contradict each other
- Training fails to converge
--- hint
Were users choosing the best result or the most visible one?
--- solution
This is position bias, and it becomes a feedback loop that reinforces the old ranking. Clicks mix relevance with visibility. Counter it by adding position as a training feature (set to a fixed value at serving time), with inverse-propensity weighting using estimated examination probabilities, by randomising the top results for a small slice of traffic, and with human relevance judgements for evaluation.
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
+ Recent fraud is labelled legitimate
- Weekly retraining is too frequent for any model
- Fraud models should never be retrained
- Nothing; that's the standard approach
--- hint
How long must you wait before "no chargeback" means "not fraud"?
--- solution
The chargebacks for recent transactions haven't had time to arrive. Labels mature with time. Train only on transactions old enough for their labels to be reliable (or weight by label maturity), use faster partial signals such as customer reports and analyst decisions for recent data, and evaluate on matured labels. Otherwise the model learns that recent-looking patterns are safe.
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
+ Take the feature's value as it was at each example's timestamp
- Use the current value for both training and serving, so that the two always match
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
$10^9 \times 256 \times 4 \approx 1.02 \times 10^{12}$ bytes, about 1 TB. That's more memory than most single machines have, so production systems shard the index or compress vectors (product quantisation, 8-bit scalars).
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
+ A quantile loss at a high quantile, such as the 80th percentile
- Mean squared error, predicting the mean, which is right on average
- Accuracy
- Cross-entropy over minutes, treating each minute as its own class
--- hint
Which loss lets you penalise under-prediction more than over-prediction?
--- solution
A quantile loss is also called the pinball loss. The pinball loss at quantile $q$ penalises under-prediction with weight $q$ and over-prediction with weight $1 - q$, so the model learns the $q$-th percentile of arrival time. Mean squared error targets the mean, so a large share of orders would arrive later than promised (half of them, if times are spread evenly around it). Pick $q$ with product data on how lateness affects satisfaction.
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
+ Auto-remove only the surest cases, and have people review the next band
- Remove every post with a score above 0.5, since that means it's more likely to break the rules
- Send all 50 million posts to human review, starting with the highest scores
- Ignore the scores and review random posts, so that nobody is treated unfairly
--- hint
Automated decisions need high precision; reviewers are a scarce resource.
--- solution
Thresholds should reflect the cost of each error and the review capacity: automate where precision is very high, route uncertain cases to people, and audit random samples (including low scores) to estimate what's being missed. Reviewer decisions also become fresh training labels.
:::

:::problem
id: sd-case-feed
title: Design a Short-Video Feed
difficulty: 3
tags: recommendation, retrieval, ranking
source: Design case
added: 0.5.0
--- prompt
Design the recommendation system behind the main feed of a short-video app. There are 50 million daily users and 100 million videos, and about 50,000 new videos are uploaded every hour. Each feed request must return 10 videos within 150 ms.

Talk it through as you would in a 35-minute interview: the goal and metrics, data and labels, models, serving, launch, and monitoring.
--- hint
Pin down what "good" means first. Watch time? Likes? People coming back next week? How would you avoid optimising for clicks alone?
--- hint
Nobody scores 100 million videos per request. Think in stages: retrieval, ranking, re-ranking.
--- solution
A strong answer moves through these steps, stating assumptions as it goes.

**1. Goal and constraints.** The business wants people to come back (long-term retention) and creators to keep posting. Per request you can only optimise a proxy: expected satisfying watch time, combined with likes, shares, follows and negative signals such as "not interested" or a quick skip. Constraints: 150 ms at the 99th percentile, new uploads must get a fair chance within minutes, and safety policies always apply.

**2. Metrics.** Offline: recall@k for retrieval; log loss and AUC for each ranking head; NDCG on held-out sessions. Online (A/B tests): watch time per user, day-1 and day-7 retention, creator-side health (how many new creators get views), and guardrails such as reports, "not interested" clicks and latency.

**3. Data and labels.** Join the impressions log with engagement events (watched for $x$ seconds, finished, liked, shared, skipped). That gives several labels per impression. Two traps: *position bias* (people watch what's on screen, not necessarily what's best) and the *feedback loop* (you only learn about videos you chose to show). Log features exactly as served, so training data matches serving.

**4. A three-stage funnel.**
- *Candidate generation* (100 million → a few thousand), merging several sources: a two-tower model (a user tower and a video tower, with approximate nearest-neighbour search over video embeddings), videos from followed creators, a fresh and trending pool, and "similar to what you just watched".
- *Ranking* (a few thousand → about 50): a multi-task network predicting $P(\text{watch} > 10\text{s})$, $P(\text{like})$, $P(\text{share})$ and $P(\text{skip})$, combined into one score with tunable weights. Gradient-boosted trees are a fine first version.
- *Re-ranking* (50 → 10): diversity (no two videos from the same creator in a row), exploration slots for new uploads, policy filters, and removing already-seen videos.

**5. Features.** User: embeddings of recent watches, favourite topics, device, time of day. Video: content embeddings from frames, audio and captions; creator statistics; age; smoothed engagement rates. Real-time session features (the last few videos watched) come from a streaming pipeline into a low-latency feature store.

**6. Cold start.** A new video gets a content embedding at upload, so it lands in the retrieval space at once; an exploration budget shows it to a small audience and promotes it on early engagement. A new user starts with regional trends and onboarding choices, then adapts within the session.

**7. Serving.** Retrieval around 10–20 ms; ranking the candidates in batches, around 50 ms; user embeddings cached; video embeddings precomputed. If a stage times out, fall back to a cached popular list.

**8. Freshness and launch.** Retrain the ranker daily and fine-tune it continually (say hourly). Launch through an A/B test, and keep a long-term holdout to measure retention effects, which short tests miss. Watch for novelty effects.

**9. Monitoring and risks.** Calibration of each head, feature freshness, latency, catalogue coverage (how many distinct videos get shown), filter bubbles, and harmful content (with a human review path).

**Trade-offs to name:** watch time versus genuine satisfaction (survey signals help), the cost of exploration versus discovery, and model size versus latency.
:::

:::problem
id: sd-case-fraud
title: Design Real-Time Fraud Detection
difficulty: 3
tags: fraud, imbalanced data, streaming features
source: Design case
added: 0.5.0
--- prompt
A payments company processes 3,000 card transactions per second. Design a system that decides within 100 ms whether to approve, decline or send each transaction for manual review. About 0.1% of transactions are fraud, and the true label (a chargeback) often arrives weeks later. The review team can check 5,000 transactions a day.
--- hint
Every action has a cost: missed fraud, a declined honest customer, an analyst's time. How do probabilities become decisions?
--- hint
The most useful fraud signals describe *behaviour over time*: how many transactions this card made in the last minute, from how many devices, how far apart.
--- solution
**1. Frame it as costs.** Three actions, three kinds of cost: fraud losses when you approve fraud, lost revenue and angry customers when you decline honest payments, and analyst time for reviews. With a calibrated probability $p$ of fraud and amount $A$, decline when the expected loss $pA$ exceeds the expected cost of a false decline, and send the uncertain middle band to review, sized to the team's 5,000-a-day capacity.

**2. Labels and their problems.** Chargebacks arrive 30–90 days late, so the newest data has no labels yet; analysts' review decisions and customer fraud reports give earlier, noisier labels. Declined transactions never get a label at all (*selection bias*). Track it, and consider letting a tiny random slice of low-value, borderline transactions through so you can still measure what you block.

**3. Features.** Velocity counts and sums per card, device, IP address and merchant over 1 minute, 1 hour and 24 hours; how unusual the amount, merchant category and location are for this card; implied travel speed between consecutive transactions; device fingerprint; merchant risk; graph features (devices or emails shared across many accounts). Compute them in a stream processor, serve them from a low-latency store, and build training data with *point-in-time-correct* backfills so the model never sees the future.

**4. Model.** Keep the existing rules as a safety net, and add gradient-boosted trees on the tabular features: strong, fast and explainable (feature attributions help analysts). Calibrate the scores (for example, isotonic regression), because the thresholds depend on real probabilities. Train with the natural class balance or with re-weighting, and judge with precision–recall measures, never accuracy (99.9% accuracy is free).

**5. Serving.** A synchronous scoring service: roughly 10–20 ms to fetch features, a few ms for the model, the rest of the 100 ms budget for the network. Decide in advance what happens if the model is down: fail open (approve small amounts) or fail closed.

**6. Evaluation.** Offline, split by time (train on older months, test on newer) and report recall at a fixed false-positive rate, fraud *amount* caught, and total cost. Online, run in shadow mode first, then roll out gradually by segment. Decline rate and complaints show up within days; fraud losses take weeks.

**7. Monitoring.** Fraudsters adapt, so drift here is adversarial. Watch score distributions, approval and review rates by segment, feature drift, and how often reviews confirm fraud. Retrain often, and keep a rules engine for same-day responses to new attack patterns.

**8. Compliance and fairness.** Declines may need explanations; don't use protected attributes or obvious proxies for them; audit error rates across customer groups.
:::

:::problem
id: sd-case-search
title: Design Product Search
difficulty: 3
tags: search, learning to rank, retrieval
source: Design case
added: 0.5.0
--- prompt
Design the ranking system for the search bar of an online marketplace with 20 million products. Queries are short and messy ("red running shoes wide"). Results must come back within 200 ms, and the business cares about purchases, not just clicks.
--- hint
Split the problem: understand the query, find candidates, then order them.
--- hint
Clicks are biased by position. How will you get trustworthy labels?
--- solution
**1. Goals and metrics.** Relevant results first, then results people buy. Offline: NDCG@10 on human-judged relevance labels, plus click and purchase logs. Online: purchases and revenue per search, the share of searches with zero results, how often people rephrase their query (a sign of failure), and latency.

**2. Query understanding.** Spelling correction, synonyms ("sneakers" and "trainers"), and attribute extraction: colour = red, category = running shoes, width = wide. Classify the query into a category, and embed it for semantic search.

**3. Retrieval (20 million → about 1,000).** Hybrid search: lexical matching (BM25 over titles, descriptions and attributes in an inverted index) catches exact terms and model numbers; embedding search (a two-tower model with approximate nearest neighbours) catches meaning. Apply hard filters from the extracted attributes, then merge.

**4. Ranking.** Learning to rank, for example LambdaMART (gradient-boosted trees) on features such as BM25 scores, embedding similarity, attribute matches, product quality and ratings, price, stock, popularity and personal signals. Later, add a cross-encoder to re-score the top 50–100. Labels come from clicks, add-to-basket and purchases, corrected for position bias (inverse-propensity weighting, or a little randomisation of the top results), plus a human-judged golden set for evaluation.

**5. Business layer.** Demote out-of-stock items, keep some brand diversity, and keep sponsored slots separate and clearly labelled.

**6. Serving.** Shard the index by product with replicas. Cache results for head queries: a small set of popular queries covers a large share of traffic. Give each stage a latency budget.

**7. Evaluation and launch.** Offline NDCG first, then interleaving experiments (mixing two rankers' results in one list is very sensitive and needs little traffic), then A/B tests on purchases.

**8. Monitoring.** Zero-result rate, click-through by position, new trending queries, index freshness (new products, price changes), latency.

**Pitfalls to mention:** popularity bias, cold start for new products (use content features), seasonality, and sellers stuffing keywords into titles.
:::

:::problem
id: sd-case-ads-ctr
title: Design Ad Click Prediction
difficulty: 4
tags: ads, calibration, click-through rate
source: Design case
added: 0.5.0
--- prompt
Design the click-through-rate (CTR) model for a social network's ad auction. Each request has a few hundred eligible ads, and the auction ranks them by bid × predicted CTR, so predictions must be *well calibrated*, not just well ranked. Peak traffic is 500,000 requests per second.
--- hint
If the model says 2% and the true rate is 1%, what happens to the prices advertisers pay?
--- hint
You can't train on every negative impression. If you keep only some negatives, what happens to the predicted probabilities?
--- solution
**1. Why calibration matters.** The auction uses bid × pCTR to pick winners and set prices, so a model that over-predicts for some ads picks the wrong winners and sets the wrong prices (an advertiser billed per impression pays for clicks that never come). Measure log loss (or normalised entropy), the calibration ratio (predicted clicks ÷ actual clicks) overall and per segment, and AUC.

**2. Data.** Impressions with click labels, which arrive within minutes (conversions take longer). The volume is enormous, so keep all clicks and a fraction $w$ of non-clicks, then correct the model's output $p'$ back to the true scale:

$$p = \frac{p'}{p' + (1 - p')/w}.$$

**3. Features.** User (interests, recent engagement), ad (creative embeddings, advertiser, smoothed historical CTR), context (placement, device, time) and their interactions. Most are high-cardinality IDs, so they become learned embeddings.

**4. Model.** Start with logistic regression on hashed feature crosses: fast, naturally calibrated, a strong baseline. Then move to a deep recommendation model (large embedding tables, a feature-interaction layer and an MLP). Its embedding tables run to billions of parameters, so they are sharded across many machines. Recalibrate the output (for example with Platt scaling) on fresh data.

**5. Freshness.** Ads, campaigns and trends change by the hour, so train continually (incremental updates every few minutes to hours). For new ads, lean on advertiser and creative features, with a little exploration.

**6. Serving at scale.** 500,000 requests × 300 ads = 150 million predictions per second. Use a light model to prune candidates and the heavy model only for the survivors, batch inference, and cache user-side features.

**7. Evaluation.** Offline: train on days $1 \ldots d$, test on day $d+1$. Online A/B tests: revenue, advertiser return on spend, and user guardrails (ad hides, session length), plus calibration per segment.

**8. Monitoring.** Calibration drift, feature coverage and pipeline delays (stale features quietly hurt), and click spam: filter invalid traffic before it becomes training data.
:::

:::problem
id: sd-case-eta
title: Design Delivery Time Estimates
difficulty: 3
tags: regression, quantiles, real-time features
source: Design case
added: 0.5.0
--- prompt
A food-delivery app shows an estimated delivery time on every restaurant page and again after checkout. Design the model and the system behind it. Customers are much angrier about late deliveries than early ones.
--- hint
Is the mean the right thing to predict when lateness hurts more than earliness?
--- hint
A delivery has parts: the kitchen, finding a courier, the drive to the restaurant, the drive to the customer. Each has its own data.
--- solution
**1. Two predictions.** When browsing, you need a cheap estimate for every restaurant on the page. At checkout you need one accurate estimate for one order, and you can afford a richer model.

**2. The target.** Because lateness costs more than earliness, predicting the mean is wrong. Predict a high quantile (say the 80th percentile) with the pinball (quantile) loss, or show a range. Remember the trade-off: a longer quote means fewer orders.

**3. Decompose.** Delivery time = food preparation + waiting for a courier + courier's drive to the restaurant + waiting at the restaurant + drive to the customer. Model the parts separately, or feed them as features to one model. Each has its own labels from app timestamps: order placed, accepted, courier arrived, picked up, delivered. Clean the noisy events (some couriers mark "delivered" early).

**4. Features.** The restaurant's historic preparation times by hour and weekday, its current order queue (real-time), courier supply against demand in the zone, the route time from a maps service, weather, time of day and order size.

**5. Model.** Gradient-boosted trees with quantile loss make a strong first version. Real-time features (queue length, courier supply) usually matter more than the choice of model.

**6. Evaluation.** Mean absolute error, but also check calibration: do 80% of orders arrive before the 80th-percentile estimate? Track the share of orders more than 10 minutes late. Online: conversion, cancellations, complaints and ratings.

**7. Serving.** Browse-time estimates are recomputed every minute or so per restaurant and zone, then cached. Checkout estimates are computed online in under 100 ms. After pickup, a separate model updates the estimate from live GPS.

**8. Monitoring and risks.** Errors drifting by zone or time of day, special events (big matches, storms), new restaurants (start from averages for the cuisine and zone), and feedback loops: quotes change behaviour, so a short quote can make restaurants and couriers rush or batch differently.
:::

:::problem
id: sd-case-moderation
title: Design Content Moderation at Scale
difficulty: 3
tags: moderation, classification, human in the loop
source: Design case
added: 0.5.0
--- prompt
A social platform receives 20 million posts a day, mixing text and images. Design a system that finds posts breaking its policies (hate, harassment, graphic violence, spam) before many people see them. A human review team can check 200,000 items a day.
--- hint
Is the goal to remove as many posts as possible, or to minimise how many people *see* harmful content?
--- hint
With only 200,000 reviews a day, which posts deserve a human's attention first?
--- solution
**1. Goal.** Minimise how often people see violating content (its *prevalence* in views), not just the number of removals. Automatic removal needs very high precision; borderline cases go to people; users can appeal.

**2. Policy into labels.** Write clear guidelines for each category and have reviewers label with them, using several reviewers per item for a sample so you can measure agreement. Definitions are hard and change over time, so expect label noise and keep guidelines versioned.

**3. The pipeline.**
- *Known content:* perceptual hashes catch re-uploads of images already removed.
- *Fast classifiers at upload:* a multilingual text model, an image model, and a multimodal model for memes, where meaning sits in the text and image together.
- *Actions by score:* remove automatically when very confident; queue for review when uncertain; reduce distribution for borderline posts.
- *Re-scoring:* as a post gains views and user reports, score it again.

**4. Prioritising review.** Rank the queue by expected harm: $P(\text{violation}) \times$ predicted views. Reviewed items become new training data, and focusing review on uncertain items (active learning) improves the model fastest.

**5. Where LLMs fit.** An LLM given the policy text can judge nuanced cases and help reviewers with summaries, but running one on all 20 million posts a day is costly. Use small, distilled classifiers for the bulk and the LLM for the uncertain slice.

**6. Evaluation.** Precision and recall per category on a regularly refreshed, stratified sample labelled by experts; prevalence estimated from a random sample of *views*; error rates per language and dialect (over-flagging some dialects is a known failure).

**7. Adversaries.** Misspellings, text inside images and coded language all evade filters. Retrain continually, watch for new trends, and red-team the system.

**8. Monitoring and people.** Prevalence, reviewer agreement, how often appeals overturn decisions, time from posting to action, and drift by language. Protect reviewers' wellbeing (blurred previews, exposure limits) and publish transparency reports.
:::
