---
id: rep-scaling-laws
kind: replication
paper: Hoffmann and others, 2022
title: Scaling Laws
tagline: Train 49 models of different sizes on different amounts of data, fit the law that connects them, and use it to decide how to spend a compute budget.
icon: TrendingDown
gradient: from-emerald-400 to-cyan-500
hours: 3
roles: researcher, ml-engineer, infra
repo: scaling-laws
added: 0.5.0
---
Before training a large language model, a lab has to decide how big to make it and how much data to train it on. Get the balance wrong and millions of dollars of compute buy a worse model than they could have. Scaling laws are how labs decide. Kaplan and others (2020) found that a language model's loss falls as a smooth power law in its size, in its data and in its compute, with some of these trends holding across more than seven orders of magnitude. Hoffmann and others (2022) fitted one formula to hundreds of training runs:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

They used it to show that most large models of the time were too big for their data. Their 70-billion-parameter model Chinchilla, trained on over four times as much data, beat a model four times its size.

Training language models for this would take a data centre, so you'll work in a world you can solve exactly. The world has infinitely many features, each less important than the last, which is the power-law structure that theoretical work suggests real data has. A model of size $N$ can use only its $N$ most important features, and it learns their weights from $D$ examples. You'll:

- train a model of any size, tuning its regularisation on a validation set;
- fit power laws and the formula above, and work out the compute-optimal model size;
- train 49 models, from 8 to 512 features on 64 to 4,096 examples;
- test the papers' claims, including the one that matters most in practice: can a law fitted to small runs predict big ones?

**Before you run anything**, write your prediction below. If your compute budget grows 16 times, how much bigger should the model get, and how much more data should it see?

**Why it matters.** Scaling laws decide how frontier models are built, and research and infrastructure interviews ask about them: what Chinchilla changed, how to fit a law, and why extrapolating one is risky. You'll have fitted one yourself and seen where it breaks.

:::writeup
id: claim
title: The claims, in my own words
words: 40
--- prompt
What did Kaplan and others find, and what did Hoffmann and others change? What does the formula's compute-optimal exponent tell a lab?
:::

:::writeup
id: prediction
title: My prediction
words: 30
--- prompt
Write this **before** running the experiment. If your compute budget grows 16 times, how much bigger should the model get, and how much more data should it see?
:::

:::writeup
id: findings
title: What I found
words: 60
--- prompt
Describe `results/curves.png` and `results/law.png`. Where are the curves straight on log-log axes, and where do they bend? How well did the law fitted to small runs predict the big ones, and in which direction was it wrong?
:::

:::writeup
id: verdict
title: Did it hold up?
words: 50
--- prompt
Which claims held in this world? Which of its features make power laws appear, and what's missing compared with training real language models? Besiroglu and others (2024) re-fitted Chinchilla's formula and found problems with the original fit. What would you check before trusting a scaling law?
:::
