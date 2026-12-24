---
id: rep-lottery-ticket
kind: replication
paper: Frankle and Carbin, 2019
title: The Lottery Ticket Hypothesis
tagline: Prune a trained network to a few per cent of its weights, reset the survivors to their starting values, and show that the small network still trains to full accuracy, and faster.
icon: Ticket
gradient: from-amber-400 to-lime-500
hours: 3
roles: researcher, ml-engineer
repo: lottery-ticket
added: 0.5.0
---
Prune a trained network and you can usually remove most of its weights without losing accuracy. But train that small network from a fresh random start and it does worse. So is a big network only needed while training? Frankle and Carbin (2019) found a twist. Take the weights that survive pruning, reset them to the exact values they had **before** training, and train again: now the small network trains as well as the full one, and often faster. They called these subnetworks **winning tickets**. Their explanation is that a big random network holds a huge number of small ones, and training finds one that happened to start well.

The **lottery ticket hypothesis** says that a dense, randomly initialised network contains a subnetwork that, trained on its own from the same starting values, can match the full network's accuracy in no more steps. It changed how researchers think about why big networks are easy to train, and about sparse networks in general.

You'll replicate the core of the paper on scikit-learn's 8 × 8 digits, with the same hidden layers as the paper's smallest network:

- prune by magnitude with masks, layer by layer;
- train with masks so pruned weights stay at zero, and rewind the survivors to their starting values;
- run seven rounds of iterative pruning down to about 2% of the weights, with two controls in every round: the same mask from a new random start, and the same number of weights pruned in one shot;
- test each of the paper's claims with a check that could fail.

**Before you run anything**, write your prediction below. With 2% of its weights left, how accurate will a winning ticket be? And the same structure from a new random start?

**Why it matters.** Pruning is one way models get small enough for phones and cheap enough to serve, and the lottery ticket hypothesis is one of the best-known results about it. It comes up in research interviews, and you'll be able to say what holds at small scale and what later work found about large networks.

:::writeup
id: claim
title: The claim, in my own words
words: 40
--- prompt
What is the lottery ticket hypothesis, and how did Frankle and Carbin find winning tickets?
:::

:::writeup
id: prediction
title: My prediction
words: 30
--- prompt
Write this **before** running the experiment. With about 2% of the weights left, what test accuracy do you expect from a winning ticket, from one-shot pruning, and from the same mask on a new random start?
:::

:::writeup
id: findings
title: What I found
words: 60
--- prompt
Describe the three lines in `results/lottery.png`. Where does each one start to fall? How did the tickets' speed change as you pruned, and what happened to the new random starts? Which result surprised you most?
:::

:::writeup
id: verdict
title: Did it hold up?
words: 50
--- prompt
Which claims held at this scale? What's different from the paper's setting (the dataset, the network, a single seed, the pruning rate), and what would you test next? Think about deeper networks, larger learning rates, and rewinding to an early point in training instead of to the start.
:::
