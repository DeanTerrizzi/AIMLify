---
id: rep-random-labels
kind: replication
paper: Zhang and others, 2017
title: Memorising Random Labels
tagline: Show that a small network will learn labels that mean nothing, and even pure noise, and find out what that says about why networks generalise.
icon: Shuffle
gradient: from-fuchsia-500 to-pink-500
hours: 3
roles: researcher, ml-engineer
repo: random-labels
added: 0.5.0
---
Why do neural networks generalise? A popular answer was that something limits them: their size, their architecture or explicit regularisation keeps them from simply memorising the training data. Zhang and others (2017) tested this directly. They replaced the labels of real images with random ones, so there was nothing to learn, and trained standard networks anyway. On the CIFAR-10 images, every network reached 100% training accuracy or came within a point of it, and it took only a few times longer than learning the real labels. They memorised images of pure noise too. Explicit regularisation, such as weight decay, mostly didn't prevent it: with weight decay switched on, only one of the networks failed to fit the random labels.

The conclusion upset a lot of theory: any explanation of generalisation that only counts what a network *could* fit can't explain why networks trained on real labels do well on new data, because the same networks can fit anything.

You'll replicate the core experiments at a scale that runs in a minute, using scikit-learn's 8 × 8 handwritten digits:

- corrupt a chosen fraction of the labels, and destroy the inputs in three different ways;
- build a small network with backpropagation, momentum and weight decay, and train it until it classifies every training image correctly;
- run ten conditions, from true labels to pure noise;
- test each of the paper's claims with checks that could fail.

**Before you run anything**, write your prediction below. Will the network memorise completely random labels? How many times longer will that take than learning the real digits? What will its test accuracy be?

**Why it matters.** This paper changed how researchers think about generalisation, and "networks can memorise random labels, so why do they generalise?" is a classic research-interview question. You'll have run the experiment yourself and seen what changes and what doesn't.

:::writeup
id: claim
title: The claim, in my own words
words: 40
--- prompt
What did Zhang and others show, and why did it challenge the existing explanations of generalisation?
:::

:::writeup
id: prediction
title: My prediction
words: 30
--- prompt
Write this **before** running the experiment. Will the network memorise random labels? How much longer will it take than learning true labels, and what will its test accuracy be?
:::

:::writeup
id: findings
title: What I found
words: 60
--- prompt
Describe what happened in each condition: how fast each was memorised, how test accuracy changed with label noise, and what weight decay did. Explain the shuffled-pixels result: why does a fixed shuffle hurt a convolutional network but not yours?
:::

:::writeup
id: verdict
title: Did it hold up?
words: 50
--- prompt
Which claims held at this scale, and which didn't? What's different from the paper's setting (network type, dataset size, a single seed), and what would you test next?
:::
