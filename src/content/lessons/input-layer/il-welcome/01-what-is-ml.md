---
id: what-is-ml
title: What Machine Learning Actually Is
summary: Programs that learn their rules from data, the three ingredients every model needs, and the workflow ML engineers follow.
minutes: 14
xp: 50
tags: foundations, supervised learning, workflow
---

Suppose you have to write a spam filter. The traditional approach is to write rules: if the email mentions "free money", add a point; if it comes from a known contact, subtract one. It works for a week, then spammers change their wording and your rules fall behind.

Machine learning flips the job around. Instead of writing the rules, you collect thousands of emails already labelled *spam* or *not spam*, choose a flexible family of functions, and let an algorithm find the function that best separates the two. When spammers adapt, you collect fresh examples and retrain. **The program's behaviour comes from data, not from rules you typed in.**

## The three ingredients

Every machine-learning system, from a two-line regression to a large language model, has the same three parts:

1. **Data**: examples of inputs $x$, usually paired with the outputs $y$ you want.
2. **A model**: a family of functions $f_\theta(x)$ with adjustable numbers $\theta$ called **parameters** or **weights**. A straight line has two; a large language model has billions.
3. **A loss and an optimiser**: the loss $L(\theta)$ measures how wrong the model's predictions are on the training data, and the optimiser adjusts $\theta$ to make the loss smaller.

Training is the search for good parameters:

$$\theta^\star = \arg\min_\theta \frac{1}{n}\sum_{i=1}^{n} \ell\big(f_\theta(x_i),\, y_i\big)$$

The quiet catch in that formula is that we only measure mistakes on data we've *seen*, but we care about data we *haven't* seen. A model that memorises its training set and fails on new inputs is useless. That gap, called **generalisation**, is the central problem of the whole field. You'll meet it in every track.

:::widget nn-playground
{"dataset": "circles", "layers": 1, "width": 4}
:::

## Kinds of learning

| Kind | What the data looks like | Typical tasks |
|---|---|---|
| **Supervised** | Inputs with labels | Spam detection, price prediction, image classification |
| **Unsupervised** | Inputs only | Clustering customers, compressing data, spotting anomalies |
| **Self-supervised** | Labels made from the data itself | Predicting the next word (how language models are pretrained) |
| **Reinforcement** | Actions and rewards | Game playing, robotics, tuning chatbots with feedback |

Supervised learning splits further into **regression** (predict a number, like a delivery time) and **classification** (predict a category, like *spam*).

Self-supervised learning deserves special mention, because it powers modern AI. Nobody labels the internet. A language model gets free training signal by hiding the next word of a sentence and learning to predict it. Do that over trillions of words and the model picks up grammar, facts and a surprising amount of reasoning along the way.

:::callout key The one-sentence version
Machine learning is fitting a flexible function to examples so that it makes good predictions on new examples.
:::

## How ML work actually happens

Model training is a small slice of the job. A typical project goes through these steps:

1. **Frame the problem.** What decision will the prediction drive? What would "good" look like, measured how?
2. **Get the data.** Collect it, clean it, label it, and split it so that some is kept back for testing.
3. **Start with a baseline.** Predict the most common class, or fit a linear model. You can't tell if a fancy model is good without something simple to beat.
4. **Train and iterate.** Try features, models and settings, changing one thing at a time.
5. **Evaluate honestly** on data the model has never seen, using metrics that match the real goal.
6. **Deploy** the model behind an API or inside a product.
7. **Monitor** it, because the world drifts away from your training data, and **retrain** when it does.

Experienced engineers spend far more time on steps 1, 2, 5 and 7 than on step 4. The bugs that cost companies money are rarely exotic architectures. They are leaked test data, mislabelled examples and metrics that reward the wrong behaviour.

:::callout interview Interview insight
A classic opener is "explain machine learning to a product manager." A strong answer avoids jargon: *we show the computer many examples of the right answer, it finds the pattern, and we check that the pattern holds on examples it hasn't seen.* Then give one example from their product.
:::

## When not to use machine learning

ML is a tool, not a default. Skip it when:

- A simple rule solves the problem reliably (validating an email address).
- You have little data and no way to get more.
- Mistakes are unacceptable and must be explainable rule by rule (some legal and safety settings).
- The pattern keeps changing faster than you can collect data.

Knowing when *not* to train a model is a senior skill, and interviewers notice it.

:::quiz
Q: What is the central problem that makes machine learning hard?
- Making training run fast enough
+ Performing well on new data the model has never seen
- Storing large datasets
- Choosing a programming language
E: Fitting the training data is easy with a flexible enough model. Generalising to unseen data is the real challenge.

Q: A language model is pretrained by predicting the next word of text scraped from the web, with no human labels. What kind of learning is this?
- Supervised learning with human labels
- Reinforcement learning
+ Self-supervised learning
- Unsupervised clustering
E: The labels (the next word) come from the data itself, which is the definition of self-supervised learning.

Q: Predicting how many minutes a food delivery will take is an example of which task?
+ Regression
- Classification
- Clustering
E: The output is a number on a continuous scale, so it's regression.

Q: Which of these belong to the three ingredients of every ML system? (Select all that apply.)
+ Data
+ A model with adjustable parameters
+ A loss function and an optimiser
- A GPU
E: GPUs make big models practical, but a tiny model trains fine on a laptop CPU. Data, a model and a loss plus optimiser are the essentials.
:::
