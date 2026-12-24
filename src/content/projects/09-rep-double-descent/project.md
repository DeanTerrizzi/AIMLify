---
id: rep-double-descent
kind: replication
paper: Belkin and others, 2019
title: Double Descent
tagline: Watch test error rise, peak and fall again as a model grows past the point where it fits its training data exactly, and find out what makes the peak disappear.
icon: ChartSpline
gradient: from-rose-400 to-orange-500
hours: 3
roles: researcher, ml-engineer
repo: double-descent
added: 0.5.0
---
Classical statistics teaches a U-shaped curve: as a model becomes more flexible, its test error first falls, then rises again as it starts fitting noise. Yet modern neural networks have far more parameters than training examples, fit their training data perfectly, and still generalise well. Belkin and others (2019) reconciled the two with a picture they called **double descent**. Test error follows the classical U up to the **interpolation threshold**, where the model has just enough capacity to fit the training data exactly. It peaks there, then falls again as the model keeps growing, often below the classical minimum.

You'll replicate it with the simplest model that shows it: **random features regression**. Each input passes through $p$ random, frozen ReLU units, and only a linear layer on top is fitted. Below $p = n$ that's ordinary least squares. At $p = n$ the fit becomes exact. Above it there are many exact fits, and you take the one with the smallest norm, which is the one gradient descent finds when it starts from zero.

You'll build:

- random ReLU features, nested so that every bigger model contains every smaller one;
- least squares that switches from ordinary to minimum-norm fits at the threshold, and ridge regression in its primal and dual forms;
- a sweep of the model size through the threshold, repeated over several seeds;
- an analysis that turns each part of the claim into a check that could fail, and writes a verdict.

**Before you run anything**, write your prediction in the "My prediction" section below. Where will the test error peak, how high will it go, and will the biggest models beat the best small one? A replication is only honest if you commit to a prediction first.

**Why it matters.** "Why don't huge networks overfit?" comes up in research interviews and theory courses. You'll be able to show the curve, explain the peak (exactly at $p = n$ the feature matrix becomes nearly singular, so the fitted weights explode), and show that the right amount of ridge regularisation makes it disappear (Nakkiran and others 2021).

:::writeup
id: claim
title: The claim, in my own words
words: 40
--- prompt
What do Belkin and others claim? Describe the curve they predict, and what would count as evidence against it.
:::

:::writeup
id: prediction
title: My prediction
words: 30
--- prompt
Write this **before** running the sweep. At what number of features will the test error peak, roughly how many times higher than the best small model will it be, and will the largest models beat the best small one?
:::

:::writeup
id: findings
title: What I found
words: 60
--- prompt
Describe your results: where the peak was and how high, what the norm of the weights and the smallest singular value did at the threshold, and what ridge regression changed. Which parts of your prediction were right, and which were wrong?
:::

:::writeup
id: verdict
title: Did it hold up?
words: 50
--- prompt
Did your results support each part of the claim? What's different at this scale from the paper's experiments, what might have misled you (the number of seeds, medians against means, the noise level), and what would you test next? For example: more noise, or a sweep of the number of training points at a fixed model size.
:::
