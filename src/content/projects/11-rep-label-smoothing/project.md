---
id: rep-label-smoothing
kind: replication
paper: Müller, Kornblith and Hinton, 2019
title: Label Smoothing and Calibration
tagline: Find out when softening the training labels makes a network's confidence honest, how it compares with temperature scaling, and why it makes a worse teacher.
icon: Thermometer
gradient: from-sky-400 to-indigo-500
hours: 3
roles: researcher, ml-engineer, data-scientist
repo: label-smoothing
added: 0.5.0
---
Label smoothing is one of the simplest tricks in deep learning. Instead of training a classifier to put all its probability on the right answer, you ask for, say, 90% on the right answer and spread the other 10% evenly over every class. Szegedy and others (2016) used it to improve accuracy on ImageNet, and it became a standard ingredient of image classifiers and translation models.

Müller, Kornblith and Hinton (2019) asked what it actually does. They found two things. Label smoothing makes networks **better calibrated**: their confidence comes closer to their real accuracy, about as close as temperature scaling, the standard fix applied after training (Guo and others, 2017). But a network trained with label smoothing makes a **worse teacher** for knowledge distillation, because smoothing makes its probabilities for the wrong classes nearly equal. That erases the information about which classes look alike, which is what a student learns from.

You'll replicate both findings on handwritten digits with noise added, so that a small network has room to be overconfident:

- measure calibration with reliability diagrams and the expected calibration error, and fit a temperature;
- build smoothed labels, distillation targets, and a measure of how evenly a network spreads its wrong-class probabilities;
- train teachers at five amounts of smoothing, and distil two of them into small students;
- test six claims with checks that could fail. Not all of them will hold.

**Before you run anything**, write your prediction below. How overconfident will an ordinary network be? Will smoothing fix it? Will it change the accuracy?

**Why it matters.** A model that says "95% sure" and is right 75% of the time is dangerous wherever decisions depend on its confidence: medicine, fraud, self-driving. Calibration is a common interview topic for applied scientists, and this project gives you the measurements, the standard fix, and a result that surprises most people.

:::writeup
id: claim
title: The claims, in my own words
words: 40
--- prompt
What is label smoothing, and what did Müller, Kornblith and Hinton find about calibration and about distillation?
:::

:::writeup
id: prediction
title: My prediction
words: 30
--- prompt
Write this **before** running the experiment. How overconfident will the unsmoothed network be? Will label smoothing fix it, and what will it do to accuracy?
:::

:::writeup
id: findings
title: What I found
words: 60
--- prompt
Describe the reliability diagram and the sweep over ε. What happened to the calibration error as ε grew, and why does too much smoothing make the network underconfident? How did the students compare?
:::

:::writeup
id: verdict
title: Did it hold up?
words: 50
--- prompt
Which claims held, and which didn't? Here the smoothed teacher is also a little less accurate than the unsmoothed one. Does that alone explain its students' results? What would you change to test the claims more fairly?
:::
