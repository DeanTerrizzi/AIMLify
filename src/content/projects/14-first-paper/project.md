---
id: first-paper
kind: research
title: Your First Paper
tagline: Ask your own question about training neural networks, answer it with a study you plan in advance, and write it up as a short paper.
icon: NotebookPen
gradient: from-teal-400 to-indigo-500
hours: 8
roles: researcher, data-scientist, ml-engineer
repo: first-paper
added: 0.5.0
---
Much of what practitioners believe about training neural networks comes from experiments, and many published comparisons don't survive a second look. A common recipe for a result that won't replicate: one seed per method, a dozen comparisons with only the best one reported, and a hypothesis chosen after seeing the numbers. Every step of it is easy to fall into without meaning to.

In this project you'll do the whole thing properly, from question to paper. The question can be your own: the toolkit works for any question about how a small network's training settings affect it. Or you can keep the default one. Learning-rate **warmup** (starting small and ramping up) and **decay** (shrinking the learning rate towards the end) appear in nearly every modern training recipe, for different reasons. Does a small network need either of them, and does the answer depend on the learning rate?

You'll build the tools a careful researcher uses, then use them:

- a runner that names every run by a hash of its settings, saves it the moment it finishes, and never repeats it;
- statistics for comparisons paired by seed: confidence intervals, and how many seeds a study needs;
- the analysis of a factorial design: main effects, simple effects and interactions;
- verdicts and sentences that claim exactly as much as the evidence supports;
- a **preregistered** plan: your hypotheses and predictions, written down before any results exist;
- a pilot study that decides how many seeds to run, then the study itself.

The exported repository's README is your paper, with its tables and figure filled in from your own runs, and your plan and pilot as appendices. You write the abstract, the introduction, the discussion, the limitations and the conclusion. The Research Methods lessons in the Backward Pass cover the ideas behind every step.

**Why it matters.** Research roles hire people who can find out what's true, not just what's possible. A small study done carefully, with a plan written in advance, honest intervals and limits stated plainly, shows that more clearly than a large one done carelessly. It's also the habit that keeps an engineer from shipping a "10% improvement" that was really noise.

:::writeup
id: abstract
title: Abstract
words: 60
--- prompt
Write this last. Five moves, one or two sentences each: the problem, why it's open, what you did, the main result with a number, and why it matters.
:::

:::writeup
id: introduction
title: Introduction
words: 100
--- prompt
Why does your question matter, and to whom? What do practitioners do now, and what does earlier work say? Cite at least two sources, and list them under References. Then say what you did, and end with your contributions: two or three claims a reader could check against your results.
:::

:::writeup
id: discussion
title: Discussion
words: 100
--- prompt
What do the results mean? Go through your hypotheses: which predictions held, which didn't, and what could explain each surprise? If an interaction was large, say which simple effects a practitioner should act on. Which exploratory results deserve a study of their own?
:::

:::writeup
id: limitations
title: Limitations
words: 60
--- prompt
What can't this study tell you? Think about the single small network and dataset, the levels you chose, the number of seeds, any hypothesis the pilot said was underpowered, and what the analysis assumes. Reviewers trust papers that state their own limits.
:::

:::writeup
id: conclusion
title: Conclusion
words: 30
--- prompt
Answer your question in a short paragraph, as strongly as the evidence allows and no more strongly.
:::

:::writeup
id: references
title: References
words: 10
--- prompt
The sources your introduction and discussion cite, as a list: one per line, each starting with a dash, written as Authors (year). Title. *Venue*. The methods references are added for you. If you kept the default question, good places to start are Goyal and others (2017) on warmup for large-batch training, Loshchilov and Hutter (2017) on cosine schedules, Gotmare and others (2019) on what warmup changes, and Kalra and Barkeshli (2024) on why it helps.
:::
