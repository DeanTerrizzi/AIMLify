---
id: research-methods
title: Research Methods
description: Experimental statistics, fair comparisons, reading and reviewing papers, and evaluation hygiene.
icon: Microscope
---

Q: Two sources of noise in ML results
A: The finite test set (sampling error in the score) and training randomness (seeds, data order, initialisation). Report both, or at least know which one dominates.

Q: Standard error of a benchmark accuracy
A: $\sqrt{p(1 - p)/n}$: about 1.4 points at 80% accuracy on 800 questions. Gaps smaller than about twice that aren't reliable on their own.

Q: How many seeds?
A: Enough that the standard error of the difference between two methods, $\sigma\sqrt{2/n}$, is well below the effect you care about. Measure the seed spread in a pilot; 3 seeds rarely separate small effects.

Q: Reporting the best of $n$ seeds
A: The maximum of $n$ runs is biased upwards, by about 1.5 standard deviations for 10 runs. Report the mean and spread over the same number of seeds for every method.

Q: Fair hyperparameter tuning
A: Give every method, baselines included, the same tuning budget, search procedure and validation data. Untuned baselines make new methods look better than they are.

Q: Ablation study
A: Remove or replace one component at a time to measure what it contributes. Components that interact also need joint ablations.

Q: Aggregating results across tasks
A: A mean can be driven by one task with a big change or a wide score range. Show per-task results alongside win counts, medians or normalised scores.

Q: The garden of forking paths
A: Many small analysis choices made after seeing the data (metrics, subsets, preprocessing) inflate false positives, even without deliberate fishing. Decide them in advance, and report what you tried.

Q: Holm–Bonferroni
A: Sort the p-values and compare the $k$-th smallest (counting from 0) with $\alpha/(m - k)$, stopping at the first failure. It controls the family-wise error rate like Bonferroni, with more power.

Q: Benjamini–Hochberg
A: Sort the $m$ p-values, find the largest $k$ with $p_{(k)} \le k\alpha/m$, and reject the $k$ smallest. It controls the false discovery rate, with more power than family-wise control when testing many hypotheses.

Q: The Heilmeier questions
A: What are you trying to do? How is it done today, and what limits it? What's new in your approach, and why will it work? Who cares? What are the risks, costs and timeline? How will you measure progress?

Q: Kill criteria
A: A result, decided before you start, that would make you stop or change direction, such as "no gain over a tuned baseline after a two-week pilot". It guards against sunk-cost thinking.

Q: The three-pass way to read a paper
A: First pass: title, abstract, figures and conclusions, then decide whether to go on. Second: read properly, skipping proofs. Third: re-derive or re-implement it to really understand it.

Q: Benchmark contamination
A: Test items, or close paraphrases, in the training data inflate scores. Check for overlap, use canary strings and private or post-cutoff test sets, and compare with rephrased items.

Q: Benchmark saturation
A: When top scores near the ceiling or differ by less than the noise, the benchmark stops separating models. Move to harder or fresher evaluations, and expect Goodhart's law once a benchmark becomes the target.

Q: Elo ratings in model arenas
A: Fit a strength score for each model from pairwise human votes. A 100-point gap means about a 64% expected win rate; small gaps need confidence intervals.

Q: Writing a good review
A: Summarise the paper fairly, state its main claims and whether the evidence supports them, list concrete weaknesses and questions that could change your mind, and separate major issues from minor ones.

Q: Claims and evidence
A: Every claim in the abstract and introduction should point to a specific experiment or proof, and be scoped to what was actually tested.

Q: Reproducibility checklist
A: Code, data (or how to get it), exact configurations and seeds, software versions, the compute used, and the number of runs behind every number, plus scripts that regenerate the tables.
