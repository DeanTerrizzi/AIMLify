---
id: reading-papers
title: Reading and Implementing Papers
summary: How to keep up with ML research without drowning. Finding papers, the three-pass reading method, reading critically, turning equations into code, and reproducing results.
minutes: 20
xp: 100
tags: research, papers, reproduction, career
---

Machine learning moves faster than any textbook. Research engineers and scientists read papers weekly, and even applied engineers regularly need to adopt a technique from a paper published last month. Reading efficiently, judging claims critically and turning equations into working code are skills you can practise deliberately.

## Where papers live

- **arXiv** (cs.LG, cs.CL, cs.CV, stat.ML) gets nearly everything first, as preprints that may never be peer-reviewed.
- **Conferences** are the main peer-reviewed venues: NeurIPS, ICML and ICLR for general ML; ACL, EMNLP and NAACL for language; CVPR, ICCV and ECCV for vision. OpenReview often publishes the reviews too, which are a free lesson in critique.
- **Lab blogs and technical reports** from industry labs often describe the largest systems, sometimes with fewer details than a peer-reviewed paper.
- To filter the flood: follow a few researchers you trust, use curated newsletters and reading groups, and check what a paper cites and what cites it.

## The three-pass method

Keshav's well-known advice is to read in up to three passes, stopping whenever the paper stops being relevant:

1. **Five minutes**: title, abstract, introduction, section headings, figures and the conclusion. What's the claim? Is it relevant to you? Most papers stop here.
2. **An hour**: read the body, skipping proofs. Study the figures and tables closely: axes, error bars, baselines. Note the references you'd need.
3. **Several hours**: re-derive the key equations and re-implement the method in your head or in code. Challenge every assumption. Reserve this for papers you'll build on or review.

## Reading critically

Questions that separate solid results from fragile ones:

- **Baselines**: are they strong and tuned with the same effort as the new method? Weak baselines are the most common way small ideas look large.
- **Variance**: how many random seeds? Are there error bars or confidence intervals? A 0.3-point gain from one seed may be noise.
- **Ablations**: does removing each component show that it matters?
- **Compute**: is the improvement simply from more compute, data or parameters?
- **Evaluation**: are the benchmarks appropriate, held out and uncontaminated? Were hyperparameters tuned on the test set?
- **Scope**: does the method work at a different scale, or on other datasets?

## From equation to code

Implementing a paper exposes everything the prose glossed over. Habits that help:

- Write down the **shape** of every tensor in every equation before coding.
- Look for **conventions** that change results: natural versus base-2 logs, sums versus means, which axis is normalised, whether a constant is divided by $K$ or $K - 1$.
- Start with a **tiny problem** you can check by hand, or reproduce a single number from the paper before scaling up.
- Compare against the authors' code if it exists (the paper or its arXiv page usually links to it), but read the paper first so you notice when code and paper disagree. They often do.

## Reproduction as a career move

Reproducing a recent paper, especially one without public code, and writing up what worked, what didn't and why, is one of the best portfolio projects for research roles. It proves you can read, implement, debug and evaluate: the core of the research engineer job.

:::exercise
id: research-label-smoothing
title: Implement a technique from its paper
--- prompt
Label smoothing (Szegedy et al., 2016) replaces the one-hot training target with a softened distribution $q'_k = (1 - \varepsilon)\,\mathbb 1[k = y] + \varepsilon/K$ over $K$ classes (note: $\varepsilon/K$ goes to **every** class, including the true one, which matches PyTorch's `label_smoothing` argument). Write `smoothed_ce(logits, targets, eps=0.1)` returning the mean over examples of $-\sum_k q'_k \log p_k$, where $p$ is the softmax of the logits. Use a stable log-softmax.
--- starter
import numpy as np

def smoothed_ce(logits, targets, eps=0.1):
    logits = np.asarray(logits, dtype=float)
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-np.mean(logp[np.arange(len(targets)), targets]))
--- solution
import numpy as np

def smoothed_ce(logits, targets, eps=0.1):
    logits = np.asarray(logits, dtype=float)
    N, K = logits.shape
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    q = np.full((N, K), eps / K)
    q[np.arange(N), targets] += 1 - eps
    return float(-np.mean(np.sum(q * logp, axis=1)))
--- tests
import numpy as np
rng = np.random.default_rng(0)
L = rng.normal(size=(5, 4))
t = np.array([0, 3, 1, 1, 2])
z = L - L.max(1, keepdims=True)
lp = z - np.log(np.exp(z).sum(1, keepdims=True))
plain = -np.mean(lp[np.arange(5), t])
assert np.isclose(smoothed_ce(L, t, eps=0.0), plain), "With eps = 0 this is ordinary cross-entropy"
assert np.isclose(smoothed_ce(np.zeros((3, 4)), [0, 1, 2], eps=0.3), np.log(4)), "Uniform predictions cost ln K whatever eps is"
q = np.full(4, 0.1 / 4)
q[2] += 0.9
best = smoothed_ce(np.log(q)[None, :], [2], eps=0.1)
for scale in (0.5, 2.0, 5.0):
    assert smoothed_ce(scale * np.log(q)[None, :], [2], eps=0.1) > best, "The loss is minimised by predicting exactly the smoothed target, not a sharper one"
assert np.isclose(best, -np.sum(q * np.log(q))), "At the optimum the loss equals the entropy of the smoothed target"
--- hint
Build the target matrix: fill with `eps / K`, then add `1 − eps` at each row's true class. The loss is the mean over rows of `−sum(q * log_softmax(logits))`.
:::

:::quiz
Q: In the three-pass method, what is the goal of the first pass?
+ Get the gist, and decide whether to read further
- Re-derive every equation, so that nothing is left unclear before the second pass
- Reproduce the results
E: It takes minutes: the claim, the structure and the figures. Most papers you encounter only need the first pass.

Q: A paper reports +0.4 accuracy over a baseline from a single run with no error bars. What should you check first?
+ Whether the gain is larger than the seed noise
- Nothing: any gain over a published baseline is real
- The paper's citation count, and where it was published
E: Small single-seed gains are often within noise or due to an under-tuned baseline.

Q: Why write down every tensor's shape before implementing a paper's equations?
+ It catches unclear axes and sums before they become bugs
- Papers always include shapes, so that you can check yours against the ones printed
- It makes the code run faster
E: Most implementation bugs are shape or convention mismatches.

Q: With label smoothing ε = 0.1 and K = 10 classes, what target probability does the true class get?
= 0.9 + 0.1/10
E: 1 − ε + ε/K = 0.91, and each other class gets 0.01.
:::
