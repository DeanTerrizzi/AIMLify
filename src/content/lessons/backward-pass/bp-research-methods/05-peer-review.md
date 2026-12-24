---
id: peer-review
title: Peer Review from Both Sides
summary: How machine learning peer review works, how noisy it is, and how to take part well. Conference review at scale, the NeurIPS consistency experiments, a simple model of reviewer noise, writing reviews that help, rebuttals that work, calibrating harsh and lenient reviewers, and the rules on confidentiality and language models.
minutes: 28
xp: 130
tags: research, peer review, conferences, rebuttals, reviewer agreement
added: 0.5.0
---

Peer review decides what gets published, shapes careers and, at its best, improves papers. In machine learning it happens mostly at conferences, at a scale no other field matches, and the field has studied its own review process unusually openly. You'll see it from both sides: as an author, and soon as a reviewer, since most major venues now require authors to review.

## How conference review works

A typical cycle at NeurIPS, ICML or ICLR:

1. **Submission** by a fixed deadline, usually double-blind, through OpenReview or a similar system.
2. **Desk rejection** of papers that break the rules: too long, not anonymous, out of scope, or under review elsewhere at the same time.
3. **Assignment** of three to five reviewers per paper, using reviewers' bids and automatic matching of reviewers' papers to the submission, overseen by an **area chair**.
4. **Reviews**: a summary, strengths and weaknesses, questions, a score on a fixed scale and a confidence level.
5. **Rebuttal and discussion**: the authors respond, reviewers and the area chair discuss, and scores may change.
6. **Meta-review and decision**: the area chair writes a recommendation, and senior area chairs and programme chairs calibrate decisions across the conference.

ICLR makes submissions, reviews and discussions public on OpenReview, and NeurIPS publishes the reviews of accepted papers.

Journals work differently. **JMLR** is the field's long-established journal. **TMLR**, Transactions on Machine Learning Research, launched in 2022. It reviews papers continuously, without deadlines, and accepts those whose claims are supported by convincing evidence and that some part of its audience would find interesting, without judging novelty or significance. That makes it a natural home for careful empirical studies and replications.

## The scale

The NeurIPS main track received 21,575 valid submissions in 2025 and accepted 5,290, or 24.5%. In 2026 it received 30,709, 42% more, and accepted 7,899, or 25.7%. That took more than 30,000 reviewers and over 3,000 area chairs. At this scale many reviewers are PhD students, assignment is largely automated, and rules requiring authors to review are what keep the system running.

## How noisy is it?

In 2014, NeurIPS (then called NIPS) ran an experiment: about 10% of submissions were reviewed by two independent committees. The committees disagreed on about a quarter of those papers, and roughly half the papers accepted by one committee would have been rejected by the other (Cortes and Lawrence, 2021). NeurIPS repeated the experiment in 2021 with 882 duplicated papers. The committees disagreed on 23% of them, and 50.6% of the papers accepted by one committee were rejected by the other (Beygelzimer and others, 2023). Disagreement was especially high over which papers deserved spotlights and orals. Growth hadn't made review more arbitrary, but it hadn't made it less so either.

In practice this means:

- **Near the threshold, acceptance is partly luck.** Clearly strong and clearly weak papers are mostly classified consistently; the uncertainty concentrates in the large middle.
- **One rejection is weak evidence** about a paper's quality. Improve it using the reviews and resubmit.
- **Acceptance counts are rough measures** of a researcher's ability. Good hiring committees look at the work itself.

A simple model explains the numbers. Give each paper a true quality $q$ drawn from a standard normal distribution, and let each of its $k$ reviewers see that quality plus independent noise with standard deviation $\sigma$. A committee accepts the fraction $a$ of papers with the highest mean scores. The mean score has standard deviation $\sqrt{1 + \sigma^2/k}$, so the acceptance threshold is $t = z_{1-a}\sqrt{1 + \sigma^2/k}$. A paper of quality $q$ is accepted with probability

$$P(\text{accept} \mid q) = \Phi\!\left(\frac{q - t}{\sigma/\sqrt{k}}\right)$$

With three reviewers, a 25% acceptance rate and reviewer noise 1.5 times the spread of true quality, the model reproduces NeurIPS's numbers: committees disagree on about a quarter of papers and share only about half their acceptances. In that model, papers truly in the top 10% are still rejected almost one time in five, and a paper right at the edge of the top 10% about one time in three. You'll check this in the exercise.

## Writing a good review

A review serves two readers: the area chair, who must decide, and the authors, who should be able to improve the paper.

- **Summarise the paper in your own words.** It shows you understood it, and a misunderstanding here tells the authors which part was unclear.
- **Check the claims against the evidence.** Are the baselines strong and fairly tuned? Are the error bars meaningful? Do the experiments support the conclusions as stated?
- **Separate fatal problems from fixable ones**, and rank weaknesses by importance. "The main result disappears against a tuned baseline" and "the font in figure 3 is small" don't belong in the same list.
- **Ask questions whose answers would change your score**, and say so.
- **Request only feasible experiments.** Asking for a run at ten times the paper's compute budget doesn't help anyone.
- **Judge the paper that was submitted**, not the one you would have written. Novelty can lie in the question, the analysis or the evidence, not only in the method.
- **Be specific, kind and calibrated.** Write as if you'll meet the authors, because you may. Don't demand citations to your own work.
- **State your confidence honestly**, and say which parts you couldn't check.

**Confidentiality** is absolute. A submission is unpublished work: don't share it, don't use its ideas before publication, and don't paste it into tools that may store it or train on it. Venues have tightened their rules on language models. ICLR 2026 held reviewers responsible for their reviews and warned that reviewers who posted low-quality reviews with false claims or hallucinated references would face consequences, including desk rejection of their own submissions. The problem was real. Pangram, a company that makes AI-text detectors, analysed about 75,800 ICLR 2026 reviews and estimated that around 21% were fully AI-generated, though such detectors also flag some human writing that was polished with AI.

## Rebuttals

The rebuttal is your one chance to change minds. The area chair is its most important reader, so write for them.

- **Wait a day** before responding. Then sort the comments into misunderstandings, valid weaknesses, requests for experiments and disagreements of taste.
- **Lead with what matters most**: a misunderstanding behind a low score, or a new experiment that answers the main concern.
- **Run the cheap experiments** reviewers asked for, and report the results with numbers.
- **Concede valid points** and say how the paper will change. It makes you more credible on the points you contest.
- **Stay courteous and specific.** Quote each point briefly before answering it, and never argue about a reviewer's tone.

## Calibrating reviewers

Reviewers differ in harshness: one reviewer's 5 is another's 7. If every paper had the same reviewers this would cancel out, but each paper gets a different handful. One fix fits an **additive model** in which each score is a global mean, plus a paper effect, plus a reviewer effect, plus noise, and then ranks papers by their estimated effects. Because reviewers review several papers, the model can tell a harsh reviewer from a weak paper. NeurIPS 2014 calibrated its scores with a model of this kind (Cortes and Lawrence, 2021), though decisions still rested on reading the reviews.

Agreement between reviewers can be measured with **Cohen's kappa**, which compares the observed agreement $p_o$ with the agreement $p_e$ expected by chance from each reviewer's overall rates:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

A kappa of 1 is perfect agreement and 0 is no better than chance. Two reviewers who each accept 25% of papers at random would agree 62.5% of the time, which sounds high until you see that it's exactly chance.

:::exercise
id: review-noise
title: How noisy is peer review?
--- prompt
Implement:

- `cohen_kappa(a, b)`: Cohen's kappa for two equal-length sequences of labels. $p_e$ sums, over every label, the product of the two raters' rates for that label. Return 1.0 if $p_e = 1$.
- `p_accept(quality, accept_rate, n_reviewers, noise_sd)`: the lesson's acceptance probability for a paper of the given true quality, measured in standard deviations of true quality. Use `NormalDist()` for $\Phi$ and $z$.
- `simulate_committees(n_papers, accept_rate, n_reviewers, noise_sd, seed=0)`: draw true qualities from a standard normal, then for each of two independent committees draw every reviewer's score as quality plus normal noise, average each paper's scores, and accept the top `round(accept_rate * n_papers)` papers. Return a dict with `"disagreement"`, the fraction of papers the committees decide differently; `"overlap"`, the fraction of the first committee's acceptances that the second also accepts; and `"precision"`, the fraction of the first committee's acceptances that are in the true top group of the same size. The tests check values approximately, so the order of random draws doesn't matter.
- `calibrate_scores(reviews, n_iters=50, reg=1.0)`: `reviews` is a list of `(paper, reviewer, score)` tuples. Let $\mu$ be the mean of all scores and start every paper effect $q_p$ and reviewer effect $b_r$ at 0. Then repeat `n_iters` times: set each $q_p$ to the sum of $s - \mu - b_r$ over its reviews divided by (its number of reviews + `reg`), and then each $b_r$ to the sum of $s - \mu - q_p$ over its reviews divided by (its number of reviews + `reg`). Return a dict mapping each paper to $\mu + q_p$.
--- starter
import math
import numpy as np
from statistics import NormalDist

def cohen_kappa(a, b):
    return sum(x == y for x, y in zip(a, b)) / len(a)

def p_accept(quality, accept_rate, n_reviewers, noise_sd):
    return accept_rate

def simulate_committees(n_papers, accept_rate, n_reviewers, noise_sd, seed=0):
    return {"disagreement": 0.0, "overlap": 1.0, "precision": 1.0}

def calibrate_scores(reviews, n_iters=50, reg=1.0):
    totals, counts = {}, {}
    for p, r, s in reviews:
        totals[p] = totals.get(p, 0) + s
        counts[p] = counts.get(p, 0) + 1
    return {p: totals[p] / counts[p] for p in totals}
--- solution
import math
import numpy as np
from statistics import NormalDist

def cohen_kappa(a, b):
    a, b = list(a), list(b)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in set(a) | set(b))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)

def p_accept(quality, accept_rate, n_reviewers, noise_sd):
    nd = NormalDist()
    t = nd.inv_cdf(1 - accept_rate) * math.sqrt(1 + noise_sd ** 2 / n_reviewers)
    return nd.cdf((quality - t) / (noise_sd / math.sqrt(n_reviewers)))

def simulate_committees(n_papers, accept_rate, n_reviewers, noise_sd, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(n_papers)
    m = round(accept_rate * n_papers)
    def top(scores):
        return set(np.argsort(-scores)[:m].tolist())
    A = top(q + rng.normal(0, noise_sd, (n_reviewers, n_papers)).mean(axis=0))
    B = top(q + rng.normal(0, noise_sd, (n_reviewers, n_papers)).mean(axis=0))
    best = top(q)
    return {"disagreement": len(A ^ B) / n_papers, "overlap": len(A & B) / m, "precision": len(A & best) / m}

def calibrate_scores(reviews, n_iters=50, reg=1.0):
    mu = sum(s for _, _, s in reviews) / len(reviews)
    q = {p: 0.0 for p, _, _ in reviews}
    b = {r: 0.0 for _, r, _ in reviews}
    for _ in range(n_iters):
        total, count = dict.fromkeys(q, 0.0), dict.fromkeys(q, 0)
        for p, r, s in reviews:
            total[p] += s - mu - b[r]
            count[p] += 1
        q = {p: total[p] / (count[p] + reg) for p in q}
        total, count = dict.fromkeys(b, 0.0), dict.fromkeys(b, 0)
        for p, r, s in reviews:
            total[r] += s - mu - q[p]
            count[r] += 1
        b = {r: total[r] / (count[r] + reg) for r in b}
    return {p: mu + q[p] for p in q}
--- tests
import numpy as np
assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0 and cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]) == 0.0, "Perfect agreement: 1; chance-level agreement: 0"
assert abs(cohen_kappa(list("aabbcc"), list("abbbcc")) - 0.75) < 1e-12, "Five of six agree, against a third by chance"
rng = np.random.default_rng(0)
x, y = rng.random(4000) < 0.25, rng.random(4000) < 0.25
assert abs(np.mean(x == y) - 0.625) < 0.03 and abs(cohen_kappa(x, y)) < 0.05, "Random 25% accepters agree 62.5% of the time, yet kappa is about 0"
assert abs(p_accept(1.2816, 0.25, 3, 1.5) - 0.673) < 0.002, "A paper right at the edge of the top 10% is accepted only about two times in three"
assert abs(p_accept(0.0, 0.25, 3, 1.5) - 0.151) < 0.002, "A median paper still gets in 15% of the time"
assert p_accept(1.2816, 0.25, 3, 1e-6) > 0.999 and p_accept(1.2816, 0.25, 10, 1.5) > p_accept(1.2816, 0.25, 3, 1.5), "Less noise or more reviewers help good papers"
sim = simulate_committees(20000, 0.25, 3, 1.5)
assert abs(sim["overlap"] - 0.5) < 0.05 and abs(sim["disagreement"] - 0.24) < 0.03, f"σ = 1.5 reproduces NeurIPS: overlap {sim['overlap']:.2f}"
sharp = simulate_committees(20000, 0.25, 3, 0.5)
assert sharp["overlap"] > 0.75 and sharp["precision"] > 0.8, "Precise reviewers agree with each other and with the truth"
coin = simulate_committees(20000, 0.25, 3, 100)
assert abs(coin["overlap"] - 0.25) < 0.03, "Pure noise: the committees overlap only by chance, 25%"
rng = np.random.default_rng(3)
quality, bias = rng.standard_normal(300), rng.normal(0, 1.0, 60)
reviews = [(p, int(r), quality[p] + bias[r] + rng.normal(0, 0.5)) for p in range(300) for r in rng.choice(60, 3, replace=False)]
raw = [np.mean([s for pp, _, s in reviews if pp == p]) for p in range(300)]
cal = calibrate_scores(reviews)
r_raw = np.corrcoef(raw, quality)[0, 1]
r_cal = np.corrcoef([cal[p] for p in range(300)], quality)[0, 1]
assert r_cal > r_raw + 0.05, f"Removing reviewer harshness tracks true quality better: {r_cal:.2f} vs {r_raw:.2f}"
assert cohen_kappa([1, 1], [1, 1]) == 1.0, "If both raters always give the same label, chance agreement is 1: return 1.0"
assert abs(sharp["precision"] - 0.858) < 0.03, f"With σ = 0.5 about 86% of the accepted papers belong in the true top quarter; got {sharp['precision']:.2f}"
two_rounds = calibrate_scores([("p1", "r1", 4), ("p1", "r2", 2), ("p2", "r1", 5)], n_iters=2)
assert abs(two_rounds["p1"] - 3.265432) < 1e-6 and abs(two_rounds["p2"] - 4.092593) < 1e-6, f"Two rounds by hand give 3.265 and 4.093; got {two_rounds}"
--- hint
For p_accept, the threshold is z(1 − rate) × √(1 + σ²/k), and a paper's mean score has noise σ/√k around its quality. For calibration, alternate: paper effects from scores with reviewer effects removed, then reviewer effects from scores with paper effects removed, dividing each sum by (count + reg).
:::

:::quiz
Q: In the NeurIPS 2021 consistency experiment, roughly what share of the papers accepted by one committee were rejected by the other?
+ About half
- About 5%
- About 90%
E: 50.6% in 2021, close to the 49.5% found in 2014.

Q: Two reviewers each accept 25% of papers at random. How often do they agree?
= 0.625 ~ 0.005
E: Both accept with probability 0.0625 and both reject with 0.5625, for 0.625 in total. That's why kappa corrects for chance.

Q: What's the best use of a rebuttal?
+ Answer the most important concerns first, with new results where possible, and concede valid points
- Point out that reviewers misread the paper, in detail, for every comment
- Repeat the abstract more persuasively
E: The area chair needs to see which concerns are resolved and which aren't.

Q: Why can an additive model separate a harsh reviewer from a weak paper?
+ Reviewers score several papers, and papers have several reviewers
- Harsh reviewers always give low confidence, so their scores can be left out
- It ignores papers with one reviewer
E: The overlapping assignments let the model compare reviewers on shared papers. So it can estimate the two effects together.

Q: Is it acceptable to paste a submission into a public chatbot to help write your review?
+ No, because submissions are confidential
- Yes, if you check the output carefully before sending it
- Yes, if the paper has already been posted on arXiv
E: Venues restrict sharing them with tools that may store them. Confidentiality covers the submission itself; many venues also require disclosure of any permitted LLM use.
:::
