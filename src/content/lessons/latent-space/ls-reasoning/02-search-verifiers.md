---
id: search-verifiers
title: Search and Verifiers
summary: Spending inference compute on many attempts and choosing well. Why checking is easier than solving; best-of-n and how an imperfect verifier caps it; over-optimising a reward model; weighted voting; process reward models and automatic step labels; beam search and tree search, and where they work.
minutes: 28
xp: 130
tags: verifiers, best-of-n, process reward models, search, test-time compute
added: 0.5.0
---

A model that solves a problem one time in ten is not much use on its own. But if something can recognise the right answer, sampling twenty attempts and checking them makes it reliable. This lesson is about that "something", the verifier, and about searching over attempts and partial attempts.

## Checking is easier than solving

Many problems are far easier to check than to solve: a sudoku, a factorisation, a proof, a program with tests. Verifiers come in several kinds, roughly from most to least trustworthy:
- **Exact checks**: matching a known answer, running unit tests, or checking a proof with a proof assistant such as Lean. Even these can be incomplete. Weak tests pass wrong programs.
- **Outcome reward models** (ORMs): models trained to predict whether a complete solution is correct. Cobbe and others (2021), who introduced the GSM8K grade-school maths benchmark, found that a 6-billion-parameter model whose trained verifier picked the best of 100 samples slightly beat a fine-tuned model 30 times larger.
- **Process reward models** (PRMs): models that score each step, covered below.
- **Generative verifiers**: a language model asked to judge, often after reasoning about the answer. Training verifiers this way, as next-token prediction, can beat training them as classifiers (Zhang and others, 2024). Judges have known biases, though: they favour longer answers, the first option shown and, often, their own writing.
- **Self-checking**: the same model reviews its own work. Without outside feedback, this often fails. Huang and others (2024) found that asking models to find and fix their own reasoning errors frequently turned right answers into wrong ones. Reasoning models trained with RL do check their own work within their reasoning, and do it better, because checking was rewarded.

AlphaCode (2022) is a clear example of sampling plus checking. For each competitive programming problem it generated up to a million programs, ran them on the example tests in the problem statement, which removed about 99%, grouped the survivors by how they behaved on new inputs, and submitted ten. It ranked in the top 54% of human competitors.

## Best-of-n, and how the verifier limits it

**Best-of-n** samples $n$ answers and returns the one the verifier rates highest. With a perfect verifier, it succeeds whenever any sample is right, so its accuracy is pass@n from the reasoning RL lesson.

Real verifiers make mistakes. Suppose a sample is right with probability $p$, and the verifier passes right answers with probability $t$ and wrong ones with probability $f$. As $n$ grows, there will almost always be some passing samples, and a random one of them is right with probability equal to the verifier's precision:

$$\text{accuracy} \to \frac{p\,t}{p\,t + (1-p)\,f}$$

Take a hard problem with $p = 0.1$ and a good verifier with $t = 0.9$ and $f = 0.05$. Best-of-4 reaches 30%, best-of-16 reaches 60%, and then progress stops at 67%, however many samples you draw. Because wrong answers outnumber right ones nine to one, even a 5% false-positive rate lets many through. Stroebl and others (2024) found this ceiling in practice for code checked by unit tests: with imperfect tests, resampling a weaker model could not match a stronger one, and the extra "solutions" that passed were often wrong in ways the tests missed.

## Over-optimising a reward model

A learned reward model gives scores, not just pass or fail, and its scores contain errors. Choosing the top score from $n$ samples steers towards the samples where the score is most inflated. Gao and others (2023) measured this with a "gold" reward model standing in for the truth. As $n$ grew, the gold reward of the best-of-n choice first rose and then fell. They also gave a neat formula for how far best-of-n moves from the original model, measured by KL divergence:

$$\text{KL}_{\text{bon}} = \log n - \frac{n-1}{n}$$

Whether picking the top keeps helping depends on the *shape* of the errors. If errors are light-tailed like a Gaussian, the top score is still the best bet, with shrinking returns. If errors are heavy-tailed, the very highest scores come mostly from huge errors, and the true quality of the pick falls back towards average. Kwa and others (2024) showed that with heavy-tailed reward errors, optimising hard can give no real improvement at all, even with a KL penalty. The exercise draws both curves.

## Combining votes and verifiers

Majority voting ignores the verifier; best-of-n ignores agreement. **Weighted voting** uses both: add up the verifier's scores for each distinct final answer and pick the answer with the largest total. Two confident votes can beat three doubtful ones. It often works better than either method alone and is a common default.

The lab compares voting, best-of-n and a vote among the answers that pass. Raise the number of samples and watch where each one stops improving.

:::widget test-time
:::

## Process reward models

A process reward model scores each step of a solution, which helps in three ways. It catches errors where they happen, it gives credit for good partial work, and it can guide a search before a solution is finished.

Lightman and others (2023) had people label 800,000 individual steps in model-written solutions to competition maths problems. When choosing among many samples, a PRM trained on these labels solved 78% of a test subset, against 72% for an outcome reward model and 70% for majority voting.

Human step labels are expensive. **Math-Shepherd** (Wang and others, 2024) labels steps automatically. From the end of each step, sample several completions and check their final answers. A *hard* label marks the step good if any completion reaches the right answer; a *soft* label is the fraction that do. The soft label is a Monte Carlo estimate of the step's value, which makes a PRM a learned value function, as in RL.

To score a whole solution, the step scores are combined, typically by taking the minimum (a solution is as good as its weakest step), the product (the chance every step is right, as Lightman and others did) or the score of the last step.

PRMs have real weaknesses. "Can still reach the answer" is not the same as "is correct", since a wrong step can still be followed by a lucky recovery. Step boundaries are vague in free-form reasoning, and a policy optimised against a PRM learns to exploit its errors. DeepSeek's report on R1 listed PRMs among its unsuccessful attempts for these reasons. Today PRMs are more often used to rerank or guide search than as the main training reward.

## Searching over steps

With a step-level verifier, you can search over partial solutions instead of sampling whole ones:
- **Beam search** keeps the $w$ best partial solutions, extends each by one step, scores the extensions and again keeps the best $w$. The exercise's toy is a six-digit combination with four options per digit. Random guessing needs thousands of tries, while beam search with a fairly noisy step check keeps the right combination 98% of the time with 84 checks.
- **Tree of Thoughts** (Yao and others, 2023) has the model propose several possible next steps, rate them itself, and explore them breadth-first or depth-first with backtracking. On the Game of 24, a puzzle about combining four numbers to make 24, it raised GPT-4's success rate from 4% with chain of thought to 74%.
- **Monte Carlo tree search**, which powered AlphaGo, balances exploring new branches against deepening promising ones using value estimates. It shines with an exact verifier. AlphaProof (2024) searched for proofs that Lean could check and, together with AlphaGeometry 2, reached silver-medal standard at that year's International Mathematical Olympiad. For free-form language, where steps are ill-defined and the branching is enormous, it has been harder. DeepSeek also listed it among their unsuccessful attempts for R1.

Search spends verifier calls on partial solutions, so it inherits the verifier's errors. In the exercise, widening the beam from 1 to 4 keeps the right answer in the pool far more often: 98% of the time instead of 87%. But when the same noisy verifier picks the final winner, more candidates mean more chances for a wrong one to outscore it. The top pick is right 93% of the time at width 4, and only 83% at width 16. Snell and others (2024) saw the same pattern in real models. Beam search with a PRM beat best-of-n on hard problems and small budgets, but did worse on easy problems at large budgets, because it over-optimised the PRM. Choosing among these methods by problem and budget is the subject of the next lesson.

:::exercise
id: verifier-search
title: Verifiers, best-of-n and beam search
--- prompt
Explore what verifiers can and can't do.

**Best-of-n with a pass/fail verifier.** A sample is correct with probability `p`. The verifier passes a correct sample with probability `tpr` and a wrong one with probability `fpr`. Best-of-n draws `n` samples and returns a random one of those that pass; if none pass, it returns a random one of all `n`. `best_of_n_accuracy(p, tpr, fpr, n)` returns the exact probability that the returned sample is correct.

**Over-optimisation.** `best_of_n_quality(quality, proxy)` takes two arrays of shape `(trials, n)`: each sample's true quality, and the score a reward model gives it. In each trial, pick the sample with the highest score. Return the average true quality of the picks.

**Weighted voting.** `weighted_vote(answers, scores)` adds up the scores for each distinct answer and returns the answer with the largest total, breaking ties in favour of the answer seen first.

**Process rewards.**
- `rollout_labels(rollouts, hard=True)` makes Math-Shepherd step labels. `rollouts[i]` is a list of booleans saying whether each completion sampled from the end of step `i` reached the right answer. A hard label is `1.0` if any did and `0.0` otherwise; a soft label is the fraction that did.
- `solution_score(step_scores, how)` combines step scores into one score, with `how` being `'min'`, `'prod'` or `'last'`.

**Search.** `beam_search(start, expand, score, width, depth)` begins with the list `[start]`. At each of `depth` steps, it extends every partial solution `x` in the list with `expand(x)`, which returns a list of extensions, and keeps the `width` candidates with the highest `score`. Return the final list, best first.
--- starter
import numpy as np

def best_of_n_accuracy(p, tpr, fpr, n):
    return p

def best_of_n_quality(quality, proxy):
    return float(quality[:, 0].mean())

def weighted_vote(answers, scores):
    return answers[0]

def rollout_labels(rollouts, hard=True):
    return [0.0 for _ in rollouts]

def solution_score(step_scores, how):
    return step_scores[-1]

def beam_search(start, expand, score, width, depth):
    return [start]
--- solution
import numpy as np

def best_of_n_accuracy(p, tpr, fpr, n):
    good = p * tpr
    bad = (1 - p) * fpr
    q = 1 - good - bad
    precision = good / (good + bad) if good + bad > 0 else 0.0
    fail_correct = p * (1 - tpr) / q if q > 0 else 0.0
    return (1 - q ** n) * precision + q ** n * fail_correct

def best_of_n_quality(quality, proxy):
    pick = np.argmax(proxy, axis=1)
    return float(quality[np.arange(len(quality)), pick].mean())

def weighted_vote(answers, scores):
    totals = {}
    for a, s in zip(answers, scores):
        totals[a] = totals.get(a, 0.0) + s
    return max(totals, key=totals.get)

def rollout_labels(rollouts, hard=True):
    return [float(any(r)) if hard else float(np.mean(r)) for r in rollouts]

def solution_score(step_scores, how):
    if how == 'min':
        return float(min(step_scores))
    if how == 'prod':
        return float(np.prod(step_scores))
    return float(step_scores[-1])

def beam_search(start, expand, score, width, depth):
    beams = [start]
    for _ in range(depth):
        candidates = [c for b in beams for c in expand(b)]
        candidates.sort(key=score, reverse=True)
        beams = candidates[:width]
    return beams
--- tests
import numpy as np
assert abs(best_of_n_accuracy(0.3, 0.8, 0.1, 1) - 0.3) < 1e-12, "With one sample, best-of-n is just the model's accuracy"
assert abs(best_of_n_accuracy(0.2, 1.0, 0.0, 10) - (1 - 0.8 ** 10)) < 1e-12, "With a perfect verifier, best-of-n accuracy is pass@n"
assert abs(best_of_n_accuracy(0.1, 0.9, 0.05, 1000) - 0.09 / 0.135) < 1e-9, "As n grows, accuracy approaches the verifier's precision, 2/3 here"
assert abs(best_of_n_accuracy(0.4, 1.0, 1.0, 7) - 0.4) < 1e-12 and abs(best_of_n_accuracy(0.4, 0.0, 0.0, 7) - 0.4) < 1e-12, "A verifier that passes everything, or nothing, doesn't help"
rng = np.random.default_rng(0)
for n in (3, 12):
    correct = rng.random((40000, n)) < 0.25
    passed = np.where(correct, rng.random((40000, n)) < 0.7, rng.random((40000, n)) < 0.2)
    pick = (rng.random((40000, n)) + passed).argmax(axis=1)
    simulated = correct[np.arange(40000), pick].mean()
    assert abs(best_of_n_accuracy(0.25, 0.7, 0.2, n) - simulated) < 0.015, f"A simulation gives about {simulated:.3f} at n = {n}"
rng = np.random.default_rng(1)
quality = rng.standard_normal((2000, 1024))
light = quality + rng.standard_normal((2000, 1024))
heavy = quality + rng.standard_t(2.0, (2000, 1024))
ns = [1, 4, 16, 64, 256, 1024]
light_curve = [best_of_n_quality(quality[:, :n], light[:, :n]) for n in ns]
heavy_curve = [best_of_n_quality(quality[:, :n], heavy[:, :n]) for n in ns]
assert all(b > a for a, b in zip(light_curve, light_curve[1:])) and light_curve[-1] > 2, f"With light-tailed errors, picking the top score keeps helping: {np.round(light_curve, 2)}"
peak = int(np.argmax(heavy_curve))
assert 0 < peak < 4 and heavy_curve[-1] < 0.5 * heavy_curve[peak], f"With heavy-tailed errors, true quality rises and then falls back: {np.round(heavy_curve, 2)}"
assert weighted_vote(['7', '9', '7', '9', '9'], [0.9, 0.2, 0.8, 0.3, 0.1]) == '7', "Two confident votes for 7 outweigh three doubtful votes for 9"
assert weighted_vote(['a', 'b', 'b', 'a'], [0.5, 0.25, 0.25, 0.0]) == 'a', "Ties go to the answer seen first"
rolls = [[True, False, False, False], [False, False, False, False], [True, True, True, True]]
assert rollout_labels(rolls) == [1.0, 0.0, 1.0] and rollout_labels(rolls, hard=False) == [0.25, 0.0, 1.0], "Hard labels ask whether any completion succeeded; soft labels give the fraction that did"
steps = [0.9, 0.5, 0.8]
assert solution_score(steps, 'min') == 0.5 and abs(solution_score(steps, 'prod') - 0.36) < 1e-12 and solution_score(steps, 'last') == 0.8, "The weakest step, the product, and the last step"
assert beam_search(0, lambda x: [x + 1, x + 2], lambda x: x, 2, 3) == [6, 5], "Keep the best `width` candidates at each step, best first"
def lock(secret, sigma, seed):
    def expand(prefix):
        return [prefix + (c,) for c in range(4)]
    def score(prefix):
        right = prefix == secret[:len(prefix)]
        return float(right) + sigma * np.random.default_rng([seed, len(prefix), *prefix]).normal()
    return expand, score
def lock_rates(width, trials=150):
    top = kept = 0
    for t in range(trials):
        secret = tuple(int(v) for v in np.random.default_rng(1000 + t).integers(0, 4, 6))
        expand, score = lock(secret, 0.3, t)
        beams = beam_search((), expand, score, width, 6)
        top += beams[0] == secret
        kept += secret in beams
    return top / trials, kept / trials
(top1, kept1), (top4, kept4), (top16, kept16) = lock_rates(1), lock_rates(4), lock_rates(16)
assert kept4 > 0.95 and kept4 > kept1 + 0.05, f"A wider beam keeps the right combination more often: {kept1:.2f} at width 1, {kept4:.2f} at width 4"
assert top16 < top4 - 0.04, f"But when the noisy verifier picks the winner, more candidates means more chances to be fooled: {top4:.2f} at width 4, {top16:.2f} at width 16"
--- hint
For best-of-n, each sample independently passes and is right with probability `p*tpr`, passes and is wrong with probability `(1-p)*fpr`, or fails. If at least one passes, a random passing sample is right with probability `p*tpr / (p*tpr + (1-p)*fpr)`. If none pass, which happens with probability `q**n` where `q` is the chance of failing, a random failing sample is right with probability `p*(1-tpr) / q`. For the beam, build all the extensions, sort them with `key=score, reverse=True` and slice off the first `width`.
:::

:::quiz
Q: A model is right on 10% of samples. Its verifier passes 90% of right answers and 5% of wrong ones. Roughly what accuracy does best-of-n approach as n grows?
= 0.667 ~ 0.02
E: The precision is 0.09 / (0.09 + 0.045) = 2/3. False positives cap best-of-n, however many samples you draw.

Q: Why can choosing the best of many samples by a learned reward model make the true quality worse?
+ The highest scores increasingly come from the reward model's errors rather than real quality
- The KL divergence from the original model shrinks
- Larger n always reduces diversity to zero
E: Selection pressure finds where the proxy is most wrong, especially when its errors are heavy-tailed.

Q: Five samples answer 9, 9, 9, 7 and 7. The verifier gives the 9s scores of 0.2, 0.3 and 0.1, and the 7s scores of 0.9 and 0.8. What does weighted voting pick?
+ 7
- 9
- It's a tie
E: The totals are 1.7 for 7 and 0.6 for 9.

Q: How does Math-Shepherd label a step without human annotators?
+ It samples completions from the end of the step and checks whether they reach the right answer
- It asks a larger model to rewrite the step
- It labels every step of a correct solution as good
E: The fraction of successful completions estimates the step's value.

Q: In the exercise, why does a wider beam sometimes lower the chance that the top-ranked final answer is right?
+ With more candidates, a noisy verifier is more likely to rate some wrong one above the right one
- The verifier gets noisier as the beam widens
- Beam search can't find answers longer than its width
E: The verifier is just as noisy for each candidate, but with more candidates to rank it has more chances to be fooled.
:::
