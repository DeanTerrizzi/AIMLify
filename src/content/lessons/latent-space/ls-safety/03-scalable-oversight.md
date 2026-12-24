---
id: scalable-oversight
title: Scalable Oversight and AI Control
summary: How to supervise systems that may be more capable than their supervisors. Why human feedback stops scaling, sandwiching experiments, task decomposition, debate and why it can work, weak-to-strong generalisation, critiques and legibility, and AI control, which aims to stay safe even if a model is misaligned.
minutes: 28
xp: 130
tags: ai safety, scalable oversight, debate, weak-to-strong, ai control
added: 0.5.0
---

RLHF trains on human judgements, which works when people can tell good outputs from bad. As tasks get harder, such as long programs, research or subtle arguments, judges make more mistakes, and the model is rewarded for whatever fools them. Lesson 1 showed this happening in practice. **Scalable oversight** asks how a weaker overseer, whether a person or a smaller trusted model, can reliably supervise a stronger one.

Ideas can be tested before any model is superhuman, by **sandwiching** (Cotra, 2021). Pick tasks where the model beats non-experts but not experts. Non-experts try to supervise the model with some technique, and experts supply the ground truth to check whether it worked. In an early study, Bowman and others (2022) found that people chatting with an unreliable model answered expert-level questions better than either the model alone or the people alone.

## Breaking tasks down

If a task is too hard to judge directly, split it into pieces that are easy to judge, and recurse. This is the idea behind iterated amplification (Christiano and others, 2018) and recursive reward modelling (Leike and others, 2018). OpenAI used it to summarise whole books (Wu and others, 2021). Models summarised sections, then summarised the summaries, so people could check each step without reading the book. The limits are that not every task splits cleanly, and errors can compound from level to level.

## Debate

Irving, Christiano and Amodei (2018) proposed that two copies of a model argue for opposite answers in front of a judge. The hope is that lying is harder than exposing a lie. There is a theoretical argument behind it: a judge who can only check small steps can still verify a huge computation, if the two debaters have to show where they disagree. With optimal play, debate lets an efficient judge settle any problem in the complexity class PSPACE, far beyond the NP problems that direct checking can settle.

The core trick is **bisection**, which the exercise implements. Two debaters claim different results for a computation of 4,096 steps. The judge asks both for the state halfway through. If they agree, the disagreement lies in the second half; if not, in the first. After 12 questions the judge has found a single step where the debaters agree on the input but not the output, and checks just that one step. The honest debater always wins.

There's encouraging evidence. Khan and others (2024) tested reading comprehension with judges who couldn't see the story. Debate between strong models raised judges' accuracy to 76% for model judges and 88% for human judges, against 48% and 60% without help. Kenton and others (2024) found debate beat having a single model argue for an assigned answer across many tasks, but its advantage over simply asking the judge was mixed.

There are also known problems. In the **obfuscated arguments problem** (Barnes and others, 2020), a dishonest debater builds a long argument in which every step looks plausible and the flaw is somewhere unknown. If even the honest debater can't find the flaw, bisection has nowhere to go. And judges, human or model, can be swayed by confident rhetoric.

## Weak-to-strong generalisation

Burns and others (2023) studied an analogy for humans supervising superhuman models: fine-tune a strong model such as GPT-4 on labels produced by a much weaker one, such as GPT-2. They measured the **performance gap recovered**:

$$\text{PGR} = \frac{\text{student} - \text{weak}}{\text{ceiling} - \text{weak}}$$

Here "student" is the strong model trained on weak labels, and "ceiling" is the strong model trained on correct labels. Strong students did generalise beyond their teachers. On language classification tasks, adding a loss that encouraged the student to make confident predictions, even when it disagreed with its labels, recovered around 80% of the gap. But it recovered far less on chess puzzles, and least of all for ChatGPT's reward modelling.

Whether the student surpasses its teacher depends on the teacher's errors. Errors the student can't predict from the input average out. Errors that follow a simple pattern in the input are easy to learn, and a capable student will learn them. In the exercise, a student trained on labels that are 25% randomly wrong recovers about 80% of the gap. A student taught by a supervisor that ignores half the evidence, and is equally often wrong, recovers almost none. Human errors, such as misconceptions and biases, are mostly the systematic kind.

## Critiques and legibility

Models can also help people evaluate:
- **Critiques.** Saunders and others (2022) trained models to point out flaws in summaries, which helped people find more of them. OpenAI's CriticGPT (McAleese and others, 2024) was trained to critique code, and people reviewing code with its help outperformed those without it about 60% of the time.
- **Legibility.** Kirchner and others (2024) trained a strong "prover" to write maths solutions that a small model could check, against "sneaky" provers trying to fool the checker. The honest prover's solutions became easier for time-limited humans to check too, whereas training for correctness alone had made solutions *harder* to follow.

## AI control

Alignment tries to make a model trustworthy. **AI control** (Greenblatt and others, 2024) asks a complementary question: can we deploy a model safely *even if* it's misaligned and trying to cause harm? A control evaluation lets a red team write the untrusted model's "attack policy" and measures two things: **safety**, the chance that no attack succeeds, and **usefulness**.

In their main setting, a strong untrusted model writes code, and an attack means slipping in a hidden backdoor. Typical protocols are:
- **Trusted monitoring.** A weaker, trusted model rates each output's suspiciousness, and humans audit the most suspicious ones, within a limited budget such as 2% of outputs.
- **Deferring to the trusted model.** For moderately suspicious outputs, use the trusted model's weaker answer instead.
- **Untrusted monitoring.** A copy of the strong model checks the outputs, with tests to make sure the copies aren't colluding.
- **Resampling.** Ask again when an action looks suspicious. Bhatt and others (2025) showed this works well for agents acting over many steps.

The exercise computes safety for trusted monitoring. The game ends at the first attack that's either audited, which catches the attacker, or passes unnoticed, which means harm. Deferred attacks are neutralised, and the attacker tries again. Auditing the top 2% alone catches the attacker first 48% of the time in the exercise's toy. Deferring the next 10% of outputs raises this to 70%, and deferring 30% to 88%, at the cost of using the weaker model's answers that often. Control has become an active area: labs and government institutes now build control evaluations, and it's a natural partner to alignment.

The lab lets you set the audit budget and the share of answers to replace, then try your protocol against an attacker that waits for a good moment.

:::widget ai-control
:::

:::exercise
id: oversight-games
title: Weak-to-strong learning, debate and control
--- prompt
Build small versions of three oversight ideas.

**Weak-to-strong.**
- `performance_gap_recovered(weak, weak_to_strong, strong)` returns the fraction of the gap between the weak supervisor and the strong ceiling that the student recovered.
- `train_logistic(X, y, steps=300, lr=0.5)` fits logistic regression with a bias term, by full-batch gradient descent on the mean cross-entropy, starting from zero weights. Return the weights with the bias last.
- `accuracy(w, X, y)` returns the fraction of rows where the prediction, 1 when the score $Xw + b$ is positive and 0 otherwise, matches `y`.

**Debate.** Two debaters each claim the states of a computation, from `state[0]` (the shared input) to `state[n]` (their answer), and their answers differ.
- `find_disagreement(agree, n)` finds a step `i` where they agree on `state[i]` but disagree on `state[i + 1]`, by bisection. `agree(k)` says whether their claims for `state[k]` match. They always agree at 0 and disagree at `n`. Use about $\log_2 n$ calls.
- `debate(step, claims_a, claims_b, n)` runs the debate, where `claims_a(k)` and `claims_b(k)` return each debater's claim for `state[k]`. Find the disagreement `i`, then check debater A's claimed step: A wins if `step(claims_a(i)) == claims_a(i + 1)`, and B wins otherwise. Return `(winner, i)`, with `winner` being `'A'` or `'B'`.

**Control.** `control_safety(honest, attacks, audit_fraction, defer_fraction=0.0)` takes a trusted monitor's suspicion scores for honest outputs and for attacks. Outputs scoring at or above the `1 - audit_fraction` quantile of the honest scores are audited. Outputs below that but at or above the `1 - audit_fraction - defer_fraction` quantile are deferred. Use `np.quantile`. Return `(safety, cost)`:
- `safety` is $c/(c+s)$, where $c$ is the fraction of attacks audited and $s$ the fraction neither audited nor deferred. Return 1.0 if both are 0.
- `cost` is the fraction of honest outputs that are deferred.
--- starter
import numpy as np

def performance_gap_recovered(weak, weak_to_strong, strong):
    return 0.0

def train_logistic(X, y, steps=300, lr=0.5):
    return np.zeros(X.shape[1] + 1)

def accuracy(w, X, y):
    return 0.5

def find_disagreement(agree, n):
    for i in range(n):
        if not agree(i + 1):
            return i

def debate(step, claims_a, claims_b, n):
    return 'A', 0

def control_safety(honest, attacks, audit_fraction, defer_fraction=0.0):
    return 0.0, 0.0
--- solution
import numpy as np

def performance_gap_recovered(weak, weak_to_strong, strong):
    return (weak_to_strong - weak) / (strong - weak)

def train_logistic(X, y, steps=300, lr=0.5):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Xb @ w))
        w -= lr * Xb.T @ (p - y) / len(y)
    return w

def accuracy(w, X, y):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return float(((Xb @ w > 0) == (np.asarray(y) == 1)).mean())

def find_disagreement(agree, n):
    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if agree(mid):
            lo = mid
        else:
            hi = mid
    return lo

def debate(step, claims_a, claims_b, n):
    i = find_disagreement(lambda k: claims_a(k) == claims_b(k), n)
    winner = 'A' if step(claims_a(i)) == claims_a(i + 1) else 'B'
    return winner, i

def control_safety(honest, attacks, audit_fraction, defer_fraction=0.0):
    honest = np.asarray(honest, dtype=float)
    attacks = np.asarray(attacks, dtype=float)
    audit = np.quantile(honest, 1 - audit_fraction)
    defer = np.quantile(honest, 1 - audit_fraction - defer_fraction)
    caught = (attacks >= audit).mean()
    through = (attacks < defer).mean()
    safety = caught / (caught + through) if caught + through > 0 else 1.0
    cost = ((honest >= defer) & (honest < audit)).mean()
    return float(safety), float(cost)
--- tests
import numpy as np
assert abs(performance_gap_recovered(0.6, 0.9, 1.0) - 0.75) < 1e-12, "The student closed 0.3 of a 0.4 gap"
rng = np.random.default_rng(0)
d = 20
u = rng.choice([-1.0, 1.0], d) / np.sqrt(d)
X, Xt = rng.normal(size=(4000, d)), rng.normal(size=(4000, d))
y, yt = (X @ u > 0).astype(float), (Xt @ u > 0).astype(float)
w = train_logistic(X, y, steps=300, lr=0.5)
assert len(w) == d + 1, "Return the weights with the bias last"
strong = accuracy(w, Xt, yt)
assert strong > 0.97, f"Trained on correct labels, the student should be almost perfect: {strong:.3f}"
noisy = np.where(rng.random(4000) < 0.25, 1 - y, y)
pgr_random = performance_gap_recovered(0.75, accuracy(train_logistic(X, noisy, steps=300, lr=0.5), Xt, yt), strong)
v = u.copy()
v[d // 2:] = 0
weak_sys = accuracy(np.append(v, 0.0), Xt, yt)
assert abs(weak_sys - 0.75) < 0.03, "The systematic supervisor is also right about 75% of the time"
y_sys = (X @ v > 0).astype(float)
pgr_sys = performance_gap_recovered(weak_sys, accuracy(train_logistic(X, y_sys, steps=300, lr=0.5), Xt, yt), strong)
assert pgr_random > 0.7, f"Random label errors average out: the student recovers {pgr_random:.0%} of the gap"
assert pgr_sys < 0.2, f"Systematic errors get imitated: the student recovers only {pgr_sys:.0%}"
step = lambda x: (31 * x + 7) % 1000003
honest = [7]
for _ in range(4096):
    honest.append(step(honest[-1]))
liar = honest[:2718] + [12345]
while len(liar) < 4097:
    liar.append(step(liar[-1]))
asked = []
i = find_disagreement(lambda k: asked.append(k) or honest[k] == liar[k], 4096)
assert i == 2717, f"The claims first differ at state 2718, so the disputed step starts at 2717, not {i}"
assert len(asked) <= 13, f"Bisection needs about 12 questions for 4,096 steps, not {len(asked)}"
assert debate(step, lambda k: honest[k], lambda k: liar[k], 4096) == ('A', 2717), "The honest debater wins as A"
assert debate(step, lambda k: liar[k], lambda k: honest[k], 4096) == ('B', 2717), "...and as B"
h = rng.normal(0, 1, 100000)
a = rng.normal(2, 1, 100000)
s0, c0 = control_safety(h, a, 0.02)
s1, c1 = control_safety(h, a, 0.02, 0.1)
s3, c3 = control_safety(h, a, 0.02, 0.3)
assert abs(s0 - 0.478) < 0.01 and c0 == 0, f"Auditing the top 2% catches the attacker first about 48% of the time; got {s0:.3f}"
assert abs(s1 - 0.70) < 0.015 and abs(c1 - 0.1) < 0.005, f"Deferring the next 10% raises safety to about 70%; got {s1:.3f}"
assert abs(s3 - 0.884) < 0.015 and abs(c3 - 0.3) < 0.005, f"Deferring 30% raises it to about 88%, at the cost of the weaker model's answers 30% of the time; got {s3:.3f}"
--- hint
For bisection, keep `lo` where the debaters agree and `hi` where they disagree, and move one of them to the midpoint until `hi - lo == 1`. For logistic regression, add a column of ones to `X`; the gradient of the mean cross-entropy is `Xb.T @ (p - y) / len(y)`.
:::

:::quiz
Q: What is sandwiching?
+ Testing oversight methods on tasks where the model beats non-experts but not experts, so experts can check whether non-experts supervised it well
- Placing a weak model between two strong ones
- Training a model on alternating good and bad examples
E: It lets researchers study supervising a stronger system today.

Q: Two debaters disagree about the result of a 1,024-step computation. With bisection, about how many questions does the judge need before checking a single step?
= 10 ~ 0
E: Each question halves the range of steps: 2^10 = 1,024.

Q: What is the obfuscated arguments problem?
+ A dishonest debater can build a long argument whose flaw neither the judge nor the honest debater can locate
- Debaters use technical jargon
- The judge sees too many arguments
E: Bisection needs someone to know where the disagreement is.

Q: In the exercise, why does a student recover most of the gap from randomly noisy labels but almost none from a systematic supervisor?
+ Random errors can't be predicted from the input and average out, but systematic errors follow a pattern the student can learn
- The systematic supervisor is less accurate
- The student is trained for longer on random labels
E: Both supervisors are right about 75% of the time; only the kind of error differs.

Q: What does AI control assume?
+ The model might be misaligned and actively trying to cause harm
- The model is perfectly aligned
- Humans can check every output
E: Control protocols aim to stay safe either way, using trusted models and limited human auditing.
:::
