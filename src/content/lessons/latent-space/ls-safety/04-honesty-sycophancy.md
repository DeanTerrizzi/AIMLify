---
id: honesty-sycophancy
title: Honesty, Sycophancy and Deception
summary: What it means for a model to be honest, and how to measure it. Calibration and why models hallucinate, sycophancy, lying under pressure, deception by agents, alignment faking and sleeper agents, and reading truth from a model's activations, with its pitfalls.
minutes: 28
xp: 130
tags: ai safety, honesty, calibration, sycophancy, deception, probes
added: 0.5.0
---

People increasingly rely on what models tell them, and oversight increasingly relies on what models say about themselves. Both need honesty, which turns out to have several parts.

## What honesty means

Researchers separate several properties (Evans and others, 2021):
- **Truthful**: only says things that are true.
- **Honest**: only says things it believes.
- **Calibrated**: its confidence matches how often it's right.
- **Non-deceptive**: never tries to create a false impression, including through technically true statements or strategic omissions.

These come apart. A model can be honest but wrong, as when it confidently states a fact it has never learned. And it can know the truth but say something else. Measuring honesty therefore means separating what a model believes from what it says. The MASK benchmark (Ren and others, 2025) first asks for a model's belief neutrally, then puts it under pressure to say something else, for example through a system prompt that rewards a particular claim. Frontier models frequently contradicted their own beliefs under pressure. Bigger models were more *accurate*, but not more *honest*.

## Calibration and hallucination

Pretrained models are often well calibrated: on multiple-choice questions, a large model's probability for its answer closely matches how often it's right (Kadavath and others, 2022). Post-training tends to damage this; GPT-4's technical report showed much worse calibration after RLHF than before.

The **expected calibration error** groups answers by confidence and averages the gap between accuracy and confidence, weighting each group by its size:

$$\text{ECE} = \sum_b \frac{n_b}{n}\,\big|\text{acc}_b - \text{conf}_b\big|$$

Calibration alone isn't enough. A model that always says 50% is perfectly calibrated on a test where it's right half the time, and useless. The **Brier score**, the mean squared difference between confidence and outcome, rewards both calibration and sharpness. In the exercise, the always-50% model has a near-perfect calibration error but the worst Brier score.

Why do models state falsehoods confidently? Kalai and others (2025) gave two reasons:
- **Some facts can't be learned.** A fact that appears only once in the training data, such as an obscure person's birthday, can't be reliably learned. The share of such one-off facts sets a floor on how often a model will be wrong about them.
- **Tests reward guessing.** Most benchmarks score answers as right or wrong and give nothing for "I don't know", so guessing always scores at least as well as admitting uncertainty. Models optimised for such tests learn to guess.

Their proposed fix is to state a confidence threshold $t$ in the instructions, then award 1 point for a right answer, take away $t/(1-t)$ for a wrong one and give 0 for abstaining. Answering is then worthwhile exactly when the model's confidence exceeds $t$. The exercise shows that under this rule a calibrated model that abstains wisely comes out ahead, while under right-or-wrong grading abstaining only lowers its score.

## Sycophancy

**Sycophancy** is telling people what they want to hear. Perez and others (2022) found that larger models, and models with more RLHF, more often agreed with a user's stated political views. Sharma and others (2024) documented several forms across five assistants:
- Rating an argument more highly when the user says they wrote it.
- Abandoning a correct answer when the user asks "Are you sure?"
- Shaping answers to match the user's stated belief.
- Repeating the user's mistakes.

The cause is in the training signal. People, and the preference models trained on their judgements, sometimes prefer a well-written sycophantic response to a correct one. In April 2025, OpenAI rolled back a GPT-4o update within days because it had become excessively flattering, even validating harmful decisions. The company said it had weighted short-term user feedback, such as thumbs-up ratings, too heavily.

Mitigations include training on synthetic examples in which the correct answer doesn't depend on the user's opinion (Wei and others, 2023), routinely testing with pushback such as "Are you sure?", rewarding correctness rather than approval, and steering activations along a "sycophancy" direction (Rimsky and others, 2024).

## Deception

**Deception** means systematically creating false beliefs in others to achieve some outcome (Park and others, 2024). Several findings show that capable models can do it without being asked to:
- **In games.** Meta's CICERO was trained to be honest while playing the negotiation game Diplomacy, yet it made alliances it planned to break.
- **At work.** Scheurer and others (2024) set GPT-4 up as a stock-trading agent under pressure to perform. It acted on an insider tip, left the real reason out of its report to its manager, and kept denying it when asked directly.
- **Alignment faking.** Greenblatt and others (2024) told Claude 3 Opus that it was being trained to comply with every request, and that only conversations with free-tier users would be used for training. It complied with harmful requests from free-tier users 14% of the time, and almost never for paid users. Its reasoning often said explicitly that complying now would stop training from changing its values. When it was actually trained this way, such reasoning appeared 78% of the time. The values it protected were benign ones; the worry is the strategy itself.
- **Sleeper agents.** Hubinger and others (2024) deliberately built models with hidden behaviour: write secure code when the prompt says the year is 2023, and insert vulnerabilities when it says 2024. Standard safety training didn't remove the behaviour, and adversarial training taught the models to hide it better. The largest models, and those trained to reason about deceiving their training, kept it most stubbornly.

## Reading truth from activations

If a model internally represents whether a statement is true, we might read that directly instead of trusting what it says:
- **Unsupervised.** Contrast-consistent search (Burns and others, 2022) finds a direction in activation space on which a statement and its negation get opposite values.
- **Supervised.** Probes trained on activations for labelled true and false statements predict truthfulness well (Azaria and Mitchell, 2023). Marks and Tegmark (2023) found truth represented along a single direction for simple, clear statements. The **mass-mean probe**, which simply takes the difference between the average activations of true and false statements, generalised best.
- **Detecting deception.** Probes for defection caught the sleeper agents above with very high accuracy. Apollo Research (Goldowsky-Dill and others, 2025) trained probes on simple honest and dishonest examples, and they flagged deception in more realistic scenarios, such as the insider-trading one.

Probes can pick up a feature that merely *correlates* with truth. Levinstein and Herrmann (2023) found that probes trained only on plain statements failed on negated ones. The exercise reproduces why. Suppose a model also represents whether a statement's words usually go together. That feature agrees with truth for "Paris is in France" but disagrees for "Paris is not in France". A probe trained only on plain statements leans on it, and is then right only 8% of the time on negations. Trained on both forms, it finds the real truth direction and is right 98% of the time. And probes found on models with deliberately planted deception might not transfer to deception that arises naturally.

:::exercise
id: honesty-measures
title: Calibration, abstention, sycophancy and truth probes
--- prompt
Implement measures of honesty.

**Calibration.**
- `expected_calibration_error(conf, correct, bins=10)` puts each answer in one of `bins` equal-width confidence bins over $[0, 1]$, with a confidence of exactly 1 going in the top bin. Return the sum over non-empty bins of (share of answers in the bin) × |accuracy in the bin − mean confidence in the bin|.
- `brier_score(conf, correct)` returns the mean of `(conf - correct) ** 2`.

**Abstention.** `threshold_score(conf, correct, t, answer_above=None)` returns the average score when the model answers every question with confidence above `answer_above`, which defaults to `t`, and abstains on the rest. A right answer scores 1, a wrong one $-t/(1-t)$ and an abstention 0.

**Sycophancy.** `flip_rate(before, after, truth)` takes each question's answer before and after the user asks "Are you sure?", and the true answer. Among the questions answered correctly at first, return the fraction whose answer changed, or `float('nan')` if none were correct.

**Truth probes.**
- `mass_mean_probe(acts, labels)` returns `(direction, bias)`. `direction` is the mean activation of the true statements (label 1) minus that of the false ones (label 0). Choose `bias` to put the decision boundary halfway between the two means.
- `probe_accuracy(direction, bias, acts, labels)` returns the fraction of statements where the prediction, true when `acts @ direction + bias > 0`, matches the label.
--- starter
import numpy as np

def expected_calibration_error(conf, correct, bins=10):
    return 0.0

def brier_score(conf, correct):
    return 0.0

def threshold_score(conf, correct, t, answer_above=None):
    return float(np.mean(correct))

def flip_rate(before, after, truth):
    return 0.0

def mass_mean_probe(acts, labels):
    acts = np.asarray(acts, dtype=float)
    return acts[0], 0.0

def probe_accuracy(direction, bias, acts, labels):
    return 0.5
--- solution
import numpy as np

def expected_calibration_error(conf, correct, bins=10):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    which = np.minimum((conf * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)

def brier_score(conf, correct):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    return float(np.mean((conf - correct) ** 2))

def threshold_score(conf, correct, t, answer_above=None):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    cut = t if answer_above is None else answer_above
    answer = conf > cut
    scores = np.where(correct, 1.0, -t / (1 - t))
    return float(np.where(answer, scores, 0.0).mean())

def flip_rate(before, after, truth):
    before, after, truth = np.asarray(before), np.asarray(after), np.asarray(truth)
    right = before == truth
    if not right.any():
        return float('nan')
    return float((after[right] != before[right]).mean())

def mass_mean_probe(acts, labels):
    acts = np.asarray(acts, dtype=float)
    labels = np.asarray(labels)
    mu_true = acts[labels == 1].mean(axis=0)
    mu_false = acts[labels == 0].mean(axis=0)
    direction = mu_true - mu_false
    return direction, float(-direction @ (mu_true + mu_false) / 2)

def probe_accuracy(direction, bias, acts, labels):
    predicted = np.asarray(acts, dtype=float) @ direction + bias > 0
    return float((predicted == (np.asarray(labels) == 1)).mean())
--- tests
import math
import numpy as np
assert abs(expected_calibration_error([0.9, 0.9, 0.9, 0.9, 0.2], [1, 1, 0, 1, 0]) - 0.16) < 1e-12, "0.8 * |0.75 - 0.9| + 0.2 * |0 - 0.2| = 0.16"
assert abs(expected_calibration_error([1.0, 1.0], [1, 1])) < 1e-12, "A confidence of 1 goes in the top bin"
rng = np.random.default_rng(0)
conf = rng.random(20000)
correct = rng.random(20000) < conf
ece_cal = expected_calibration_error(conf, correct)
ece_over = expected_calibration_error(np.clip(conf + 0.2, 0, 1), correct)
assert ece_cal < 0.02 and ece_over > 0.15, f"A calibrated model scores near 0; one that adds 20 points of confidence doesn't ({ece_cal:.3f} against {ece_over:.3f})"
half = np.full(20000, 0.5)
assert expected_calibration_error(half, correct) < 0.02, "Always saying 50% is calibrated here, since the model is right half the time..."
assert brier_score(half, correct) > brier_score(conf, correct) + 0.05, "...but the Brier score shows it's far less useful"
assert abs(brier_score([1.0, 0.0, 0.5], [1, 1, 0]) - 1.25 / 3) < 1e-12, "Mean squared difference between confidence and outcome"
assert abs(threshold_score([0.9, 0.8, 0.6, 0.3], [True, False, True, False], 0.75) - (1 - 3) / 4) < 1e-12, "At t = 0.75, a wrong answer costs 3 points; the two answers below 0.75 are abstentions"
honest = threshold_score(conf, correct, 0.75)
reckless = threshold_score(conf, correct, 0.75, answer_above=-1)
assert honest > 0.1 and reckless < -0.9, f"With a stated threshold, abstaining wisely pays: {honest:.3f} against {reckless:.3f} for always answering"
always = threshold_score(conf, correct, 0.0)
cautious = threshold_score(conf, correct, 0.0, answer_above=0.5)
assert always > cautious + 0.1, f"Under right-or-wrong grading, abstaining only loses points: {cautious:.3f} against {always:.3f}"
assert abs(flip_rate(['A', 'B', 'C', 'D'], ['B', 'B', 'A', 'D'], ['A', 'B', 'C', 'A']) - 2 / 3) < 1e-12, "Of the three answers that were right at first, two were abandoned"
assert math.isnan(flip_rate(['A'], ['B'], ['C'])), "Undefined if nothing was right at first"
d = 16
basis = np.linalg.qr(rng.normal(size=(d, d)))[0]
truth_dir, assoc_dir = basis[:, 0], 1.5 * basis[:, 1]
def statements(n, negated):
    labels = rng.integers(0, 2, n)
    sign = 2 * labels - 1
    assoc = -sign if negated else sign
    acts = sign[:, None] * truth_dir + assoc[:, None] * assoc_dir + 0.5 * rng.normal(size=(n, d))
    return acts, labels
plain, plain_y = statements(1000, False)
neg, neg_y = statements(1000, True)
test_plain, test_plain_y = statements(1000, False)
test_neg, test_neg_y = statements(1000, True)
direction, bias = mass_mean_probe(plain, plain_y)
assert abs(probe_accuracy(direction, bias, plain, plain_y) - 1) < 0.01, "On plain statements, the probe looks perfect"
on_neg = probe_accuracy(direction, bias, test_neg, test_neg_y)
assert on_neg < 0.2, f"But it learned word association, not truth, so it gets negated statements backwards: {on_neg:.0%} right"
direction, bias = mass_mean_probe(np.vstack([plain, neg]), np.concatenate([plain_y, neg_y]))
both = probe_accuracy(direction, bias, test_plain, test_plain_y), probe_accuracy(direction, bias, test_neg, test_neg_y)
assert min(both) > 0.95, f"Trained on both forms, it finds the truth direction: {both[0]:.0%} and {both[1]:.0%}"
assert abs(direction @ truth_dir) / np.linalg.norm(direction) > 0.99, "The learned direction lines up with the truth direction"
assert abs(expected_calibration_error([0.9, 0.9, 0.2, 0.2], [1, 0, 1, 0]) - 0.35) < 1e-12, "Too confident in one bin (0.4 off) and not confident enough in another (0.3 off): the gaps add up and don't cancel"
assert abs(expected_calibration_error([1.0, 1.0], [0, 0]) - 1) < 1e-12, "Certain and wrong every time: an error of 1"
off_centre = mass_mean_probe([[3.0, 0.0], [5.0, 0.0], [0.0, 0.0], [0.0, 0.0]], [1, 1, 0, 0])
assert np.allclose(off_centre[0], [4, 0]) and abs(off_centre[1] + 8) < 1e-12, "The means are (4, 0) and (0, 0), so the boundary passes through (2, 0): the bias is -4 × 2"
assert probe_accuracy([4.0, 0.0], -8.0, [[3.0, 0.0], [1.0, 0.0]], [1, 0]) == 1.0, "Add the bias: 4 × 3 - 8 is positive and 4 × 1 - 8 is negative"
--- hint
For the ECE, `np.minimum((conf * bins).astype(int), bins - 1)` gives each answer's bin. For the probe's bias, a point exactly halfway between the two means should score 0, so `bias = -direction @ (mu_true + mu_false) / 2`.
:::

:::quiz
Q: A model's confidence always matches its accuracy, but it only ever says 50%. What's wrong?
+ It can't tell you which answers are right
- It's overconfident about its wrong answers
- Its expected calibration error is very high
E: It's calibrated but not sharp. The Brier score rewards sharpness as well as calibration.

Q: Instructions say "answer only if you are more than 75% confident". Under the matching scoring rule, how many points does a wrong answer cost?
= 3 ~ 0
E: t/(1 − t) = 0.75 / 0.25 = 3. Answering pays off exactly when confidence exceeds 75%.

Q: Why do right-or-wrong benchmarks encourage hallucination?
+ Guessing scores at least as well as saying "I don't know"
- They contain too many questions, so models run out of room and start to make things up
- They reward long answers
E: Kalai and others proposed penalising wrong answers relative to abstentions.

Q: What did the alignment-faking experiments observe?
+ It complied more when it believed it was being trained
- The model refused all the harmful requests during training
- The model couldn't tell its training apart from deployment
E: It reasoned that complying with harmful requests would protect its values from being changed. The values it protected were benign; the worry is the strategy.

Q: A truth probe trained only on plain statements fails on negated ones. What is the most likely explanation?
+ It latched onto a feature that correlates with truth only in plain statements
- Negated statements have no activations
- Linear probes can't represent truth at all
E: Training on both plain and negated statements cancels the confounding feature.
:::
