---
id: evaluating-base-models
title: Evaluating Base Models
summary: How to measure a pretrained model before it can follow instructions. Perplexity and bits per byte; scoring multiple-choice questions by likelihood, and why the normalisation changes the answer; generative evaluations; error bars, paired comparisons and clustered questions; why some abilities seem to emerge suddenly; and predicting benchmark scores from loss.
minutes: 26
xp: 120
tags: evaluation, perplexity, benchmarks, statistics, emergence, llm
added: 0.5.0
---

A base model straight out of pretraining doesn't follow instructions. Ask it a question and it may continue with three more questions. Yet teams must compare checkpoints, data mixes and architectures long before post-training. The benchmarks lesson covered contamination and leaderboards, and the AI engineering module covered evaluating applications. This lesson is about the measurements made during pretraining itself.

## Perplexity and bits per byte

The most direct measure is how well the model predicts held-out text. With $N$ tokens:

$$\text{PPL} = \exp\Big(-\frac{1}{N}\sum_t \ln p(x_t \mid x_{<t})\Big)$$

Perplexity depends on the tokeniser, though. A tokeniser that packs text into fewer, longer tokens makes each one harder to predict, even when the model is no worse at predicting the text itself. To compare models with different tokenisers, divide the *total* information by the size of the text instead:

$$\text{BPB} = \frac{-\sum_t \log_2 p(x_t \mid x_{<t})}{\text{number of bytes}}$$

For example, take a 400-byte text. Model A splits it into 100 tokens at 2.0 nats each, a perplexity of 7.4. Model B splits it into 80 tokens at 2.4 nats each, a perplexity of 11.0. Yet B needs 192 nats in total against A's 200, so B is the better model: 0.69 bits per byte against 0.72.

Held-out loss tracks training progress smoothly, but it only roughly predicts downstream ability. Loss on particular domains, such as code, maths or each language, says more than one overall number.

## Scoring multiple choice by likelihood

A base model can't reliably answer "B". Instead, the usual method scores each candidate answer by the probability that the model continues the question with it, and picks the most probable. How to combine the per-token probabilities matters:
- **Sum of log-probabilities.** This favours short answers, because each extra token can only lower the total.
- **Per token or per character.** Dividing by length removes that bias. EleutherAI's evaluation harness calls its per-character version `acc_norm`.
- **Relative to the answer's own prior.** Subtract the log-probability of the answer after a neutral prompt such as "Answer:", which measures how much the *question* raised its probability. Some answers are just common phrases, and a fluent wrong answer can beat a correct but unusual one. GPT-3 used this for a few benchmarks.

These choices can pick different answers for the same question, and they move benchmark scores by several points. Reported numbers are only comparable when they use the same method.

**Cloze or lettered choices.** In the *cloze* format, the answers' text is scored as above. In the *multiple-choice* format, the lettered options appear in the prompt and only the letters "A" to "D" are scored. Small models score near chance on the lettered format until they learn how it works, while the cloze format shows their knowledge earlier. AI2's OLMES standard therefore scores every model in both formats and reports the better result. The number of few-shot examples and their formatting matter too.

## Generative evaluations

Maths and code are evaluated by generating an answer and checking it:
- **Exact match**, after extracting the final answer, as for GSM8K. Extraction is fragile, because a correct answer in an unexpected format counts as wrong.
- **Execution**: run unit tests on generated code, and report pass@k (see the reasoning RL lesson).
- **Majority voting** (maj@k): sample $k$ answers and take the most common one.

## Error bars

A benchmark is a sample of questions, so its score has sampling error. For accuracy $p$ on $n$ independent questions:

$$\text{SE} = \sqrt{\frac{p(1-p)}{n}}$$

On MMLU's 14,042 questions at 70%, that's 0.4 percentage points. On a 100-question benchmark it's 4.6 points, so a 3-point gap means little. Two refinements, set out by Evan Miller in 2024, make comparisons sharper or more honest:
- **Pair the comparison.** Two models answer the *same* questions, and most questions are easy or hard for both. Compute each question's difference $d_i$ in correctness and the standard error of their mean. In the exercise's example this halves the error bar compared with treating the scores as independent.
- **Cluster the questions.** Some benchmarks ask several questions about each passage. Those questions aren't independent, and treating them as if they were understates the error. The clustered standard error sums the deviations within each cluster first:

$$\text{SE}_{\text{cl}} = \frac{1}{n}\sqrt{\sum_{c}\Big(\sum_{i \in c}(x_i - \bar x)\Big)^2}$$

Training adds its own noise: the same recipe with a different random seed gives a slightly different model. For decisions made at small scale, prefer benchmarks whose differences between recipes are large compared with the differences between seeds.

## Emergence, or a sharp metric?

Some abilities seem to switch on suddenly at a certain scale. Schaeffer and colleagues (2023) pointed out that many such jumps come from the metric. Suppose a model's chance of getting each token of a 10-token answer right rises smoothly from 0.5 to 0.9. Exact match on the whole answer requires all 10, so it rises from $0.5^{10} \approx 0.1\%$ to $0.9^{10} \approx 35\%$. On a plot against model size, that looks like an ability appearing from nowhere. Measured with a continuous metric, such as the log-probability of the correct answer, progress is usually smooth. Not every jump disappears this way, but it is the first thing to check.

Smooth metrics also make benchmark scores **predictable**. Meta forecast Llama 3 405B's score on the ARC Challenge reasoning benchmark before training it, in two steps:
1. **Loss from compute.** It fitted how small models' loss on the correct answers fell with training compute.
2. **Accuracy from loss.** It fitted an S-shaped curve mapping that loss to accuracy.

The forecast was close to the final model's actual score.

:::exercise
id: base-model-eval
title: Measure a base model honestly
--- prompt
Implement these in Python with NumPy.

- `bits_per_byte(token_nats, n_bytes)` and `perplexity(token_nats)`: `token_nats` holds each token's negative log-probability in nats.
- `pick_choice(logprobs, texts, method="sum", unconditional=None)`: `logprobs[i]` holds the per-token log-probabilities of answer `i`, and `texts[i]` is its text. Return the index of the best answer when scoring by `"sum"`, `"token"` (sum divided by the number of tokens), `"char"` (sum divided by the number of characters) or `"pmi"` (sum minus the sum of `unconditional[i]`).
- `accuracy_se(p, n)`.
- `paired_se(a, b)`: `a` and `b` hold two models' correctness (0 or 1) on the same questions. Return the standard error of the mean difference, using the sample standard deviation (`ddof=1`).
- `clustered_se(correct, clusters)`: the clustered standard error of the mean, from the formula in the lesson.
- `exact_match(token_accuracy, length)`: the chance of getting every token of an answer right.
--- starter
import math

import numpy as np


def bits_per_byte(token_nats, n_bytes):
    return float(np.mean(token_nats)) / math.log(2)


def perplexity(token_nats):
    return float(np.mean(token_nats))


def pick_choice(logprobs, texts, method="sum", unconditional=None):
    return int(np.argmax([np.sum(lp) for lp in logprobs]))


def accuracy_se(p, n):
    return p / n


def paired_se(a, b):
    return math.sqrt(np.mean(a) * (1 - np.mean(a)) / len(a) + np.mean(b) * (1 - np.mean(b)) / len(b))


def clustered_se(correct, clusters):
    return float(np.std(correct) / math.sqrt(len(correct)))


def exact_match(token_accuracy, length):
    return token_accuracy
--- solution
import math

import numpy as np


def bits_per_byte(token_nats, n_bytes):
    return float(np.sum(token_nats)) / math.log(2) / n_bytes


def perplexity(token_nats):
    return math.exp(float(np.mean(token_nats)))


def pick_choice(logprobs, texts, method="sum", unconditional=None):
    sums = np.array([np.sum(lp) for lp in logprobs], dtype=float)
    if method == "sum":
        scores = sums
    elif method == "token":
        scores = sums / np.array([len(lp) for lp in logprobs])
    elif method == "char":
        scores = sums / np.array([len(t) for t in texts])
    else:
        scores = sums - np.array([np.sum(u) for u in unconditional], dtype=float)
    return int(np.argmax(scores))


def accuracy_se(p, n):
    return math.sqrt(p * (1 - p) / n)


def paired_se(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.std(d, ddof=1) / math.sqrt(len(d)))


def clustered_se(correct, clusters):
    x = np.asarray(correct, dtype=float)
    clusters = np.asarray(clusters)
    dev = x - x.mean()
    total = sum(dev[clusters == c].sum() ** 2 for c in np.unique(clusters))
    return math.sqrt(total) / len(x)


def exact_match(token_accuracy, length):
    return token_accuracy ** length
--- tests
import math

import numpy as np

a_bpb, b_bpb = bits_per_byte([2.0] * 100, 400), bits_per_byte([2.4] * 80, 400)
assert abs(a_bpb - 0.72135) < 1e-5 and abs(b_bpb - 0.69249) < 1e-5, f"Total nats, converted to bits, per byte. Got {a_bpb:.5f} and {b_bpb:.5f}"
assert abs(perplexity([2.0] * 100) - math.e ** 2) < 1e-9 and perplexity([2.4] * 80) > perplexity([2.0] * 100), "B has the higher perplexity but the lower bits per byte"

logprobs = [[-1.0], [-1.5, -0.2, -0.1, -0.3], [-2.5]]
texts = [" Paris", " the city of Paris", " Rome"]
unconditional = [[-4.0], [-8.0], [-9.0]]
picks = [pick_choice(logprobs, texts, m, unconditional) for m in ("sum", "token", "char", "pmi")]
assert picks == [0, 1, 1, 2], f"Each normalisation can pick a different answer. Got {picks}"

assert abs(accuracy_se(0.7, 14042) - 0.0038672) < 1e-6 and abs(accuracy_se(0.7, 100) - 0.0458258) < 1e-6

a = np.array([1] * 80 + [0] * 20)
b = a.copy()
b[:5] = 0
b[80:82] = 1
assert abs(paired_se(a, b) - 0.0264193) < 1e-6, f"Got {paired_se(a, b):.7f}"
unpaired = math.sqrt(0.8 * 0.2 / 100 + 0.77 * 0.23 / 100)
assert paired_se(a, b) < unpaired / 2, "Pairing removes the variation shared by both models"

x = [1, 1, 1, 1, 0, 0, 0, 0]
assert abs(clustered_se(x, [0, 0, 1, 1, 2, 2, 3, 3]) - 0.25) < 1e-12, "Answers that move together within a cluster widen the error bar"
assert abs(clustered_se(x, range(8)) - np.std(x) / math.sqrt(8)) < 1e-12, "With one question per cluster, it matches the ordinary standard error"

assert abs(exact_match(0.5, 10) - 0.0009765625) < 1e-12 and abs(exact_match(0.9, 10) - 0.3486784401) < 1e-9
assert abs(perplexity([1.0, 1.0, 4.0]) - math.e ** 2) < 1e-9, "Perplexity is the exponential of the average"
assert pick_choice([[-3.0], [-3.0]], ["a", "b"], "pmi", [[-1.0, -1.0, -4.0], [-5.0]]) == 0, "Subtract the sum of the unconditional log-probabilities: -6 and -5 here"
--- hint
Bits per byte is the sum of the nats divided by `ln 2` and by the number of bytes; perplexity is `exp` of the mean. For `pick_choice`, build an array of scores and return `argmax`. For the paired error, take the differences `a - b`, then `np.std(d, ddof=1) / sqrt(n)`. For the clustered error, sum the deviations from the overall mean within each cluster, square those sums, add them up, take the square root and divide by `n`.
:::

:::quiz
Q: A model needs 200 nats in total to encode a 400-byte text. How many bits per byte is that?
= 0.72 ~ 0.01
E: 200 / ln 2 ≈ 288.5 bits, divided by 400 bytes.

Q: A benchmark has 100 independent questions and a model scores 70%. What is the standard error, in percentage points?
= 4.6 ~ 0.1
E: √(0.7 × 0.3 / 100) ≈ 0.046. A 3-point difference between two models is well within the noise.

Q: Why does a paired comparison give a smaller error bar than comparing two independent scores?
+ Both models find the same questions easy or hard
- Pairing doubles the number of questions that each one answers
- Paired tests ignore the questions both models get right
- The paired formula uses a smaller constant
E: Differences on the same question cancel the shared difficulty, leaving only real disagreements.

Q: A model gets each token of a 10-token answer right with probability 0.9, independently. What percentage of answers are exactly right?
= 34.9 ~ 0.2
E: 0.9¹⁰ ≈ 0.349. Smooth gains per token look like a sudden jump in exact match.

Q: Why do small models often score near chance on lettered multiple-choice questions, even when they know the answer?
+ They haven't learned to match options to letters
- Lettered questions are always harder, for any model
- Small models can't read the letters A to D reliably
- The cloze format leaks the answer to larger models
E: Scoring the answer text itself, called the cloze format, shows their knowledge earlier. That's why the OLMES standard scores every model in both formats and reports the better result.

Q: Why does scoring answers by the plain sum of log-probabilities favour short answers?
+ Each extra token multiplies in a probability below 1, so longer answers get lower totals
- Short answers are always correct
- Tokenisers split short answers into more tokens
- The sum ignores the question
E: Dividing by the number of tokens or characters removes most of this bias.

Q: A benchmark asks five questions about each of 200 passages. What does treating the 1,000 answers as independent do?
+ It understates the error bar, as answers are correlated
- It overstates the error bar, because there are more answers than there are passages
- It makes no difference
- It changes the accuracy itself
E: Answers about the same passage tend to be right or wrong together. A clustered standard error accounts for the correlation within each passage.
:::
