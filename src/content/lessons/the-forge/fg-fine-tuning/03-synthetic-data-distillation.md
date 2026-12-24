---
id: synthetic-data-distillation
title: Synthetic Data and Distillation
summary: Use strong models to make training data, and to teach smaller models. Ways to generate data, verifying it, keeping it diverse, the risk of model collapse, and logit, sequence-level and on-policy distillation.
minutes: 24
xp: 90
tags: fine-tuning, synthetic data, distillation, knowledge distillation
added: 0.5.0
---

Good training data is scarce and expensive. Strong models can generate it, and much of the recent progress in post-training has run on synthetic data. Used carelessly, though, synthetic data quietly narrows a model's abilities. Used well, it lets a small, cheap model learn what a large one knows.

## Ways to generate data

- **From seeds**: start with a few hundred hand-written examples and ask a strong model for new, varied tasks in the same spirit, then for answers to them.
- **Personas and attributes**: vary the request systematically by user type, domain, difficulty, length and language ("a nurse on a night shift asking about…"). Explicit variation gives far more diversity than "generate another example".
- **Evolving difficulty**: rewrite seed tasks to be harder: add constraints, combine steps, introduce edge cases.
- **Back-generation**: start from real documents or code, and generate the questions they answer. The answer is then grounded in real text.
- **Simulation**: generate whole conversations between a simulated user and an assistant, or traces of an agent working in a sandbox.
- **Programmatic**: templates, solvers and code produce data with answers that are correct by construction, such as arithmetic, SQL over a known database, or unit conversions.

## Verify everything

A generator that's right 90% of the time produces a dataset that's 10% wrong. Filter before training:

- **Execute**: run the code, check the maths, run the SQL.
- **Rejection sampling**: generate several candidates per task and keep only those that pass the checks, or that a reward model or judge scores highest.
- **Rule checks**: format, length, banned content, consistency with the prompt's constraints.
- **Human spot checks** on a random sample, every time, to catch systematic errors no automatic check sees.

## Diversity and model collapse

Generated data tends to be samey: the same phrasings, the same structure, the most likely answers. Deduplicate aggressively, measure diversity (distinct n-grams, embedding spread, topic coverage), and steer generation with explicit attributes.

There's a deeper risk. Train models repeatedly on model-generated data, generation after generation, and the distribution narrows: rare cases and unusual styles fade first, and errors accumulate. This is called **model collapse**. The defence is to keep **real data** in the mix, verify synthetic data, and track performance on the long tail, not just the average.

## Distillation

**Distillation** trains a small *student* model to imitate a large *teacher*. There are three main kinds.

**Logit distillation.** The teacher's full probability distribution over the next token or class carries far more information than the single right answer. "Mostly *cat*, a bit of *lynx*, no *car*" teaches the student what's similar to what. Soften both distributions with a temperature $T > 1$: $p_t = \mathrm{softmax}(z_t / T)$ for the teacher and $p_s = \mathrm{softmax}(z_s / T)$ for the student, where $z_t$ and $z_s$ are their logits. Then minimise the KL divergence between them:

$$\mathcal{L}_{\text{KD}} = T^2 \, \mathrm{KL}(p_t \,\|\, p_s).$$

The $T^2$ factor keeps gradient sizes comparable as $T$ changes. It's usually combined with the ordinary loss on true labels: $\alpha\,\mathcal{L}_{\text{CE}} + (1 - \alpha)\,\mathcal{L}_{\text{KD}}$. It requires access to the teacher's logits, so it's mostly done with open models or models you own.

**Sequence-level distillation.** Generate full outputs with the teacher and fine-tune the student on them as ordinary training data. It only needs the teacher's text, so it works through an API, and it's how most "small model trained on a large model's outputs" recipes work, including training on a teacher's step-by-step reasoning.

**On-policy distillation.** The student generates its own outputs and the teacher scores or corrects them token by token. Because the student learns on the kind of text it actually produces, it fixes its own mistakes rather than only copying the teacher's best behaviour.

:::callout warning Check the terms
Many model providers' terms of service restrict using their outputs to train competing models. Check the licence and terms of every model whose outputs you train on, and record where each piece of synthetic data came from.
:::

:::exercise
id: ft-kd-loss
title: The knowledge-distillation loss
--- prompt
Write three functions for batches of logits (2-D NumPy arrays, one row per example):

- `softmax(z, T=1.0)`: the row-wise softmax of z / T, computed stably by subtracting each row's maximum first.
- `kd_loss(student, teacher, T)`: T² times the mean over rows of KL(p_teacher ‖ p_student), with both distributions softened by T.
- `combined_loss(student, teacher, labels, T, alpha)`: alpha times the mean cross-entropy of the student (at T = 1) against the integer `labels`, plus (1 − alpha) times `kd_loss`.
--- starter
import numpy as np

def softmax(z, T=1.0):
    e = np.exp(z / T)
    return e / e.sum(axis=1, keepdims=True)


def kd_loss(student, teacher, T):
    return float(np.mean((student - teacher) ** 2))


def combined_loss(student, teacher, labels, T, alpha):
    return kd_loss(student, teacher, T)
--- solution
import numpy as np

def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def kd_loss(student, teacher, T):
    p_t = softmax(teacher, T)
    log_p_t = np.log(p_t)
    log_p_s = np.log(softmax(student, T))
    kl = np.sum(p_t * (log_p_t - log_p_s), axis=1)
    return float(T ** 2 * kl.mean())


def combined_loss(student, teacher, labels, T, alpha):
    p = softmax(student)
    ce = -np.log(p[np.arange(len(labels)), labels]).mean()
    return float(alpha * ce + (1 - alpha) * kd_loss(student, teacher, T))
--- tests
import numpy as np
big = np.array([[1000.0, 999.0, 0.0]])
assert np.all(np.isfinite(softmax(big))), "Subtract each row's maximum before exponentiating"
assert np.allclose(softmax(np.array([[1.0, 2.0, 3.0]]), T=2).sum(), 1.0)
teacher = np.array([[4.0, 1.0, -2.0], [0.5, 3.0, 0.0]])
assert abs(kd_loss(teacher, teacher, 2.0)) < 1e-12, "The loss is zero when the student matches the teacher"
student = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
loss = kd_loss(student, teacher, 2.0)
pt = softmax(teacher, 2.0); ps = softmax(student, 2.0)
expected = 4.0 * np.mean(np.sum(pt * np.log(pt / ps), axis=1))
assert abs(loss - expected) < 1e-9, "Use T² × mean KL(teacher ‖ student) on softened distributions"
assert loss > 0, "KL divergence is positive when the distributions differ"
labels = np.array([0, 1])
ce = -np.mean(np.log(softmax(student)[[0, 1], [0, 1]]))
assert abs(combined_loss(student, teacher, labels, 2.0, 0.3) - (0.3 * ce + 0.7 * expected)) < 1e-9, "Mix cross-entropy (at T = 1) and the distillation loss"
assert np.allclose(softmax(np.array([[1.0, 2.0, 3.0]]), T=2), [[0.186324, 0.307196, 0.506480]], atol=1e-6), "Divide the logits by T, which flattens the distribution"
log_ratio = np.log(softmax(teacher, 3.0) / softmax(student, 3.0))
assert abs(kd_loss(student, teacher, 3.0) - 9.0 * np.mean(np.sum(softmax(teacher, 3.0) * log_ratio, axis=1))) < 1e-9, "At T = 3 the factor T² is 9"
--- hint
Stable softmax: divide by T, subtract `z.max(axis=1, keepdims=True)`, exponentiate and normalise. For the KL divergence, sum `p_t * (log p_t − log p_s)` across each row, take the mean over rows, and multiply by T².
:::

:::quiz
Q: Why distil with the teacher's full probability distribution rather than only its top answer?
+ It shows which wrong answers are nearly right
- It uses less memory than storing one label would
- It's required by the KL divergence, which needs two lists
- The top answer is often wrong, so it's best ignored
E: "Soft labels" encode similarity between classes or tokens that hard labels throw away.

Q: What is model collapse?
+ Training on generated data loses the rare cases
- A model crashing during training because its loss has become too small
- Two models merging into one
- A model forgetting its system prompt
E: The distribution narrows from one generation to the next. Keep real data in the mix and verify synthetic data to prevent it.

Q: You can only reach the teacher model through an API that returns text. Which kind of distillation can you use?
+ Sequence-level: fine-tune the student on the teacher's generated outputs
- Logit distillation
- Neither
- Only on-policy distillation with full logits
E: Logit distillation needs the teacher's probabilities; sequence-level distillation only needs its text.

Q: A generator that is correct 90% of the time produces 50,000 examples. About how many are wrong if you don't filter them?
= 5000
E: 10% of 50,000 is 5,000 wrong examples, all of which the model will learn from. Verify before training.
:::
