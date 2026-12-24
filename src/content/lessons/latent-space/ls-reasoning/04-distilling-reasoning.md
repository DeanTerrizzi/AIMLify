---
id: distilling-reasoning
title: Distilling Reasoning into Smaller Models
summary: Moving capability from big models into small ones. Soft targets and temperature; forward versus reverse KL; sequence-level and on-policy distillation; distilling reasoning traces, as DeepSeek did with R1; how much data, and from which teacher; shortening reasoning; and the limits and risks of imitation.
minutes: 26
xp: 120
tags: distillation, knowledge distillation, kl divergence, reasoning, small models
added: 0.5.0
---

Reasoning models are expensive to run: they are large, and each answer may take thousands of tokens of thinking. **Distillation** trains a small *student* model to imitate a large *teacher*. It has become the standard way to make small models that reason well, and it is one of the oldest ideas in deep learning.

## Soft targets

Hinton, Vinyals and Dean (2015) observed that a trained classifier knows more than its top answer. Its probabilities for the *wrong* classes reveal which mistakes are reasonable: a picture of a car might get a small probability of being a lorry and almost none of being a carrot. Training a student only on hard labels throws this information away.

They trained the student on the teacher's probabilities, softened with a **temperature** $T$: divide the logits by $T$ before the softmax. A higher $T$ flattens the distribution and brings out the small probabilities. The loss mixes this soft term with the ordinary cross-entropy on the true labels:

$$\mathcal{L} = \alpha T^2\,\mathrm{KL}(p_T\,\|\,q_T) + (1-\alpha)\,\mathrm{CE}$$

Here $p_T$ and $q_T$ are the teacher's and student's softened probabilities. The $T^2$ factor matters: the gradients of the soft term shrink like $1/T^2$, so without it, raising the temperature would quietly switch the soft targets off. The exercise checks this numerically. Distillation became a standard way to compress models: DistilBERT (2019) was 40% smaller and 60% faster than BERT, and kept 97% of its language-understanding performance.

## Which KL?

For a language model, the student's distribution over whole sequences is what matters, and the direction of the KL divergence changes the result.

**Forward KL**, $\mathrm{KL}(p\,\|\,q)$ with the teacher first, is what you minimise by training the student on the teacher's outputs or probabilities. It is *mode-covering*: the student is heavily penalised wherever the teacher puts probability and the student doesn't. A student too small to copy the teacher exactly therefore spreads itself out, and ends up putting probability *between* the teacher's modes, where the teacher puts almost none. In the exercise, fitting one Gaussian to a teacher with two peaks gives a broad Gaussian centred between them, with 37% of its probability in the gap, where the teacher has 2%. For text, the "gap" is output the teacher would never produce.

**Reverse KL**, $\mathrm{KL}(q\,\|\,p)$ with the student first, is *mode-seeking*: the student is penalised for putting probability where the teacher has little, so it covers one or a few modes well and ignores the rest. In the exercise, it fits one peak exactly. MiniLLM (Gu and others, 2024) trained students with reverse KL and found better long-form generation than with forward KL. Reverse KL needs samples from the *student*, which leads to on-policy methods.

There are two common ways to apply these ideas to language models:
- **Sequence-level distillation** (Kim and Rush, 2016) simply fine-tunes the student on text the teacher generated. It needs no access to the teacher's probabilities, works even when the two models use different tokenisers, and can be done through an API. Most reasoning distillation today works like this.
- **On-policy distillation** lets the student generate, then has the teacher score every token the student wrote, typically by a per-token reverse KL. Training only on the teacher's flawless text has a blind spot: the student never sees its own mistakes, so it never learns to recover from them. Learning from its own outputs fixes that, and the teacher's per-token feedback is a far richer signal than a single reward at the end (GKD; Agarwal and others, 2024). Qwen3's small models were trained this way, and the Qwen team reported better results than with RL for about a tenth of the GPU hours.

## Distilling reasoning traces

DeepSeek generated about 800,000 examples with R1, about three quarters of them reasoning, and fine-tuned Qwen2.5 and Llama models of 1.5 to 70 billion parameters on them. The 7B student scored 55.5% on the AIME 2024 maths competition, and the 32B student 72.6%, ahead of OpenAI's o1-mini. Running large-scale RL directly on the 32B base model reached only 47%. For small models, distillation was both cheaper and better. RL on top of distillation can add more: DeepScaleR (2025) took the 1.5B student from 28.8% to 43.1% on AIME 2024 with RL.

The data usually comes from **rejection sampling**: sample several reasoning traces per problem from the teacher, keep those whose final answers check out, and filter out unreadable, language-mixing or rambling ones. It's worth tracking which problems survive. Problems the teacher rarely solves contribute few traces, so the hardest material is under-represented unless you sample more for it.

How much data, and from which teacher?
- **Small, careful datasets can go a long way.** s1 used 1,000 examples, and LIMO (Ye and others, 2025) 817, both chosen for difficulty, diversity and quality, to get strong maths reasoning from a 32B model. The interpretation: a strong base model already has most of the knowledge, and needs examples of *how* to reason at length.
- **At scale, more data still helps, and the teacher matters.** OpenThoughts (Guha and others, 2025) built 1.2 million examples. They found that QwQ-32B made a better teacher than DeepSeek-R1, even though R1 scored higher on benchmarks. The best performer isn't always the best teacher.
- **Small students need digestible traces.** Li and others (2025) found that models of 3 billion parameters or fewer learned less well from very long reasoning by much larger teachers. Shorter chains, a smaller teacher or a mixture of long and short traces worked better.

## Shorter reasoning

Long traces cost time and money at every use. Kimi k1.5 (2025) described several "long-to-short" methods: keep only the *shortest* correct trace for each problem when building the training set, prefer short correct answers over long ones with DPO, add length penalties during RL, and even average the weights of a long-thinking and a short-thinking model. The exercise implements the first. The aim is to keep the accuracy and lose the rambling, though some tasks genuinely need long reasoning.

## The limits of imitation

A student usually ends up below its teacher, and imitating style is much easier than imitating capability. Gudibande and others (2023) fine-tuned open models on ChatGPT conversations. Human raters judged the imitators nearly as good, but targeted tests showed they had closed little of the real gap. They had copied the confident style without the knowledge underneath. Reasoning traces carry more substance, the actual steps, which helps explain why distilling reasoning works better.

Students can also inherit more than intended. In **subliminal learning** (Cloud and others, 2025), a teacher fine-tuned to love owls generated plain sequences of numbers, and a student fine-tuned on those numbers came to prefer owls too. This only happened when teacher and student started from the same base model, and filtering the data for meaning didn't stop it. So distilling from a model with hidden flaws can pass those flaws on.

Finally, check the licence. Some providers' terms forbid using their outputs to train competing models; DeepSeek released R1 under the MIT licence, which explicitly allows distillation.

:::exercise
id: reasoning-distillation
title: Distillation losses, divergences and trace selection
--- prompt
Implement the main pieces of distillation.

**Soft targets.**
- `soften(logits, T)` returns the softmax of `logits / T` along the last axis. Subtract the maximum first, for numerical stability.
- `distillation_loss(student_logits, teacher_logits, labels, T, alpha)` takes logit arrays of shape `(batch, classes)` and integer `labels`. Return $\alpha T^2\,\mathrm{KL}(p_T\,\|\,q_T) + (1-\alpha)\,\mathrm{CE}$, averaged over the batch. Here $p_T$ and $q_T$ are the teacher's and student's softened probabilities, and CE is the cross-entropy of the student's ordinary ($T = 1$) probabilities against the labels.

**Which KL?**
- `kl_divergence(p, q, dx)` returns $\sum p \log(p/q)\,dx$ for densities on an evenly spaced grid, counting terms where `p` is 0 as 0.
- `fit_gaussian(xs, p, mus, sigmas, reverse)` tries every pair of a mean from `mus` and a standard deviation from `sigmas`, and finds the Gaussian $q$ closest to the density `p` on the grid `xs`. It minimises $\mathrm{KL}(p\,\|\,q)$ if `reverse` is false and $\mathrm{KL}(q\,\|\,p)$ if it's true. Return `(mu, sigma)`. The starter provides `gaussian(xs, mu, sigma)`.

**Choosing traces.** `correct` and `lengths` are arrays of shape `(problems, samples)`, saying whether each sampled trace reached the right answer and how many tokens it used.
- `rejection_sample(correct, max_keep)` returns `(solved_share, kept)`: the fraction of problems with at least one correct trace, and the total number of correct traces kept if at most `max_keep` are kept per problem.
- `shortest_correct(lengths, correct)` returns a list giving the length of each problem's shortest correct trace, or `None` if it has none.
--- starter
import numpy as np

def gaussian(xs, mu, sigma):
    return np.exp(-0.5 * ((xs - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

def soften(logits, T):
    z = np.exp(np.asarray(logits, dtype=float))
    return z / z.sum(axis=-1, keepdims=True)

def distillation_loss(student_logits, teacher_logits, labels, T, alpha):
    return 0.0

def kl_divergence(p, q, dx):
    return 0.0

def fit_gaussian(xs, p, mus, sigmas, reverse):
    return float(mus[0]), float(sigmas[0])

def rejection_sample(correct, max_keep):
    return 0.0, 0

def shortest_correct(lengths, correct):
    return [None for _ in lengths]
--- solution
import numpy as np

def gaussian(xs, mu, sigma):
    return np.exp(-0.5 * ((xs - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

def soften(logits, T):
    z = np.asarray(logits, dtype=float) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def distillation_loss(student_logits, teacher_logits, labels, T, alpha):
    p = soften(teacher_logits, T)
    q = soften(student_logits, T)
    soft = (p * (np.log(p) - np.log(q))).sum(axis=-1).mean()
    q1 = soften(student_logits, 1.0)
    hard = -np.log(q1[np.arange(len(labels)), labels]).mean()
    return alpha * T ** 2 * soft + (1 - alpha) * hard

def kl_divergence(p, q, dx):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])) * dx)

def fit_gaussian(xs, p, mus, sigmas, reverse):
    dx = xs[1] - xs[0]
    best = None
    for mu in mus:
        for sigma in sigmas:
            q = gaussian(xs, mu, sigma)
            d = kl_divergence(q, p, dx) if reverse else kl_divergence(p, q, dx)
            if best is None or d < best[2]:
                best = (float(mu), float(sigma), d)
    return best[0], best[1]

def rejection_sample(correct, max_keep):
    counts = np.asarray(correct, dtype=bool).sum(axis=1)
    return float((counts > 0).mean()), int(np.minimum(counts, max_keep).sum())

def shortest_correct(lengths, correct):
    out = []
    for row, ok in zip(np.asarray(lengths), np.asarray(correct, dtype=bool)):
        out.append(int(row[ok].min()) if ok.any() else None)
    return out
--- tests
import numpy as np
assert np.allclose(soften([1000.0, 1000.0], 1.0), [0.5, 0.5]), "Subtract the maximum before exponentiating, or large logits overflow"
assert np.allclose(soften([0.0, np.log(4.0)], 2.0), [1 / 3, 2 / 3]), "Dividing by T = 2 turns odds of 4 to 1 into 2 to 1"
rng = np.random.default_rng(0)
s = rng.normal(size=(4, 5))
t = 2 * rng.normal(size=(4, 5))
y = np.array([0, 3, 1, 4])
ce = -np.log(soften(s, 1.0)[np.arange(4), y]).mean()
assert abs(distillation_loss(s, t, y, 3.0, 0.0) - ce) < 1e-12, "With alpha = 0, only the cross-entropy with the labels remains"
assert abs(distillation_loss(t, t, y, 3.0, 1.0)) < 1e-12, "A student that matches the teacher has no soft loss"
p3, q3 = soften(t, 3.0), soften(s, 3.0)
kl3 = (p3 * np.log(p3 / q3)).sum(axis=1).mean()
assert abs(distillation_loss(s, t, y, 3.0, 0.5) - (0.5 * 9 * kl3 + 0.5 * ce)) < 1e-12, "Combine alpha * T^2 * KL(teacher || student) with (1 - alpha) * cross-entropy"
def grad_norm(T):
    g = np.zeros_like(s)
    for i in range(4):
        for j in range(5):
            up, down = s.copy(), s.copy()
            up[i, j] += 1e-5
            down[i, j] -= 1e-5
            g[i, j] = (distillation_loss(up, t, y, T, 1.0) - distillation_loss(down, t, y, T, 1.0)) / 2e-5
    return np.linalg.norm(g)
assert abs(grad_norm(20.0) / grad_norm(5.0) - 1) < 0.1, "Thanks to the T^2 factor, the soft-target gradients stay about the same size as T changes"
xs = np.linspace(-6, 6, 1201)
dx = xs[1] - xs[0]
assert abs(kl_divergence(gaussian(xs, 0, 1), gaussian(xs, 1, 1), dx) - 0.5) < 1e-6, "The KL divergence between unit Gaussians one apart is 1/2"
assert abs(kl_divergence(np.array([0.5, 0.0, 0.5]), np.array([0.25, 0.5, 0.25]), 1.0) - np.log(2)) < 1e-12, "Terms where p is 0 contribute nothing"
teacher = 0.5 * gaussian(xs, -2, 0.5) + 0.5 * gaussian(xs, 2, 0.5)
mus, sigmas = np.linspace(-3, 3, 61), np.linspace(0.2, 3, 57)
mu_f, sigma_f = fit_gaussian(xs, teacher, mus, sigmas, False)
mu_r, sigma_r = fit_gaussian(xs, teacher, mus, sigmas, True)
assert abs(mu_f) < 0.05 and abs(sigma_f - np.sqrt(4.25)) < 0.06, f"Forward KL covers both peaks: a mean between them and a standard deviation of about 2.06. Got ({mu_f:.2f}, {sigma_f:.2f})"
assert abs(abs(mu_r) - 2) < 0.05 and abs(sigma_r - 0.5) < 0.06, f"Reverse KL picks one peak and fits it tightly. Got ({mu_r:.2f}, {sigma_r:.2f})"
correct = np.array([[1, 0, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]], dtype=bool)
lengths = np.array([[900, 400, 700, 300], [100, 200, 300, 400], [500, 800, 600, 50]])
solved, kept = rejection_sample(correct, 2)
assert abs(solved - 2 / 3) < 1e-12 and kept == 3, "Two of the three problems have a correct trace, and at most 2 + 0 + 1 traces are kept"
assert shortest_correct(lengths, correct) == [300, None, 800], "Pick the shortest trace that got the right answer: the 50-token trace on the last problem was wrong"
assert np.allclose(soften([[0.0, np.log(4.0)], [np.log(9.0), 0.0]], 2.0), [[1 / 3, 2 / 3], [3 / 4, 1 / 4]]), "Each row is its own distribution"
--- hint
In `distillation_loss`, compute `p = soften(teacher_logits, T)` and `q = soften(student_logits, T)`, then `(p * (np.log(p) - np.log(q))).sum(axis=-1).mean()`. For the cross-entropy, pick each row's label probability with `q1[np.arange(len(labels)), labels]`. In `kl_divergence`, use a mask such as `p > 0` before taking logs.
:::

:::quiz
Q: Why is the soft-target term multiplied by T²?
+ Its gradients shrink like 1/T², so the factor keeps them comparable as the temperature changes
- It makes the student's probabilities sharper
- It converts the KL divergence into a cross-entropy
E: Without it, a high temperature would make the soft targets almost irrelevant to training.

Q: A small student is fitted to a teacher with two peaks by minimising forward KL, KL(teacher ‖ student). What does it do?
+ Spreads over both peaks and the gap between them
- Fits one peak exactly and ignores the other, since that's the easier of the two
- Matches the teacher exactly
E: Forward KL is mode-covering. Reverse KL is mode-seeking.

Q: What problem does on-policy distillation fix?
+ A student trained only on the teacher's text never learns to recover from its own mistakes
- The teacher's outputs are too short
- Sequence-level distillation needs the teacher's logits
E: The student generates, and the teacher grades each token of what the student actually wrote.

Q: A teacher solves a problem 10% of the time. If you sample 8 traces, what is the chance that at least one is correct and can be kept?
= 0.570 ~ 0.01
E: 1 − 0.9⁸ ≈ 0.57. Hard problems yield few traces unless you sample more for them.

Q: What did the subliminal learning experiments show?
+ A trait can pass through data that seems unrelated
- Distillation always removes the teacher's flaws from it
- Students can't learn anything from sequences of numbers
E: Filtering the data for meaning didn't stop the transfer, which happened when the student and the teacher shared a base model.
:::
