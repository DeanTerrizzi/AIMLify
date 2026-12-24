---
id: training-recipes
title: Training Recipes for Large Models
summary: The settings behind a large pretraining run and the reasons for each. Adam's β₂ and what weight decay really does; warm-up, cosine, warmup–stable–decay and linear-to-zero schedules; the critical batch size and batch ramps; predicting hyperparameters from small runs; low precision; the stages of a modern run; and the optimisers challenging Adam.
minutes: 28
xp: 130
tags: pretraining, optimisation, adamw, learning rate schedule, batch size, llm
added: 0.5.0
---

Published training recipes for large language models look remarkably alike. That's no accident: each setting is a fix for a way that large runs fail, found at great expense. The optimisers lesson covered Adam, AdamW and the basic schedules. This lesson explains the recipe at scale.

## The recipe at a glance

| Setting | Typical value | Why |
|---|---|---|
| Optimiser | AdamW | Adaptive per-parameter steps, with decoupled weight decay |
| β₁, β₂ | 0.9, 0.95 | β₂ below the default 0.999 reacts faster to sudden large gradients |
| Weight decay | 0.1 | Keeps weights from growing; not applied to gains or embeddings |
| Gradient clipping | global norm 1.0 | Caps the damage from rare huge gradients |
| Peak learning rate | about 5 × 10⁻⁵ to 10⁻³ | Smaller for bigger models |
| Warm-up | a few thousand steps | Adam's early estimates are noisy and the model is fragile |
| Decay | cosine to 10%, or warmup–stable–decay | The loss drops most while the learning rate falls |
| Batch | millions of tokens per step, often ramped up | Bounded by the critical batch size |
| Precision | bf16 with fp32 master weights; FP8 at the frontier | Speed and memory |

Llama 3 405B, for example, used a peak learning rate of 8 × 10⁻⁵ with 8,000 warm-up steps, then cosine decay to 8 × 10⁻⁷ over 1.2 million steps. Its batch started at 4 million tokens and doubled twice during training, to 16 million.

## Adam at scale

**Why β₂ = 0.95.** Adam divides each step by $\sqrt{\hat v}$, a running average of squared gradients. With β₂ = 0.999 that average spans about 1,000 steps. If a parameter that has had small gradients suddenly gets a large one, for example the embedding of a rare token, the stale $\hat v$ is still small, and the step is huge. A shorter memory (β₂ = 0.95 spans about 20 steps) adapts quickly and avoids many loss spikes.

**Gradient clipping.** Before the update, compute the norm of the *whole* gradient across all parameters. If it exceeds a threshold $c$, scale every gradient by $c$ divided by that norm. The direction is preserved and only the length is capped. A run whose clipping fires constantly is telling you that the learning rate is too high or something is unstable.

**What decoupled weight decay does.** AdamW updates each weight as:

$$w \leftarrow w - \eta\Big(\frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda w\Big)$$

The decay term shrinks every weight by a factor of $(1 - \eta\lambda)$ per step. That makes the weights behave like a moving average of recent updates, with a memory of about $1/(\eta\lambda)$ steps: 33,000 steps for $\eta = 3 \times 10^{-4}$ and $\lambda = 0.1$. Wang and Aitchison (2024) argued that it is this timescale, relative to the length of training, that should be kept fixed when scaling up. Putting the decay into the gradient instead, as an L2 penalty, sends it through Adam's per-parameter scaling, which weakens it exactly where gradients are large.

## Learning-rate schedules

**Warm-up.** At the start, Adam's moment estimates rest on a handful of steps, and a randomly initialised network has large, unruly gradients. A linear warm-up over the first few thousand steps keeps early updates small.

**Cosine decay.** After warm-up, with progress $p$ running from 0 to 1, the learning rate follows half a cosine from the peak $\eta_{\max}$ down to a floor $\eta_{\min}$:

$$\eta = \eta_{\min} + \tfrac12(\eta_{\max} - \eta_{\min})\big(1 + \cos \pi p\big)$$

The DeepMind team behind Chinchilla found that the cycle must match the planned length of training. A cosine stretched over a longer run than you actually train leaves the model short of its best loss. That is awkward, because you must fix the length before starting.

**Warmup–stable–decay (WSD).** Hold the learning rate constant for most of training, then decay it, often linearly, over the last 10–20%. The loss falls steeply during the decay and ends up about where cosine would. The big advantage is flexibility. A decay can branch off any checkpoint of the stable phase, so one long run yields models trained for many different lengths, which is ideal for fitting scaling laws, and training can be extended without starting again. MiniCPM popularised WSD in 2024, and many open models now use it.

**How far to decay.** Most recipes stop at 10% of the peak, but a 2025 study found that decaying linearly all the way to zero did better, especially in long training runs. Either way, the final decay is where the model consolidates, which is why the best data is saved for it.

## Batch size

Bigger batches give less noisy gradients, so each step can make more progress, but only up to a point. McCandlish and colleagues (2018) measured a **critical batch size** $B_{\text{crit}}$. Below it, doubling the batch halves the number of steps needed; above it, extra examples are mostly wasted. To reach a given loss, the steps $S$ and examples $E$ needed at batch size $B$ are about:

$$S = S_{\min}\left(1 + \frac{B_{\text{crit}}}{B}\right)$$

$$E = E_{\min}\left(1 + \frac{B}{B_{\text{crit}}}\right)$$

At $B = B_{\text{crit}}$ you need twice the minimum steps and twice the minimum data, a sensible compromise between wall-clock time and compute. The critical batch grows as the loss falls, because a better model's gradients are noisier relative to their signal. That's why runs often **ramp** the batch size: GPT-3 grew its batch from 32,000 tokens to 3.2 million over its first few billion tokens.

## Setting hyperparameters without full-size sweeps

Nobody can tune a 400-billion-parameter run by trial and error. Two strategies help:
- **Fit scaling laws for the hyperparameters.** DeepSeek trained many small models at different compute budgets and fitted how the best settings change with compute $C$ in FLOPs, giving the formulas below, with $B$ in tokens.
- **Change the parameterisation.** With the *maximal update parameterisation* (μP), initialisations and per-layer learning rates are scaled with width so that the best hyperparameters stay the same as the model grows. You tune a small model and copy the settings over. The Backward Pass track derives it.

$$B_{\text{opt}} = 0.292\,C^{0.327}$$

$$\eta_{\text{opt}} = 0.312\,C^{-0.125}$$

At $10^{24}$ FLOPs these suggest batches of about 21 million tokens and a learning rate of about $3 \times 10^{-4}$. Such fits depend on the data and architecture they were made with, so treat them as a starting point.

## Precision

Most runs compute in bf16 and keep fp32 master weights and optimiser state. bf16 has the same exponent range as fp32, so unlike fp16 it rarely needs loss scaling. DeepSeek-V3 went further and trained most of its matrix multiplications in **FP8**. Because 8-bit formats have so little range, it gave each small tile of activations and each block of weights its own scale, and accumulated results in higher precision.

## The stages of a modern run

A frontier pretraining run is usually several runs in sequence:
1. **Main pretraining** on the full mixture, at a high, steady or slowly decaying learning rate.
2. **Annealing** (sometimes called *mid-training*): the learning rate decays while high-quality, maths, code and instruction-like data are upsampled.
3. **Context extension**: training on long documents with adjusted position encodings (the next lesson).
4. **Post-training**: instruction tuning and preference optimisation.

Llama 3 also averaged the weights of several checkpoints from its annealing phase to produce the final model, a cheap way to smooth out noise in the last steps.

## Beyond Adam

Adam has been the default for a decade, but challengers keep appearing:
- **Lion** keeps only momentum and steps by its sign.
- **Shampoo** and **SOAP** precondition each weight matrix with estimates of its curvature. A distributed version of Shampoo won the external-tuning track of the AlgoPerf optimiser benchmark in 2024.
- **Muon** orthogonalises each matrix's momentum update, making all of its singular values equal, with a few cheap Newton–Schulz iterations. Moonshot reported about twice the compute efficiency of AdamW and trained its trillion-parameter Kimi K2 with a variant.

Treat claimed speed-ups with care. Careful comparisons against well-tuned AdamW baselines have found the gains smaller than first reported, and shrinking as models grow. A new optimiser has to beat a baseline that was tuned as hard as it was.

:::exercise
id: train-recipe
title: The pieces of a training recipe
--- prompt
Implement these in Python with NumPy.

- `cosine_lr(step, peak, warmup, total, final_frac=0.1)`: during warm-up, `peak * step / warmup`. After it, cosine decay from `peak` to `final_frac * peak`, with progress `p = (step − warmup) / (total − warmup)`, capped at 1.
- `wsd_lr(step, peak, warmup, total, decay_frac=0.2)`: the same warm-up, then `peak` until step `total * (1 − decay_frac)`, then linear decay to 0 at `total` (and 0 after it).
- `clip_by_global_norm(grads, max_norm)`: `grads` is a list of arrays. Return the list scaled so that their combined norm is at most `max_norm`, together with the norm before clipping.
- `adamw_step(w, g, m, v, t, lr, beta1=0.9, beta2=0.95, eps=1e-8, wd=0.1)`: one AdamW update with bias correction (`t` counts from 1). Return `(w, m, v)`.
- `steps_and_examples(batch, s_min, e_min)`: the steps and examples needed at this batch size, with `B_crit = e_min / s_min`.
- `deepseek_hparams(compute)`: `(batch_tokens, learning_rate)` from DeepSeek's fits, using the coefficients 0.2920, 0.3271, 0.3118 and −0.1250.
- `ema_timescale(lr, wd)`: the memory of AdamW's weights, in steps.
--- starter
import math

import numpy as np


def cosine_lr(step, peak, warmup, total, final_frac=0.1):
    return peak * (1 - step / total)


def wsd_lr(step, peak, warmup, total, decay_frac=0.2):
    return peak


def clip_by_global_norm(grads, max_norm):
    return [np.clip(np.asarray(g, dtype=float), -max_norm, max_norm) for g in grads], 0.0


def adamw_step(w, g, m, v, t, lr, beta1=0.9, beta2=0.95, eps=1e-8, wd=0.1):
    g = g + wd * w
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    return w - lr * m / (np.sqrt(v) + eps), m, v


def steps_and_examples(batch, s_min, e_min):
    return s_min, e_min


def deepseek_hparams(compute):
    return 4e6, 3e-4


def ema_timescale(lr, wd):
    return 1 / lr
--- solution
import math

import numpy as np


def cosine_lr(step, peak, warmup, total, final_frac=0.1):
    if step < warmup:
        return peak * step / warmup
    p = min(1.0, (step - warmup) / (total - warmup))
    final = final_frac * peak
    return final + (peak - final) * 0.5 * (1 + math.cos(math.pi * p))


def wsd_lr(step, peak, warmup, total, decay_frac=0.2):
    if step < warmup:
        return peak * step / warmup
    start = total * (1 - decay_frac)
    if step < start:
        return peak
    return peak * max(0.0, (total - step) / (total - start))


def clip_by_global_norm(grads, max_norm):
    norm = math.sqrt(sum(float(np.sum(np.asarray(g, dtype=float) ** 2)) for g in grads))
    scale = min(1.0, max_norm / norm) if norm > 0 else 1.0
    return [np.asarray(g, dtype=float) * scale for g in grads], norm


def adamw_step(w, g, m, v, t, lr, beta1=0.9, beta2=0.95, eps=1e-8, wd=0.1):
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    w = w - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * w)
    return w, m, v


def steps_and_examples(batch, s_min, e_min):
    b_crit = e_min / s_min
    return s_min * (1 + b_crit / batch), e_min * (1 + batch / b_crit)


def deepseek_hparams(compute):
    return 0.2920 * compute ** 0.3271, 0.3118 * compute ** -0.1250


def ema_timescale(lr, wd):
    return 1 / (lr * wd)
--- tests
import math

import numpy as np

got = [cosine_lr(s, 1.0, 100, 1000) for s in (0, 50, 100, 550, 1000, 2000)]
assert np.allclose(got, [0, 0.5, 1, 0.55, 0.1, 0.1]), f"Warm up linearly, then follow half a cosine down to 10%. Got {got}"
got = [wsd_lr(s, 1.0, 100, 1000) for s in (50, 500, 799, 900, 1000, 1200)]
assert np.allclose(got, [0.5, 1, 1, 0.5, 0, 0]), f"Hold the peak until 80% of training, then decay linearly to zero. Got {got}"

clipped, norm = clip_by_global_norm([np.array([3.0, 0.0]), np.array([0.0, 4.0])], 1.0)
assert abs(norm - 5.0) < 1e-12, "The norm is taken over all the gradients together"
assert np.allclose(clipped[0], [0.6, 0.0]) and np.allclose(clipped[1], [0.0, 0.8]), "Scale every gradient by the same factor, 1/5"
small, small_norm = clip_by_global_norm([np.array([0.3, 0.4])], 1.0)
assert np.allclose(small[0], [0.3, 0.4]) and abs(small_norm - 0.5) < 1e-12, "Gradients below the threshold are untouched"

w, m, v = adamw_step(1.0, 0.0, 0.0, 0.0, 1, 0.1)
assert abs(w - 0.99) < 1e-9, f"With a zero gradient, only the decay acts: 1 − 0.1 × 0.1. Got {w}"
w, m, v = adamw_step(1.0, 1.0, 0.0, 0.0, 1, 0.1)
assert abs(w - 0.89) < 1e-6 and abs(m - 0.1) < 1e-12 and abs(v - 0.05) < 1e-12, f"The bias-corrected step is 1, plus the decay of 0.1. Got w = {w}"
arr, _, _ = adamw_step(np.array([1.0, -2.0]), np.array([0.5, 0.5]), np.zeros(2), np.zeros(2), 1, 0.01)
assert np.allclose(arr, [1 - 0.01 * 1.1, -2 - 0.01 * (1 - 0.2)], atol=1e-6), "It works elementwise on arrays"

assert np.allclose(steps_and_examples(1000, 1e4, 1e7), (2e4, 2e7)), "At the critical batch, twice the minimum steps and twice the minimum data"
assert np.allclose(steps_and_examples(100, 1e4, 1e7), (1.1e5, 1.1e7)), "A small batch saves data but needs many more steps"

batch, lr = deepseek_hparams(1e24)
assert abs(batch / 1e6 - 20.69) < 0.05 and abs(lr - 3.118e-4) < 1e-7, f"Got {batch:.4g} tokens and {lr:.4g}"

assert abs(ema_timescale(3e-4, 0.1) - 33333.33) < 0.01
assert abs(cosine_lr(1000, 2e-3, 100, 1000) - 2e-4) < 1e-12, "The final rate is 10% of the peak"
zeros, zero_norm = clip_by_global_norm([np.zeros(2)], 1.0)
assert zero_norm == 0 and np.all(zeros[0] == 0), "All-zero gradients stay zero, with no division by zero"
second, _, _ = adamw_step(0.0, 3.0, 0.1, 0.05, 2, 1.0, wd=0.0)
assert abs(second + 0.908692) < 1e-6, f"At step 2, divide m by 1 - 0.9² and v by 1 - 0.95². Got {second}"
--- hint
Compute the cosine only after warm-up, with `final + (peak - final) * 0.5 * (1 + cos(pi * p))`. The global norm is the square root of the sum of every gradient's squared entries. In AdamW, bias-correct `m` and `v` by dividing by `1 - beta**t`, and add `wd * w` *outside* the adaptive fraction. For the batch trade-off, `S = s_min * (1 + B_crit / B)` and `E = e_min * (1 + B / B_crit)`.
:::

:::quiz
Q: A run uses warmup–stable–decay with the decay over the last 20% of training. What fraction of the peak learning rate does it use at 90% of the way through?
= 0.5 ~ 0.01
E: The decay runs linearly from the peak at 80% to zero at 100%, so it is halfway down at 90%.

Q: The global gradient norm is 4 and the clipping threshold is 1. By what factor is every gradient multiplied?
= 0.25 ~ 0
E: 1 / 4. Every gradient is scaled by the same factor, so the direction is unchanged.

Q: Why do large language model runs use β₂ = 0.95 rather than Adam's default of 0.999?
+ It adapts quickly to a sudden large gradient
- It makes Adam use less memory for each parameter
- It removes the need for a learning rate schedule
- It makes the momentum term larger in early steps
E: With a long memory, the denominator stays small after a sudden large gradient, and the update explodes.

Q: Training at exactly the critical batch size takes how many times the minimum number of steps?
= 2 ~ 0
E: S = S_min (1 + B_crit/B) = 2 S_min, and it also uses twice the minimum data.

Q: With a learning rate of 10⁻⁴ and weight decay 0.1, over about how many steps does AdamW average its updates?
= 100000 ~ 1000
E: 1 / (ηλ) = 1 / (10⁻⁴ × 0.1) = 100,000 steps.

Q: What is the main practical advantage of warmup–stable–decay over cosine decay?
+ The length of training needn't be fixed in advance
- It always reaches a lower final loss, because the learning rate stays high for longer
- It needs no warm-up
- It uses a larger peak learning rate
E: A decay can branch off any checkpoint of the stable phase. One long stable run gives models of many training lengths, which suits scaling-law studies and extending training.

Q: Why do runs often start with a small batch and increase it?
+ Early in training the critical batch size is small, so large batches would waste data
- Small batches use less GPU memory at the start
- The learning rate can't be warmed up otherwise
- Large batches cause the loss to spike at the end
E: The critical batch grows as the loss falls, so the useful batch size grows during training.
:::
