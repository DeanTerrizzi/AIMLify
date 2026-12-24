---
id: finetuning-memory-peft
title: "Fine-Tuning: Memory and Parameter-Efficient Methods"
summary: When fine-tuning is worth it, why full fine-tuning needs so much memory, and how LoRA, QLoRA, adapters and prompt tuning cut it down. Choosing ranks and targets, and serving many adapters on one base model.
minutes: 24
xp: 90
tags: fine-tuning, lora, qlora, peft, gpu memory
added: 0.5.0
---

Fine-tuning changes a model's weights with your own examples. It's powerful, but it's also the most expensive and least reversible way to adapt a model, so it pays to know when it's the right tool, and how to do it within a sensible memory budget.

## When to fine-tune

Try prompting first, then retrieval. Fine-tune when evaluation shows you need:

- **Consistent form**: a strict output format, house style or tone that prompting gets right only most of the time.
- **Specialised behaviour**: a niche task, domain jargon, or a skill the base model handles poorly.
- **A smaller, cheaper model**: teaching a small model to do one task as well as a big prompted one cuts latency and cost.

Fine-tuning is a poor way to teach **facts that change**: product prices, policies, news. The model may blend them up or invent new ones, and every update means retraining. Use retrieval for knowledge and fine-tuning for behaviour.

## Why full fine-tuning is so hungry

Training with the Adam optimiser in mixed precision stores, *for every parameter*:

| What | Bytes per parameter |
|---|---|
| Weights in 16-bit (bf16) | 2 |
| Gradients in 16-bit | 2 |
| A 32-bit master copy of the weights | 4 |
| Adam's first moment (32-bit) | 4 |
| Adam's second moment (32-bit) | 4 |
| **Total** | **≈ 16** |

So a 7-billion-parameter model needs about **112 GB** before counting **activations**, which grow with batch size and sequence length. Gradient checkpointing trades recomputation for activation memory, and sharding methods spread the states across GPUs, but full fine-tuning of big models stays a multi-GPU job.

## Parameter-efficient fine-tuning (PEFT)

The idea: **freeze the base model and train a small number of new parameters.** Gradients and optimiser states are then needed only for the small part.

### LoRA

Low-rank adaptation keeps each frozen weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and learns an update of rank $r$:

$$h = Wx + \frac{\alpha}{r} B A x$$

Here $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$ are two thin matrices, and $\alpha$ is a fixed scale. $B$ starts at zero, so training begins from the base model's behaviour. Each adapted matrix adds only $r(d_{\text{in}} + d_{\text{out}})$ parameters: for a 4096 × 4096 projection with $r = 16$, that's 131 thousand instead of 16.8 million, under 1%. The bet is that the *change* needed for a new task has low intrinsic rank, and in practice it often does.

Practical choices:

- **Rank** $r$: 8–64 is typical. Higher ranks help for tasks far from the base model's skills.
- **Scaling** $\alpha$: often set to $r$ or $2r$. Because the update is scaled by $\alpha / r$, you can change the rank without retuning everything.
- **Targets**: adapting all the linear layers (attention projections *and* the MLP) usually beats adapting attention only.
- **Learning rate**: noticeably higher than for full fine-tuning, typically around $10^{-4}$.

:::widget lora
:::

### QLoRA

QLoRA stores the frozen base model in **4-bit** precision (about 0.5 bytes per parameter) and trains 16-bit LoRA adapters on top. The base weights are de-quantised on the fly for each computation. A 7B model's frozen weights then take about 3.5 GB, so fine-tuning fits on a single consumer GPU, with quality close to 16-bit LoRA in many tasks.

### Other PEFT methods

- **Adapters**: small bottleneck layers inserted between a model's layers. They work well, but add a little latency because they can't be merged away.
- **Prompt and prefix tuning**: learn a few "virtual token" embeddings, or key–value prefixes, that are prepended to every input. They're tiny, but usually weaker than LoRA on hard tasks.
- **Scaling vectors**: learn per-channel multipliers on activations. These are among the smallest methods of all.

## Serving fine-tuned models

- **Merge** the update into the weights, $W' = W + \frac{\alpha}{r}BA$, for zero extra latency. You then have one ordinary model per task.
- **Or keep adapters separate** and load many of them onto one shared base model. Serving systems can batch requests for *different* adapters together, so one GPU can serve hundreds of customised models.

:::callout warning Catastrophic forgetting
Fine-tuning on a narrow task can erode general abilities. Mix in some general instruction data, keep learning rates and epochs modest, and evaluate on a broad benchmark as well as your task, before and after.
:::

:::exercise
id: ft-memory-lora
title: Memory budgets and merging LoRA
--- prompt
Write four functions:

- `full_finetune_gb(n_params)`: memory for full fine-tuning with mixed-precision Adam at 16 bytes per parameter, in gigabytes (10⁹ bytes). Ignore activations.
- `lora_param_count(shapes, r)`: the number of LoRA parameters for adapting each matrix in `shapes`, a list of `(d_out, d_in)` pairs, with rank `r`.
- `lora_finetune_gb(n_params, n_lora, base_bits)`: the frozen base at `base_bits` bits per parameter, plus 16 bytes per trainable LoRA parameter, in gigabytes.
- `merge_lora(W, A, B, alpha, r)`: return the merged weight matrix W + (alpha / r) · B @ A.
--- starter
import numpy as np

def full_finetune_gb(n_params):
    return n_params * 2 / 1e9


def lora_param_count(shapes, r):
    return sum(d_out * d_in for d_out, d_in in shapes)


def lora_finetune_gb(n_params, n_lora, base_bits):
    return n_params * 2 / 1e9


def merge_lora(W, A, B, alpha, r):
    return W
--- solution
import numpy as np

def full_finetune_gb(n_params):
    return n_params * 16 / 1e9


def lora_param_count(shapes, r):
    return sum(r * (d_out + d_in) for d_out, d_in in shapes)


def lora_finetune_gb(n_params, n_lora, base_bits):
    return (n_params * base_bits / 8 + n_lora * 16) / 1e9


def merge_lora(W, A, B, alpha, r):
    return W + (alpha / r) * (B @ A)
--- tests
import numpy as np
assert abs(full_finetune_gb(7e9) - 112) < 1e-9, "Full fine-tuning of a 7B model needs about 112 GB for weights, gradients and Adam states"
shapes = [(4096, 4096)] * 4 + [(11008, 4096)] * 2 + [(4096, 11008)]
assert lora_param_count([(4096, 4096)], 16) == 131072, "One 4096 × 4096 matrix at rank 16 adds 16 × (4096 + 4096) parameters"
n_lora = lora_param_count(shapes, 16) * 32
assert n_lora == 32 * 16 * (4 * 8192 + 3 * 15104), "Sum r × (d_out + d_in) over every adapted matrix"
q = lora_finetune_gb(7e9, n_lora, 4)
assert 3.5 < q < 4.5, f"QLoRA on a 7B model should need about 4 GB before activations, got {q:.2f}"
rng = np.random.default_rng(0)
W = rng.normal(size=(6, 5)); A = rng.normal(size=(2, 5)); B = rng.normal(size=(6, 2)); x = rng.normal(size=5)
merged = merge_lora(W, A, B, alpha=4, r=2)
assert np.allclose(merged @ x, W @ x + 2 * (B @ (A @ x))), "The merged matrix must give the same output as the base plus the scaled adapter"
assert abs(lora_finetune_gb(1e9, 1e8, 8) - 2.6) < 1e-9, "1 GB for a billion 8-bit weights, plus 16 bytes for each of 100 million adapter parameters"
--- hint
Each LoRA pair adds an r × d_in matrix A and a d_out × r matrix B. For QLoRA memory, the base takes base_bits / 8 bytes per parameter and each trainable parameter takes 16 bytes.
:::

:::quiz
Q: Full fine-tuning with mixed-precision Adam needs about 16 bytes per parameter. Roughly how many gigabytes does a 13-billion-parameter model need, before activations?
= 208 ~ 2%
E: 13 × 10⁹ × 16 bytes = 208 GB.

Q: A LoRA adapter of rank 8 on a 4096 × 1024 matrix adds how many parameters?
= 40960
E: r × (d_in + d_out) = 8 × (1024 + 4096) = 40,960.

Q: Your support bot must quote this month's prices correctly. Is fine-tuning the right tool?
+ No: use retrieval for changing facts, and fine-tuning for behaviour and format
- Yes: fine-tuning is the best way to add facts
- Yes, but only with LoRA
- Only if you retrain every day
E: Facts that change belong in retrieved context; baking them into weights is slow to update and error-prone.

Q: Why is LoRA's B matrix initialised to zero?
+ So training starts exactly from the base model's behaviour
- To save memory
- Because zero matrices train faster
- So that the adapter can be merged later
E: With B = 0 the update BA is zero, so the adapted model initially matches the base.
:::
