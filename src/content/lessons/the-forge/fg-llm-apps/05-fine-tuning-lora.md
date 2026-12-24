---
id: fine-tuning-lora
title: Fine-Tuning, LoRA, or RAG?
summary: Choosing between prompting, retrieval and fine-tuning, how supervised fine-tuning works, and how LoRA adapts a huge model by training a tiny fraction of its weights.
minutes: 22
xp: 100
tags: fine-tuning, lora, peft, llm
---

"Should we fine-tune?" is one of the most common questions in applied AI, and the answer is often "not yet". Fine-tuning is powerful, but it's the most expensive lever to pull and maintain. Knowing which lever fits which problem is a senior skill.

## Three levers

| Problem | Best first lever |
|---|---|
| The model lacks **knowledge** (your docs, recent facts) | **RAG**: retrieve it at query time; it's easy to update and can cite sources |
| The model misunderstands the **task** | **Prompting**: clearer instructions and few-shot examples |
| You need consistent **format, style or behaviour**, lower latency or cost, or a small model that matches a big one | **Fine-tuning** |

Fine-tuning is a poor way to add facts: knowledge learned this way is hard to update, can't be cited, and can increase confident errors on things the model half-learned. Teach behaviour with fine-tuning; supply knowledge with retrieval. They combine well.

## Supervised fine-tuning (SFT)

Collect examples of inputs and the ideal outputs, format them as conversations, and continue training the model with the usual next-token loss, usually computed only on the **response** tokens. A few hundred to a few thousand high-quality examples often suffice for a narrow behaviour. **Quality beats quantity**: inconsistent or sloppy examples teach inconsistency.

Evaluate against a held-out set and against the base model with a good prompt: if prompting gets you 95% of the way, fine-tuning may not be worth maintaining.

## LoRA: fine-tuning a tiny fraction of the weights

Fully fine-tuning a 7B-parameter model needs memory for its gradients and optimiser states: over 100 GB. **Low-rank adaptation (LoRA)** freezes the original weights and learns a small update for selected weight matrices:

$$W' = W + \Delta W = W + \frac{\alpha}{r}\,BA$$

Here $B \in \R^{d \times r}$ and $A \in \R^{r \times k}$, with a rank $r \ll \min(d, k)$. For a 4,096 × 4,096 matrix and $r = 16$, the update has $2 \times 4{,}096 \times 16 \approx 131{,}000$ parameters instead of 16.8 million, under 1%. $B$ starts at zero, so training begins exactly at the base model. After training, the scaled update can be **merged** into $W$, so inference costs nothing extra, or kept separate so one base model can serve many adapters.

**QLoRA** goes further: it keeps the frozen base in 4-bit precision and trains LoRA adapters on top, so large models can be fine-tuned on a single GPU. These methods are called **parameter-efficient fine-tuning** (PEFT).

## Distillation

A large model generates high-quality outputs, and a smaller model is fine-tuned on them. You get much of the big model's quality at a fraction of the serving cost, which is often the real business reason for fine-tuning. (Check the provider's terms: some prohibit training competing models on their outputs.)

:::callout interview Interview insight
"We want our support bot to know our product. Fine-tune or RAG?" Start with RAG: product facts change, answers need sources, and permissions matter. Consider fine-tuning later for tone and format consistency, or to move to a smaller, cheaper model, and evaluate each step against a good prompted baseline.
:::

:::exercise
id: lora-forward
title: A LoRA layer
--- prompt
Write a class `LoRALinear(W, r, alpha, rng)` wrapping a frozen weight matrix `W` of shape `(d_in, d_out)` (inputs are rows, so the layer computes `x @ W`). Initialise `A` with shape `(d_in, r)` from `rng.normal(0, 0.01, ...)` and `B` with shape `(r, d_out)` as zeros. Implement `forward(x)` returning `x @ W + (alpha / r) * (x @ A @ B)`, `trainable_params()` returning the number of entries in `A` and `B`, and `merged()` returning the single matrix `W + (alpha / r) * A @ B`.
--- starter
import numpy as np

class LoRALinear:
    def __init__(self, W, r, alpha, rng):
        self.W = np.asarray(W, dtype=float)
    def forward(self, x):
        return x @ self.W
    def trainable_params(self):
        return self.W.size
    def merged(self):
        return self.W
--- solution
import numpy as np

class LoRALinear:
    def __init__(self, W, r, alpha, rng):
        self.W = np.asarray(W, dtype=float)
        d_in, d_out = self.W.shape
        self.A = rng.normal(0, 0.01, (d_in, r))
        self.B = np.zeros((r, d_out))
        self.scale = alpha / r
    def forward(self, x):
        return x @ self.W + self.scale * (x @ self.A @ self.B)
    def trainable_params(self):
        return self.A.size + self.B.size
    def merged(self):
        return self.W + self.scale * self.A @ self.B
--- tests
import numpy as np
rng = np.random.default_rng(0)
W = rng.normal(size=(64, 32))
layer = LoRALinear(W, r=4, alpha=8, rng=rng)
x = rng.normal(size=(5, 64))
assert np.allclose(layer.forward(x), x @ W), "With B = 0, LoRA starts exactly at the base model"
assert layer.trainable_params() == 64 * 4 + 4 * 32, "Only A and B are trained: 256 + 128 = 384 parameters"
layer.B = rng.normal(size=(4, 32))
assert np.allclose(layer.forward(x), x @ layer.merged()), "The merged matrix must give the same outputs"
assert not np.allclose(layer.forward(x), x @ W), "Once B is non-zero, the layer differs from the base"
big = LoRALinear(np.zeros((2048, 2048)), r=8, alpha=16, rng=rng)
assert big.trainable_params() / 2048 ** 2 < 0.01, "For a 2048 × 2048 matrix with r = 8, LoRA trains under 1% of the weights"
assert np.allclose(layer.forward(x), x @ W + 2 * (x @ layer.A @ layer.B)), "The scale is alpha / r = 8 / 4 = 2"
--- hint
Store `A`, `B` and `scale = alpha / r`. The forward adds `scale * (x @ A @ B)`; merging adds `scale * A @ B` to `W`.
:::

:::quiz
Q: Your assistant needs to answer questions about policies that change every month. Which lever fits best?
+ Retrieval-augmented generation
- Fine-tuning on the policies each month
- A higher temperature
E: Knowledge that changes belongs in retrieval, which is easy to update and can cite sources.

Q: How many trainable parameters does a rank-8 LoRA update add to a 1024 × 1024 weight matrix?
= 16384
E: B is 1024 × 8 and A is 8 × 1024: 8,192 + 8,192 = 16,384.

Q: Why is LoRA's B matrix initialised to zero?
+ So training starts from the base model
- To make training faster, as zeros are quick to multiply
- Because A is also zero, and the two must match
E: ΔW = BA = 0 at the start, so training begins from the pretrained behaviour.

Q: Which are good reasons to fine-tune? (Select all that apply.)
+ Consistent output format or style that prompting can't achieve reliably
+ Matching a large model's quality with a smaller, cheaper model
- Teaching the model this week's news
+ Reducing latency by removing long instructions from every prompt
E: Fresh facts are better supplied by retrieval than baked into weights.
:::
