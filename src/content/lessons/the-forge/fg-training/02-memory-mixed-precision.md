---
id: memory-mixed-precision
title: Memory and Mixed Precision
summary: Where training memory goes (weights, gradients, optimiser states, activations), number formats from fp32 to fp8, and the tricks that fit bigger models on the same GPUs.
minutes: 22
xp: 90
tags: memory, mixed precision, bf16, infrastructure
---

"CUDA out of memory" is the most common error in deep learning. Knowing exactly where memory goes lets you predict whether a model will fit, and choose the right fix.

## Where training memory goes

For a model with $P$ parameters trained with Adam in **mixed precision**:

| Component | Bytes per parameter |
|---|---|
| bf16 weights | 2 |
| bf16 gradients | 2 |
| fp32 master copy of the weights | 4 |
| Adam first moment (fp32) | 4 |
| Adam second moment (fp32) | 4 |
| **Total model states** | **16** |

A 7B-parameter model needs about **112 GB** for model states alone, more than one 80 GB GPU, before storing a single activation.

**Activations** come on top: the forward pass must keep intermediate results for the backward pass. For a transformer they scale with batch size × sequence length × hidden size × number of layers, and with naive attention also with the *square* of the sequence length. For long sequences, activations can dwarf everything else.

:::widget gpu-memory
{"mode": "train", "model": 1}
:::

## Number formats

| Format | Bits | Range | Precision | Notes |
|---|---|---|---|---|
| fp32 | 32 | ±3.4 × 10³⁸ | ~7 significant digits | The classic default |
| fp16 | 16 | ±65,504 | ~3–4 digits | Small range: gradients can underflow, large activations overflow |
| **bf16** | 16 | ±3.4 × 10³⁸ | ~2–3 digits | fp32's range with less precision; the standard for training |
| fp8 | 8 | small | ~1–2 digits | Used on the newest GPUs for parts of training and inference |

bf16 keeps fp32's 8-bit exponent and drops mantissa bits. Neural networks tolerate low precision in individual numbers surprisingly well, but they are sensitive to **range**. That's why bf16 is easier to use than fp16, which needs **loss scaling** (multiply the loss to push small gradients into range, then divide them back).

**Mixed precision** runs matrix multiplies in bf16 on fast tensor cores while keeping sensitive state in fp32: the master weights, optimiser moments and some reductions such as softmax sums and loss accumulation.

## Fitting bigger models

- **Activation checkpointing**: store only some activations and recompute the rest during the backward pass. It saves a lot of memory for about 30% more compute.
- **Gradient accumulation**: run several small micro-batches and add their gradients before stepping, for a large effective batch in small memory.
- **Sharding states across GPUs** (ZeRO/FSDP): each GPU holds only a slice of the optimiser states, gradients and even weights (next lesson).
- **8-bit optimisers**: store Adam's moments in 8 bits.
- **LoRA/QLoRA** for fine-tuning: train small adapters on a frozen (even 4-bit) base model.

:::exercise
id: mem-bf16
title: Simulate bfloat16
--- prompt
bfloat16 keeps the top 16 bits of a float32. Write `to_bf16(x)` that takes a NumPy array, converts it to float32, and rounds each value to the nearest bf16 value: view the bits as `uint32`, add `0x7FFF` plus the lowest kept bit (bit 16) to round half to even, then zero the low 16 bits with `& 0xFFFF0000`, and view the result back as float32. Ignore NaN handling.
--- starter
import numpy as np

def to_bf16(x):
    return np.asarray(x, dtype=np.float32)
--- solution
import numpy as np

def to_bf16(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return rounded.astype(np.uint32).view(np.float32)
--- tests
import numpy as np
x = np.array([1.0, 3.140625, 1e38, -2.5, 65504.0 * 4], dtype=np.float32)
y = to_bf16(x)
assert y.dtype == np.float32, "Return float32 values"
assert y[0] == 1.0 and y[1] == 3.140625 and y[3] == -2.5, "Values with short mantissas are exactly representable"
assert np.isfinite(y[2]) and abs(y[2] / 1e38 - 1) < 0.01, "bf16 keeps fp32's huge range: 1e38 doesn't overflow"
assert np.isfinite(y[4]), "4 × 65504 overflows fp16 but not bf16"
z = to_bf16(np.array([np.pi], dtype=np.float32))[0]
assert z != np.float32(np.pi) and abs(z - np.pi) / np.pi < 2 ** -8, "π loses precision: relative error under 2⁻⁸"
assert to_bf16(np.array([1 + 2 ** -10], dtype=np.float32))[0] == 1.0, "1 + 2⁻¹⁰ is below bf16's resolution near 1 and rounds to 1"
halfway = np.array([1 + 2 ** -8, 1 + 3 * 2 ** -8], dtype=np.float32)
assert to_bf16(halfway).tolist() == [1.0, 1 + 2 ** -6], "A value exactly halfway between two bf16 numbers goes to the one whose lowest kept bit is 0"
assert to_bf16(np.array([1 + 2 ** -8 + 2 ** -20], dtype=np.float32))[0] == 1 + 2 ** -7, "Anything above the halfway point rounds up"
--- hint
`bits = x.astype(np.float32).view(np.uint32)`; add `0x7FFF + ((bits >> 16) & 1)` (use a wider integer type to avoid overflow), mask with `0xFFFF0000`, then `.view(np.float32)`.
:::

:::quiz
Q: How much memory do model states take when training a 13B model with mixed-precision Adam, at 16 bytes per parameter? (GB)
= 208
E: 13 × 10⁹ × 16 bytes = 208 GB.

Q: Why is bf16 usually easier to train with than fp16?
+ It has the same exponent range as fp32
- bf16 has more precision than fp16 for small gradients
- bf16 uses fewer bits than fp16 for each number
E: Gradients then rarely underflow or overflow. Both are 16 bits; bf16 trades mantissa precision for range, which training cares about more.

Q: What does activation checkpointing trade?
+ Extra computation for lower memory
- Lower accuracy for speed, as some gradients are only approximated
- More memory for faster training
E: Recomputing parts of the forward pass during backward avoids storing them.

Q: Which of these reduce training memory per GPU? (Select all that apply.)
+ Sharding optimiser states across GPUs (ZeRO/FSDP)
+ Gradient accumulation with smaller micro-batches
+ 8-bit optimiser states
- Switching from bf16 to fp32 weights
E: fp32 doubles the size of weights and gradients compared with bf16.
:::
