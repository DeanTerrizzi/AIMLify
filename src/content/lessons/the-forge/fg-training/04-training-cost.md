---
id: training-cost
title: The Math of Training Cost
summary: Estimating FLOPs, GPU-hours, wall-clock time and dollars for a training run, model FLOPs utilisation, and compute-optimal model sizes.
minutes: 20
xp: 90
tags: compute, flops, scaling, cost, napkin math
---

Before anyone launches a large training run, someone does the napkin maths: how many FLOPs, how many GPUs, how many days, how many dollars. The core estimates fit on an index card, and they come up constantly in ML infrastructure and research interviews.

## Training FLOPs: 6ND

For a dense transformer with $N$ parameters trained on $D$ tokens:

$$C \approx 6ND \text{ FLOPs}.$$

Each parameter takes part in about 2 FLOPs per token in the forward pass (a multiply and an add) and about 4 in the backward pass (gradients with respect to both activations and weights). Attention adds a term that grows with sequence length, but for most model sizes and context lengths $6ND$ is within a modest margin.

Inference is about $2N$ FLOPs per generated token.

## From FLOPs to time

Real training never runs at the GPU's peak. **Model FLOPs utilisation (MFU)** is the fraction of peak actually used for the model's maths; well-tuned large runs often achieve something like 35–55%. Then

$$\text{time} = \frac{6ND}{\text{GPUs} \times \text{peak FLOP/s} \times \text{MFU}}.$$

Example: a 7B model on 2 trillion tokens is $6 \times 7\times10^9 \times 2\times10^{12} = 8.4\times10^{22}$ FLOPs. On 1,024 GPUs with a 989 TFLOP/s bf16 peak at 40% MFU, that's about $8.4\times10^{22} / (1024 \times 9.89\times10^{14} \times 0.4) \approx 2.1\times10^5$ seconds, roughly **2.4 days**. At \$2 per GPU-hour, that's about 1,024 × 58 hours × \$2 ≈ **\$120,000**, before failed runs, experiments, evaluation and staff.

## How big should the model be?

For a fixed compute budget $C$, you can train a bigger model on fewer tokens or a smaller model on more. The **Chinchilla** study (2022) found the loss-optimal balance near **20 tokens per parameter**, much more data than earlier models used. In practice many modern models train on far more tokens than that, because a smaller model trained longer is cheaper to **serve**, and serving costs dominate once a model is popular.

:::widget scaling-laws
:::

## Sanity checks you should always do

- **Memory**: will the model states (16 bytes per parameter) plus activations fit across the GPUs you have?
- **Data**: do you actually have $D$ high-quality tokens? Data, not compute, is increasingly the binding constraint.
- **Throughput**: measure tokens per second per GPU on a short run, then extrapolate. Estimates without measurements are guesses.
- **Failure budget**: at thousands of GPUs, hardware failures happen daily, so add time for restarts and checkpoints.

:::exercise
id: cost-training-estimate
title: Estimate a training run
--- prompt
Write `training_estimate(params, tokens, gpus, peak_tflops, mfu, usd_per_gpu_hour)` that returns a dict with `flops` ($6ND$), `days` (wall-clock days at the given MFU) and `cost` (dollars: GPUs × hours × price). Then write `chinchilla_tokens(params)` returning the compute-optimal token count, 20 per parameter.
--- starter
def training_estimate(params, tokens, gpus, peak_tflops, mfu, usd_per_gpu_hour):
    return {"flops": 0.0, "days": 0.0, "cost": 0.0}

def chinchilla_tokens(params):
    return params
--- solution
def training_estimate(params, tokens, gpus, peak_tflops, mfu, usd_per_gpu_hour):
    flops = 6 * params * tokens
    seconds = flops / (gpus * peak_tflops * 1e12 * mfu)
    hours = seconds / 3600
    return {"flops": flops, "days": hours / 24, "cost": gpus * hours * usd_per_gpu_hour}

def chinchilla_tokens(params):
    return 20 * params
--- tests
e = training_estimate(7e9, 2e12, 1024, 989, 0.4, 2.0)
assert abs(e["flops"] - 8.4e22) < 1e10, "6 × 7e9 × 2e12 = 8.4e22 FLOPs"
assert abs(e["days"] - 2.40) < 0.02, f"About 2.4 days (got {e['days']:.2f})"
assert abs(e["cost"] - 1024 * e["days"] * 24 * 2.0) < 1e-6, "Cost = GPUs × hours × price"
assert 100_000 < e["cost"] < 140_000, "Roughly 120,000 dollars"
assert chinchilla_tokens(10e9) == 200e9, "20 tokens per parameter: 200B tokens for a 10B model"
--- hint
Seconds = 6ND / (GPUs × peak × 10¹² × MFU). Divide by 3,600 for hours and by 24 for days.
:::

:::quiz
Q: Roughly how many FLOPs does it take to train a 1B-parameter model on 100 billion tokens?
= 6e20
E: 6 × 10⁹ × 10¹¹ = 6 × 10²⁰ FLOPs.

Q: Roughly how many FLOPs does a 70B dense model spend to generate one token?
= 1.4e11
E: About 2N = 1.4 × 10¹¹ FLOPs (140 GFLOPs).

Q: Why do many recent models train on far more than 20 tokens per parameter?
+ A smaller model trained longer is cheaper to serve
- The Chinchilla result was wrong, because it was measured on small models
- More tokens always reduce training cost
E: Compute-optimal for training isn't optimal for total cost of ownership. For popular models, serving costs dominate.

Q: What does MFU measure?
+ How much of the GPUs' peak FLOP/s is used
- The memory used on each GPU, as a share of the total
- The number of failures per day, as a share of all GPUs
E: It counts only the FLOPs that the model's own computation needs. It's the honest measure of how efficiently a training run uses its hardware.
:::
