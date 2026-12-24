---
id: flash-attention
title: FlashAttention from Scratch
tagline: Build FlashAttention's forward and backward passes from scratch with a memory model that counts every element moved, predict the traffic exactly, and estimate the speed-ups on real GPUs, for training and for decoding.
icon: Zap
gradient: from-yellow-300 to-sky-500
hours: 6
roles: infra, ml-engineer
repo: flash-attention-from-scratch
added: 0.5.0
notebook: flash-attention-gpu
notebook_blurb: Run attention on a free GPU. Measure the memory and time of standard attention against PyTorch's fused kernel as sequences grow, check which kernel PyTorch actually picked, and test your model's predictions against the measurements.
---
FlashAttention made attention several times faster and let models train on much longer contexts without changing the mathematics at all. It computes exactly what ordinary attention computes, but moves far less data between the GPU's main memory and its chips. Kernels like it now train and serve most large models, and it's the clearest lesson in performance engineering there is: on a modern GPU, arithmetic is cheap and moving data isn't.

You'll build it from scratch, with a memory model that counts every element moved between HBM and on-chip memory:

- **standard attention and its gradients**, the answers every faster version must reproduce;
- the **forward pass** in tiles, with the online softmax, causal masking and skipping of masked tiles;
- the **backward pass**, which recomputes the probabilities from a saved log-sum-exp instead of storing them;
- an **IO model** that predicts the traffic exactly, chooses tile sizes for a GPU and turns traffic into time with the roofline;
- **FlashDecoding**, which splits a long KV cache across the GPU during generation, with a model of when it pays;
- a **benchmark** that checks everything against the reference and predicts speed-ups on a T4, an A100 and an H100.

The project runs in NumPy, so it shows what the kernels compute and how much data they move, but not real GPU speed. The companion notebook runs attention on a real GPU, free on Colab, and tests the predictions.

**Why it impresses.** Infrastructure teams need people who can reason about a kernel, not just call it. "Explain FlashAttention", "Why is decoding memory-bound?" and "How would you estimate this kernel's speed?" are typical interview questions for infrastructure roles. You'll answer them with code that matches the reference to 13 decimal places and a model that predicts its traffic exactly.

:::writeup
id: overview
title: What I built
words: 40
--- prompt
A few sentences for the top of your README: what did you build, how did you check it, and what's the headline result?
:::

:::writeup
id: design
title: Design decisions
words: 80
--- prompt
Explain two or three choices and their trade-offs. Why does the forward pass loop over query tiles on the outside? Why recompute the probabilities in the backward pass instead of storing them, and why does that make training faster rather than slower? Why does the backward pass keep keys on chip and use atomic adds for dQ? What does the roofline model leave out?
:::

:::writeup
id: results
title: What the measurements show
words: 60
--- prompt
Interpret `results/flash.png` and your report. How much less data does FlashAttention move, and does its traffic grow with s or with s²? How does traffic fall as on-chip memory grows, compared with the paper's 1/M, and why? Why does splitting the cache help an A100 far more than a T4?
:::

:::writeup
id: next
title: What I'd do next
words: 30
--- prompt
What would most improve it? For example: write the kernel in Triton and time it on a GPU, use tall, narrow tiles to reach the paper's 1/M, add dropout or a sliding-window mask, or model the cost of the backward pass's atomic adds.
:::
