---
id: numbers-to-know
title: Numbers Every ML Engineer Should Know
description: Bytes, FLOPs, bandwidths and rules of thumb for napkin maths in design interviews.
icon: Gauge
---

Q: Bytes per parameter in common number formats
A: fp32: 4. bf16 and fp16: 2. int8 and fp8: 1. int4: 0.5.

Q: Memory for the weights of a 7B and a 70B model in 16-bit
A: About 14 GB and 140 GB: 2 bytes per parameter.

Q: Training memory per parameter with Adam in mixed precision (before activations)
A: About 16 bytes: 16-bit weights and gradients (4), plus 32-bit master weights and two Adam moments (12).

Q: Training compute rule of thumb
A: $C \approx 6ND$ FLOPs for $N$ parameters and $D$ tokens.

Q: Inference compute per generated token
A: About $2N$ FLOPs for $N$ parameters, plus attention over the context.

Q: Compute-optimal tokens per parameter (Chinchilla)
A: About 20.

Q: Rough size of a token in English text
A: About 4 characters, or 0.75 words. 1,000 tokens is roughly 750 words.

Q: Seconds in a day, and requests per second for 1 million requests a day
A: 86,400 seconds. 1 million requests a day is about 12 per second on average; plan for peaks several times higher.

Q: NVIDIA H100 (SXM) headline numbers
A: 80 GB of HBM3, about 3.35 TB/s of memory bandwidth, and roughly 1,000 TFLOP/s of dense BF16 compute.

Q: NVIDIA A100 headline numbers
A: 40 or 80 GB of HBM, about 1.6 to 2 TB/s of bandwidth, 312 TFLOP/s of dense BF16 compute.

Q: NVIDIA B200 (SXM) headline numbers
A: 180 GB of HBM3e, about 8 TB/s of memory bandwidth, and roughly 2,250 TFLOP/s of dense BF16 compute. Datasheets often lead with the 2:4-sparsity figure, which is twice as high.

Q: Upper bound on single-stream decoding speed
A: Tokens per second $\lesssim$ memory bandwidth $\div$ bytes of weights read per token. A 14 GB model at 2 TB/s tops out near 140 tokens per second.

Q: Typical model FLOPs utilisation (MFU) in large training runs
A: Often 30 to 50% of the hardware's peak; 40% is a reasonable planning assumption.

Q: KV cache bytes per token
A: $2 \times \text{layers} \times \text{KV heads} \times \text{head dim} \times \text{bytes per value}$.

Q: Interconnect speeds, roughly
A: NVLink on H100: 900 GB/s per GPU. PCIe Gen5 x16: about 64 GB/s each way. An InfiniBand NDR port: 400 Gb/s, or 50 GB/s.

Q: Response-time thresholds for people
A: About 0.1 s feels instant, about 1 s keeps a user's flow of thought, and beyond about 10 s attention wanders. Streaming tokens keeps long LLM answers inside these limits.
