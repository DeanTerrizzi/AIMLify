---
topic: napkin
---

:::problem
id: napkin-70b-weights
title: Weights of a 70B Model
difficulty: 1
tags: memory, inference
answer: 140
tolerance: 1%
source: AIMLify
--- prompt
How many gigabytes do the weights of a 70-billion-parameter model take in 16-bit precision?
--- hint
16 bits is 2 bytes per parameter.
--- solution
$70 \times 10^9 \times 2 = 140$ GB. Add the KV cache and activations on top when sizing a deployment.
:::

:::problem
id: napkin-70b-gpus
title: GPUs Just for the Weights
difficulty: 1
tags: memory, gpus, inference
answer: 2
tolerance: 0
source: AIMLify
--- prompt
What is the minimum number of 80 GB GPUs needed just to hold the 140 GB of 16-bit weights of a 70B model?
--- hint
Round up.
--- solution
$\lceil 140/80 \rceil = 2$. In practice you'd use more (often 4 or 8) to leave room for the KV cache and to get more memory bandwidth for faster decoding.
:::

:::problem
id: napkin-adam-memory
title: Training Memory with Adam
difficulty: 2
tags: memory, training, optimisers
answer: 7e9*16/1e9
tolerance: 1%
source: AIMLify
--- prompt
Mixed-precision training with Adam typically needs about 16 bytes per parameter (16-bit weights and gradients, plus 32-bit master weights and two 32-bit moment estimates), before activations. How many gigabytes is that for a 7B model?
--- hint
Multiply parameters by bytes per parameter.
--- solution
$7 \times 10^9 \times 16 = 112$ GB, more than one 80 GB GPU holds even before activations. That's why sharded optimisers (ZeRO, FSDP) and parameter-efficient methods like LoRA matter.
:::

:::problem
id: napkin-training-flops
title: Compute for a Small Model
difficulty: 1
tags: compute, flops, training
answer: 6*1e9*20e9
tolerance: 1%
source: AIMLify
--- prompt
How many FLOPs does it take to train a 1-billion-parameter model on 20 billion tokens, using $C \approx 6ND$?
--- hint
Multiply 6 by the parameters and the tokens.
--- solution
$6 \times 10^9 \times 2 \times 10^{10} = 1.2 \times 10^{20}$ FLOPs.
:::

:::problem
id: napkin-training-time
title: How Long Will It Train?
difficulty: 2
tags: compute, mfu, time
answer: 1.2e20/(8*1e15*0.4)/3600
tolerance: 2%
source: AIMLify
--- prompt
A run needs $1.2 \times 10^{20}$ FLOPs. You have 8 GPUs, each with a peak of $10^{15}$ FLOP/s, and expect 40% model FLOPs utilisation. How many hours will it take?
--- hint
Effective throughput $= 8 \times 10^{15} \times 0.4$ FLOP/s.
--- solution
$1.2 \times 10^{20} / (3.2 \times 10^{15}) = 37{,}500$ seconds $\approx 10.4$ hours.
:::

:::problem
id: napkin-decode-speed
title: Memory-Bound Decoding
difficulty: 2
tags: inference, bandwidth, latency
answer: 2e12/14e9
tolerance: 2%
source: AIMLify
--- prompt
At batch size 1, generating each token requires reading all the weights from GPU memory once. A 7B model in 16-bit precision (14 GB) runs on a GPU with 2 TB/s of memory bandwidth. What is the upper bound on tokens per second?
--- hint
Time per token is at least bytes read divided by bandwidth.
--- solution
$2 \times 10^{12} / (14 \times 10^9) \approx 143$ tokens per second at best. Single-stream decoding is limited by bandwidth, not FLOPs, which is why batching, quantisation and speculative decoding speed it up.
:::

:::problem
id: napkin-kv-per-token
title: KV Cache per Token
difficulty: 2
tags: kv cache, memory
answer: 32*2*4096*2/2^20
tolerance: 0.5%
source: AIMLify
--- prompt
A model with 32 layers and model dimension 4,096 uses standard multi-head attention, so each layer caches a key and a value vector of size 4,096 per token, in 16-bit precision. How many MiB ($2^{20}$ bytes) of KV cache does each token need?
--- hint
Per token: layers × 2 (K and V) × dimension × 2 bytes.
--- solution
$32 \times 2 \times 4096 \times 2 = 524{,}288$ bytes $= 0.5$ MiB per token. A 4,096-token context then needs 2 GiB per sequence, which grouped-query attention would cut several-fold.
:::

:::problem
id: napkin-dataset-size
title: How Big Is a Trillion Tokens?
difficulty: 1
tags: data, storage
answer: 1e12*4/1e12
tolerance: 1%
source: AIMLify
--- prompt
English text averages roughly 4 bytes (characters) per token. About how many terabytes of raw text is 1 trillion tokens?
--- hint
Multiply tokens by bytes per token.
--- solution
$10^{12} \times 4 = 4 \times 10^{12}$ bytes, about 4 TB of text. Compressed it's smaller, but the crawled data before filtering and deduplication is often many times larger.
:::

:::problem
id: napkin-embedding-table
title: The Embedding Matrix
difficulty: 1
tags: parameters, memory, embeddings
answer: 50000*4096*2/1e6
tolerance: 1%
source: AIMLify
--- prompt
A model has a 50,000-token vocabulary and model dimension 4,096. How many megabytes ($10^6$ bytes) does its token embedding matrix take in 16-bit precision?
--- hint
One row of 4,096 numbers per token.
--- solution
$50{,}000 \times 4{,}096 \times 2 \approx 410$ MB, about 205 million parameters: a noticeable share of a small model, which is one reason input and output embeddings are often tied.
:::

:::problem
id: napkin-allreduce
title: Time to All-Reduce Gradients
difficulty: 3
tags: distributed training, networking
answer: 2*14/50
tolerance: 2%
source: AIMLify
--- prompt
Data-parallel training of a 7B model all-reduces 14 GB of 16-bit gradients each step. A ring all-reduce sends and receives about twice the data size per GPU, and each GPU's link carries 50 GB/s. Ignoring overlap with computation, how many seconds does the all-reduce take per step?
--- hint
Data moved per GPU $\approx 2 \times 14$ GB.
--- solution
$2 \times 14 / 50 = 0.56$ seconds per step. If the computation per step takes about a second, communication is a big overhead, which is why frameworks overlap it with the backward pass and why fast interconnects matter.
:::

:::problem
id: napkin-chat-qps
title: A Chatbot's Traffic
difficulty: 1
tags: traffic, capacity
answer: 1e6*5/86400
tolerance: 2%
source: AIMLify
--- prompt
A chatbot has 1 million daily users who send 5 messages each per day on average. How many requests per second is that on average?
--- hint
Divide daily requests by 86,400.
--- solution
$5 \times 10^6 / 86{,}400 \approx 58$ requests per second on average. Traffic is uneven through the day, so provision for a peak several times higher, and remember each request may run for many seconds while streaming.
:::

:::problem
id: napkin-70b-training-days
title: How Long to Train a 70B Model?
difficulty: 4
tags: training, compute, mfu, cluster
answer: 6*70e9*2e12/(2048*312e12*0.5)/86400
tolerance: 3%
source: AIMLify
--- prompt
You train a 70-billion-parameter model on 2 trillion tokens using 2,048 A100 GPUs, each with a peak of 312 TFLOP/s in BF16, at 50% model FLOPs utilisation. Using $C \approx 6ND$, roughly how many **days** does training take?
--- hint
Total FLOPs $= 6 \times 70 \times 10^9 \times 2 \times 10^{12}$. Cluster throughput $= 2048 \times 312 \times 10^{12} \times 0.5$ FLOP/s.
--- solution
$C = 6 \times 7 \times 10^{10} \times 2 \times 10^{12} = 8.4 \times 10^{23}$ FLOPs. The cluster delivers $2048 \times 3.12 \times 10^{14} \times 0.5 \approx 3.19 \times 10^{17}$ FLOP/s, so training takes $8.4 \times 10^{23} / 3.19 \times 10^{17} \approx 2.63 \times 10^6$ seconds, about **30 days**.

That's about 1.5 million GPU-hours. Meta reported roughly 1.7 million A100 GPU-hours for its 70B Llama 2 model, consistent with this estimate at slightly lower utilisation. Estimates like this, before any code is written, are a staple of research and infrastructure interviews.
:::
