---
topic: llms
---

:::problem
id: llm-attention-scaling
title: Doubling the Context
difficulty: 1
tags: attention, complexity
answer: 4
tolerance: 0
source: Classic
--- prompt
You double a transformer's context length from 4k to 8k tokens. By what factor does the size of each attention score matrix grow?
--- hint
Each head computes a score for every pair of positions.
--- solution
The score matrix is $T \times T$, so doubling $T$ quadruples it. That quadratic growth is why long contexts are expensive and why exact attention kernels like FlashAttention avoid ever writing the full matrix to GPU memory.
:::

:::problem
id: llm-kv-cache-size
title: Size of the KV Cache
difficulty: 2
tags: kv cache, memory, inference
answer: 2*32*8*128*2*8192/2^30
tolerance: 0.5%
source: AIMLify
--- prompt
A model has 32 layers and uses grouped-query attention with 8 key–value heads of dimension 128. Keys and values are stored in 16-bit precision. How many GiB does the KV cache take for one sequence of 8,192 tokens?
--- hint
Per token, each layer stores a key and a value vector for each KV head.
--- solution
Per token: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes. For 8,192 tokens: $2^{30}$ bytes $= 1$ GiB. With 32 sequences in a batch that's 32 GiB, often more than the weights, which is why KV-cache management dominates LLM serving.
:::

:::problem
id: llm-int4-memory
title: Quantising a 7B Model
difficulty: 1
tags: quantisation, memory
answer: 7e9*0.5/1e9
tolerance: 0.5%
source: AIMLify
--- prompt
How many gigabytes ($10^9$ bytes) do the weights of a 7-billion-parameter model take at 4 bits per parameter (ignoring the small overhead of scales)?
--- hint
4 bits is half a byte.
--- solution
$7 \times 10^9 \times 0.5 = 3.5$ GB, compared with 14 GB in 16-bit. Quantisation is what lets 7B-class models run on laptops and phones.
:::

:::problem
id: llm-training-flops
title: Training Compute for a 7B Model
difficulty: 2
tags: compute, scaling, flops
answer: 6*7e9*2e12
tolerance: 1%
source: AIMLify
--- prompt
Using the $6ND$ rule, how many FLOPs does it take to train a 7-billion-parameter model on 2 trillion tokens?
--- hint
$C \approx 6 \times \text{parameters} \times \text{tokens}$.
--- solution
$6 \times 7 \times 10^9 \times 2 \times 10^{12} = 8.4 \times 10^{22}$ FLOPs. At 40% utilisation of GPUs delivering $10^{15}$ FLOP/s each, that's about $2.1 \times 10^8$ GPU-seconds, roughly 58,000 GPU-hours.
:::

:::problem
id: llm-perplexity
title: From Loss to Perplexity
difficulty: 1
tags: perplexity, cross-entropy
answer: exp(2)
tolerance: 0.5%
source: Classic
--- prompt
A language model's average cross-entropy on held-out text is 2.0 nats per token. What is its perplexity?
--- hint
Perplexity is the exponential of the average negative log-likelihood.
--- solution
$e^{2.0} \approx 7.39$. The model is, on average, as uncertain as if it were choosing uniformly among about 7.4 tokens at each step.
:::

:::problem
id: llm-temperature-zero
title: Temperature Near Zero
difficulty: 1
tags: decoding, temperature
source: Classic
--- prompt
What happens to sampling as the temperature approaches zero?
--- choices
+ It approaches greedy decoding: the most likely token is almost always chosen
- It approaches uniform random sampling
- The model stops generating
- Top-p sampling is automatically enabled
--- hint
Dividing logits by a tiny number exaggerates their differences.
--- solution
Logits divided by $T \to 0$ make the softmax put essentially all its mass on the largest logit, so sampling becomes greedy. That's good for deterministic tasks like extraction, but in open-ended generation it can cause repetition loops.
:::

:::problem
id: llm-top-p-count
title: How Many Tokens Survive Top-p?
difficulty: 1
tags: decoding, top-p
answer: 3
tolerance: 0
source: AIMLify
--- prompt
The next-token probabilities, sorted, are 0.5, 0.2, 0.15, 0.1 and 0.05. With top-p (nucleus) sampling at $p = 0.8$, how many tokens remain candidates?
--- hint
Keep the smallest set of top tokens whose probabilities sum to at least 0.8.
--- solution
$0.5 + 0.2 = 0.7 < 0.8$, and adding 0.15 gives $0.85 \ge 0.8$, so 3 tokens remain, renormalised to sum to 1.
:::

:::problem
id: llm-gqa-saving
title: Grouped-Query Attention Savings
difficulty: 1
tags: kv cache, gqa
answer: 4
tolerance: 0
source: AIMLify
--- prompt
A model has 32 query heads. Switching from standard multi-head attention to grouped-query attention with 8 key–value heads shrinks the KV cache by what factor?
--- hint
The cache stores keys and values only for the KV heads.
--- solution
The cache shrinks from 32 to 8 heads' worth of keys and values: a factor of 4. Groups of four query heads share each key–value head, with little loss in quality.
:::

:::problem
id: llm-lora-memory
title: Why LoRA Saves Memory
difficulty: 2
tags: fine-tuning, lora, memory
source: AIMLify
--- prompt
Fine-tuning a 7B model fully with Adam needs far more GPU memory than LoRA fine-tuning. What is the main reason?
--- choices
+ Full fine-tuning stores gradients and Adam states for all weights
- LoRA uses a smaller vocabulary, so the embedding table takes far less space
- LoRA doesn't need the base model's weights in memory during training
- Full fine-tuning uses longer sequences
--- hint
List what training stores per trainable parameter.
--- solution
Training stores, per trainable parameter, a gradient and (for Adam) two moment estimates, often in 32-bit precision: many times the size of the 16-bit weights themselves. LoRA freezes the base weights, so those extra states exist only for the tiny adapters. QLoRA goes further by also storing the frozen base weights in 4 bits.
:::

:::problem
id: llm-dpo-vs-rlhf
title: DPO versus RLHF
difficulty: 2
tags: post-training, dpo, rlhf
source: AIMLify
--- prompt
What does direct preference optimisation (DPO) remove compared with PPO-based RLHF?
--- choices
+ The separate reward model and the sampling-based RL loop
- The need for preference data
- The reference model
- The language model itself
--- hint
DPO trains on fixed preference pairs with a classification-style loss.
--- solution
DPO derives a loss directly on the policy from the same KL-regularised objective, so there's no reward model to train and no generation during training. It still needs preference pairs and a frozen reference model. The trade-off is that it learns offline from pairs that the current policy didn't generate.
:::

:::problem
id: llm-causal-mask
title: Why the Causal Mask?
difficulty: 1
tags: attention, masking, training
source: Classic
--- prompt
Why do decoder-only language models apply a causal mask during training?
--- choices
+ So each position can't see the tokens it must predict
- To speed up the softmax, which has half as many terms to sum
- To reduce the number of parameters in each attention layer
- To make attention bidirectional, as reading both ways helps
--- hint
What would happen if position 5 could see token 6 while predicting it?
--- solution
Without the mask, the model could copy the very token it's supposed to predict, learning nothing useful. The mask also makes training efficient: one forward pass yields a next-token prediction at every position of the sequence.
:::

:::problem
id: llm-rope-property
title: What RoPE Encodes
difficulty: 2
tags: positional encoding, rope
source: Su et al. (2021)
--- prompt
Rotary position embeddings rotate queries and keys by angles proportional to their positions. What property does this give the attention scores?
--- choices
+ They depend on the relative offset between two tokens, not their absolute positions
- They become independent of position entirely
- They only work for sequences shorter than 512 tokens
- They add a learned vector to each embedding
--- hint
Rotating $q$ by angle $m\theta$ and $k$ by $n\theta$ and taking a dot product...
--- solution
$\langle R_m q, R_n k\rangle = \langle q, R_{n-m}k\rangle$, so scores depend only on $n - m$. RoPE adds no parameters and is used by most open LLMs; rescaling its frequencies is the usual way to extend context length.
:::

:::problem
id: llm-kv-cache-70b
title: KV Cache for a 70B Model at Scale
difficulty: 4
tags: kv cache, serving, memory, gqa
answer: 2*80*8*128*2*8192*32/2^30
tolerance: 1%
source: AIMLify
--- prompt
A 70B model has 80 layers and uses grouped-query attention with 8 key–value heads of dimension 128, caching keys and values in 16-bit precision. You want to serve 32 concurrent conversations, each with an 8,192-token context. How many GiB ($2^{30}$ bytes) of KV cache is that?
--- hint
Per token: $2 \times \text{layers} \times \text{KV heads} \times \text{head dim} \times 2$ bytes.
--- solution
Per token: $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$ bytes (320 KiB). For $8{,}192 \times 32 = 262{,}144$ tokens: $327{,}680 \times 262{,}144 = 80 \times 2^{30}$ bytes, exactly **80 GiB**.

Add about 140 GB of 16-bit weights and you need well over 200 GB of GPU memory, so at least three or four 80 GB GPUs. Without grouped-query attention (64 KV heads instead of 8), the cache would be 640 GiB, which is why GQA, paged KV caches and KV quantisation matter so much for serving.
:::
