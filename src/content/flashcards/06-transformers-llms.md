---
id: transformers-llms
title: Transformers & LLMs
description: Attention, positions, scaling and post-training: the language-model essentials.
icon: MessagesSquare
---

Q: Scaled dot-product attention
A: $\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$.

Q: Why divide attention scores by $\sqrt{d_k}$?
A: Dot products of random $d_k$-dimensional vectors have variance proportional to $d_k$. Without scaling, large scores saturate the softmax and its gradients vanish.

Q: Cost of self-attention in sequence length $T$
A: $O(T^2 d)$ time, and $O(T^2)$ memory for the score matrix unless an IO-aware kernel like FlashAttention avoids storing it.

Q: The pre-norm transformer block
A: $x \leftarrow x + \text{Attn}(\text{Norm}(x))$, then $x \leftarrow x + \text{MLP}(\text{Norm}(x))$.

Q: Parameters per transformer block (model dimension $d$, MLP width $4d$)
A: About $12d^2$: $4d^2$ for the attention projections and $8d^2$ for the MLP.

Q: Training and inference FLOPs per token
A: Training: about $6N$ for $N$ parameters (forward plus backward). Inference: about $2N$ per generated token, plus attention.

Q: The KV cache
A: During generation, store each layer's keys and values for past tokens so each new token needs only its own projections. Size $= 2 \times$ layers $\times$ KV heads $\times$ head dim $\times$ tokens $\times$ bytes.

Q: Multi-query and grouped-query attention
A: Query heads share fewer key–value heads (one in MQA, a few groups in GQA), shrinking the KV cache several-fold with little quality loss.

Q: Rotary position embeddings (RoPE)
A: Rotate queries and keys by angles proportional to position, so attention scores depend only on relative offsets. Used by most open LLMs.

Q: Byte-pair encoding
A: Start from characters or bytes and repeatedly merge the most frequent adjacent pair into a new token until the vocabulary reaches its target size.

Q: The Chinchilla rule of thumb
A: For compute-optimal training, use about 20 tokens per parameter, scaling model size and data together. Deployed models are often trained far longer, because smaller models are cheaper to serve.

Q: Perplexity
A: $\exp(\text{average cross-entropy per token})$: the effective number of equally likely choices the model is torn between.

Q: The LLM post-training pipeline
A: Supervised fine-tuning on demonstrations, then preference optimisation (RLHF or DPO), often followed by RL with verifiable rewards for reasoning.

Q: RLHF in three steps
A: SFT; train a reward model on human preference comparisons (Bradley–Terry); optimise the policy against it with PPO and a KL penalty to the SFT model.

Q: DPO's key idea
A: The optimal KL-regularised policy implies a reward of $\beta\log\frac{\pi}{\pi_{\text{ref}}}$, so preference pairs can train the policy directly with a logistic loss: no reward model, no RL loop.

Q: Mixture of experts
A: Replace each MLP with many experts and a router that sends each token to the top $k$. Compute follows the active parameters; memory follows the total parameters.
