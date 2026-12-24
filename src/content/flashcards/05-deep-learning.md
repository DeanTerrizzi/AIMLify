---
id: deep-learning
title: Deep Learning
description: Backprop, initialisation, normalisation, optimisers and architectures.
icon: Network
---

Q: Why do neural networks need nonlinear activations?
A: Without them, any stack of linear layers collapses into a single linear map, no matter how deep.

Q: Vanishing gradients: cause and fixes
A: Gradients shrink as they're multiplied through many layers (sigmoid and tanh derivatives are below 1). Fixes: ReLU-family activations, careful initialisation, residual connections, normalisation.

Q: Xavier (Glorot) versus He initialisation
A: Xavier: variance $\frac{2}{\text{fan in} + \text{fan out}}$, for tanh and sigmoid. He: variance $\frac{2}{\text{fan in}}$, for ReLU. Both keep activation variance stable across layers.

Q: Batch normalisation versus layer normalisation
A: BatchNorm normalises each feature across the batch and needs running averages at inference. LayerNorm normalises across features within each example, so it's independent of the batch: the transformer standard.

Q: Dropout
A: Zeroes each activation with probability $p$ during training and scales the survivors by $1/(1 - p)$ (inverted dropout), so units can't rely on each other. Turned off at inference.

Q: Adam in one sentence
A: Momentum on the gradient (first moment) plus per-parameter step sizes from the running mean of squared gradients (second moment), with bias correction for the early steps.

Q: Adam versus AdamW
A: AdamW decouples weight decay from the gradient-based update, so decay isn't distorted by Adam's per-parameter scaling. It's the default for transformers.

Q: Why use learning-rate warmup?
A: Early on, Adam's statistics are unreliable and the weights are random, so large steps can destabilise training. Ramping the rate up over the first steps prevents that.

Q: Residual connection
A: $y = x + F(x)$: each block learns an update rather than a whole new representation, and gradients get an identity path, which makes very deep networks trainable.

Q: Convolution output size
A: $\left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$ for input size $n$, padding $p$, kernel $k$ and stride $s$.

Q: Parameters in a convolution layer
A: $k_h \times k_w \times C_{\text{in}} \times C_{\text{out}}$ (plus $C_{\text{out}}$ biases), independent of the image size, thanks to weight sharing.

Q: Why did LSTMs and GRUs improve on plain RNNs?
A: Gates control what the cell state keeps, forgets and outputs, so gradients flow over longer spans and the network retains long-range information.

Q: Transfer learning
A: Start from a model pretrained on a large dataset and fine-tune it (or just a new head) on your task. It usually beats training from scratch when your data is limited.

Q: The first debugging step for a new training pipeline
A: Overfit one small batch. If the loss can't approach zero, there's a bug: labels, the loss function, gradient flow or the learning rate.

Q: Gradient clipping
A: Rescale the gradient when its global norm exceeds a threshold, preventing exploding updates. Standard in RNN and transformer training.
