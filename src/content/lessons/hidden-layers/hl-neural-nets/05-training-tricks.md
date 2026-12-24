---
id: training-tricks
title: Normalisation, Dropout and Training Tricks
summary: Batch norm and layer norm, dropout, residual connections, gradient clipping and mixed precision, the toolkit that makes deep networks train reliably.
minutes: 20
xp: 80
tags: batch norm, layer norm, dropout, residual connections
---

A modern network isn't just layers and an optimiser. A handful of tricks, each simple, make the difference between a network that trains smoothly and one that diverges, overfits or crawls. You'll find every one of them inside a transformer.

## Batch normalisation

Batch norm standardises each feature across the **mini-batch**, then rescales it with learned parameters:

$$\hat x = \frac{x - \mu_{\text{batch}}}{\sqrt{\sigma^2_{\text{batch}} + \epsilon}}, \qquad y = \gamma\hat x + \beta.$$

It allows much higher learning rates and made very deep convolutional networks practical. Two catches: during **inference** it uses running averages of the mean and variance collected in training (so you must switch the model to evaluation mode), and it behaves poorly with tiny batches.

## Layer normalisation

Layer norm standardises across the **features of each example** instead of across the batch. It doesn't depend on the batch, so it works for any batch size and for sequences. It's the standard choice in transformers, often in the cheaper **RMSNorm** form, which only rescales by the root-mean-square with no mean subtraction.

## Dropout

During training, zero each activation with probability $p$ and scale the survivors by $\frac{1}{1 - p}$ ("inverted dropout"), so expected values don't change. At inference, use every unit with no scaling. Dropout stops units from co-adapting and acts like training a huge ensemble of thinned networks. Typical rates are 0.1–0.5. Large language models trained on enormous data often use little or none.

## Residual connections

Instead of $y = f(x)$, compute $y = x + f(x)$. The layer only has to learn a correction to its input, and gradients get a shortcut straight back through the identity path. Residual networks made 100+ layer models trainable in 2015, and every transformer block is built around two residual connections.

## Gradient clipping

Rescale the gradient whenever its norm exceeds a threshold (often 1.0):

$$g \leftarrow g \cdot \min\left(1, \frac{c}{\lVert g\rVert}\right).$$

One bad batch can no longer launch the weights into a region the model never recovers from. It's standard for RNNs and transformers.

## Mixed precision

Running most of the computation in 16-bit floats (bf16 or fp16) roughly halves memory and can make the matrix multiplies several times faster on modern GPUs. Numerically sensitive parts (the optimiser's master weights, some reductions) stay in fp32. With fp16 you also need **loss scaling** to stop small gradients from underflowing; bf16 has fp32's range, so it usually doesn't. The Training at Scale module covers this in depth.

:::callout tip Train mode versus eval mode
Dropout and batch norm behave differently in training and inference. Forgetting `model.eval()` before validating gives noisy, pessimistic numbers, and it's one of the conditions in the Training Run Doctor game.
:::

:::exercise
id: nn-layernorm-dropout
title: Layer norm and inverted dropout
--- prompt
Write `layer_norm(x, gamma, beta, eps=1e-5)` that normalises each **row** of `x` (shape `(n, d)`) to mean 0 and variance 1 (use the biased variance), then applies `gamma * x_hat + beta`. Then write `dropout(x, p, rng, training=True)`: in training, keep each entry with probability `1 − p` (use `rng.random(x.shape) >= p` for the mask) and scale the kept entries by `1 / (1 − p)`; when not training, return `x` unchanged.
--- starter
import numpy as np

def layer_norm(x, gamma, beta, eps=1e-5):
    return x

def dropout(x, p, rng, training=True):
    return x
--- solution
import numpy as np

def layer_norm(x, gamma, beta, eps=1e-5):
    x = np.asarray(x, dtype=float)
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

def dropout(x, p, rng, training=True):
    if not training or p == 0:
        return x
    mask = rng.random(x.shape) >= p
    return x * mask / (1 - p)
--- tests
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(3.0, 5.0, (4, 16))
y = layer_norm(x, np.ones(16), np.zeros(16))
assert np.allclose(y.mean(axis=1), 0, atol=1e-7) and np.allclose(y.var(axis=1), 1, atol=1e-3), "Each row should have mean 0 and variance 1"
g, b = np.full(16, 2.0), np.full(16, 0.5)
assert np.allclose(layer_norm(x, g, b), 2 * y + 0.5), "Then scale by gamma and shift by beta"
big = np.ones((2000, 50))
d = dropout(big, 0.2, np.random.default_rng(1))
assert abs(d.mean() - 1.0) < 0.01, "Inverted dropout keeps the expected value unchanged"
assert abs((d == 0).mean() - 0.2) < 0.01, "About 20% of entries should be zeroed"
assert np.array_equal(dropout(x, 0.5, rng, training=False), x), "At inference, dropout does nothing"
--- hint
Normalise along `axis=-1` with `keepdims=True`. For dropout, multiply by the boolean mask and divide by `1 - p`.
:::

:::quiz
Q: What does batch normalisation use at inference time instead of batch statistics?
+ Running averages from training
- The statistics of the test batch, as in training
- Nothing; it is removed
E: They average each training batch's mean and variance. Batch statistics would make predictions depend on which other examples are in the batch.

Q: Why do transformers use layer norm rather than batch norm?
+ It works for any batch size or sequence length
- Layer norm has no learnable parameters to store or update
- Batch norm is too slow on GPUs, which have to wait for each batch
E: Its statistics don't depend on the other examples in the batch.

Q: With inverted dropout at p = 0.25, what factor are the kept activations multiplied by during training?
= 4/3
E: 1 / (1 − 0.25) = 4/3 ≈ 1.333, which keeps each activation's expected value unchanged.

Q: What does a residual connection y = x + f(x) provide? (Select all that apply.)
+ A direct path for gradients back through the network
+ The layer only needs to learn a correction to its input
- A guarantee against overfitting
E: Residuals make very deep networks trainable; they don't regularise by themselves.
:::
