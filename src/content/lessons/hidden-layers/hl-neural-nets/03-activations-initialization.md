---
id: activations-initialization
title: Activations and Initialisation
summary: Sigmoid, tanh, ReLU, GELU and friends, why gradients vanish or explode in deep networks, and the Xavier and He initialisations that keep signals steady.
minutes: 18
xp: 70
tags: activations, initialisation, vanishing gradients
---

Two small choices decide whether a deep network trains at all: the activation function, and the scale of the initial random weights. Get them wrong and the gradients in early layers shrink to nothing (or blow up), and training stalls.

## The activation zoo

| Activation | Formula | Notes |
|---|---|---|
| Sigmoid | $\frac{1}{1 + e^{-z}}$ | Saturates at both ends; derivative at most 0.25. Now used mainly for gates and binary outputs |
| tanh | $\tanh z$ | Zero-centred, derivative at most 1, still saturates |
| ReLU | $\max(0, z)$ | Cheap, no saturation for $z > 0$; units can "die" if stuck below 0 |
| Leaky ReLU | $\max(\alpha z, z)$ | A small slope for $z < 0$ keeps units alive |
| GELU | $z\,\Phi(z)$ | Smooth ReLU variant used in BERT and GPT-style transformers |
| SiLU / Swish | $z\,\sigma(z)$ | Smooth; used in many recent models, and inside SwiGLU layers |

ReLU-family activations made deep networks practical because their gradient is exactly 1 on the active side: a signal passing back through many layers isn't repeatedly shrunk.

## Vanishing and exploding gradients

Backprop multiplies one factor per layer. Roughly, the gradient reaching layer 1 of an $L$-layer network scales like a product of $L$ terms, each involving a weight scale and an activation derivative. If the typical factor is below 1, gradients **vanish** exponentially with depth; above 1, they **explode**. With sigmoids, the derivative is at most $\frac14$, so twenty layers can shrink gradients by a factor of $4^{-20} \approx 10^{-12}$.

:::widget vanishing-gradients
{"depth": 20, "activation": "sigmoid", "init": "xavier"}
:::

## Initialisation that preserves variance

The cure is to choose the initial weight scale so each layer keeps the variance of its activations (and of the gradients flowing back) roughly constant. For a layer with $n_{\text{in}}$ inputs and $n_{\text{out}}$ outputs:

- **Xavier/Glorot** (for tanh and sigmoid-like units): $\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$.
- **He/Kaiming** (for ReLU): $\text{Var}(W) = \frac{2}{n_{\text{in}}}$. The factor 2 compensates for ReLU zeroing half its inputs.

Biases usually start at zero. Never initialise all weights to the **same** value: every unit in a layer would then compute the same thing and receive the same gradient forever. Random initialisation breaks that symmetry.

## The rest of the toolkit

Initialisation gets training started. Three more ideas keep very deep networks healthy, and they're the subject of the next lessons and the transformer lessons:

- **Normalisation layers** (batch norm, layer norm) re-standardise activations inside the network.
- **Residual connections** ($x + f(x)$) give gradients a direct path back through the network, so even networks with hundreds of layers train.
- **Gradient clipping** caps the gradient norm, so one bad batch can't blow up the weights.

:::exercise
id: nn-init-activations
title: Activations and He initialisation
--- prompt
Write three functions. `relu(z)` and `gelu(z)` apply the activations, with the tanh approximation for GELU:

$$\text{gelu}(z) \approx 0.5z\left(1 + \tanh\left[\sqrt{2/\pi}\,(z + 0.044715z^3)\right]\right)$$

`he_init(fan_in, fan_out, rng)` returns a `(fan_in, fan_out)` weight matrix drawn from a normal distribution with standard deviation $\sqrt{2/\text{fan\_in}}$, using `rng.normal`.
--- starter
import numpy as np

def relu(z):
    return z

def gelu(z):
    return z

def he_init(fan_in, fan_out, rng):
    return rng.normal(0, 1, (fan_in, fan_out))
--- solution
import numpy as np

def relu(z):
    return np.maximum(0, z)

def gelu(z):
    z = np.asarray(z, dtype=float)
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))

def he_init(fan_in, fan_out, rng):
    return rng.normal(0, np.sqrt(2 / fan_in), (fan_in, fan_out))
--- tests
import numpy as np
assert list(relu(np.array([-2.0, 0.0, 3.0]))) == [0.0, 0.0, 3.0], "ReLU zeroes negatives"
assert abs(gelu(np.array([1.0]))[0] - 0.8412) < 1e-3, "GELU(1) ≈ 0.841"
assert abs(gelu(np.array([-3.0]))[0]) < 0.01, "GELU is close to 0 for large negative inputs"
rng = np.random.default_rng(0)
W = he_init(512, 256, rng)
assert W.shape == (512, 256), "Shape (fan_in, fan_out)"
assert abs(W.std() - np.sqrt(2 / 512)) < 0.002, "Standard deviation should be sqrt(2 / fan_in)"
x = rng.normal(size=(1000, 512))
h = x
for _ in range(10):
    h = relu(h @ he_init(512, 512, rng))
ratio = np.mean(h ** 2) / np.mean(x ** 2)
assert 0.3 < ratio < 3, f"Through 10 He-initialised ReLU layers, the mean square should stay roughly constant (ratio {ratio:.2f})"
--- hint
`np.maximum(0, z)`; for GELU, follow the formula exactly; for He, `rng.normal(0, np.sqrt(2 / fan_in), (fan_in, fan_out))`.
:::

:::quiz
Q: What is the maximum value of the sigmoid's derivative?
= 0.25
E: σ'(z) = σ(z)(1 − σ(z)), largest at z = 0 where it is 0.5 × 0.5 = 0.25.

Q: Why did ReLU help deep networks train?
+ Its gradient is exactly 1 for positive inputs
- It is bounded between 0 and 1, so activations stay small
- It has no parameters, unlike the sigmoid and tanh functions
E: Saturating activations shrink gradients at every layer; ReLU doesn't on its active side.

Q: What goes wrong if every weight in a layer starts at the same value?
+ All its units learn exactly the same thing
- The network trains faster at first, but then overfits its training data
- Nothing, as long as the value is small
E: They compute the same output and get identical gradients. Random initialisation is needed to break the symmetry between units.

Q: With He initialisation, what is the weight variance for a layer with 256 inputs?
= 2/256
E: Var(W) = 2 / n_in = 2/256 ≈ 0.0078.
:::
