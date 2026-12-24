---
id: optimizers
title: "Optimisers: SGD, Momentum and Adam"
summary: How momentum smooths the path, how adaptive methods scale each parameter's step, why Adam became the default, and the learning-rate schedules that go with it.
minutes: 20
xp: 80
tags: optimisers, adam, momentum, learning rate
---

Plain gradient descent struggles in exactly the situations deep learning creates: narrow valleys, plateaus, saddle points and noisy mini-batch gradients. Modern optimisers fix those problems with two ideas, **momentum** and **adaptive step sizes**, and Adam combines both.

## Momentum

Keep a running velocity that accumulates gradients:

$$v_t = \beta v_{t-1} + g_t, \qquad w_t = w_{t-1} - \eta\, v_t,$$

with $\beta \approx 0.9$. Like a heavy ball rolling downhill, momentum builds speed along directions where gradients agree and cancels out zig-zags where they flip sign. In a narrow valley that's exactly what you want. **Nesterov momentum** evaluates the gradient at the look-ahead point, which often helps a little.

## Adaptive step sizes: RMSProp

Different parameters need different step sizes: rarely active features get small gradients, and steep directions get huge ones. RMSProp divides each parameter's step by a running root-mean-square of its recent gradients:

$$s_t = \rho\, s_{t-1} + (1 - \rho)\,g_t^2, \qquad w_t = w_{t-1} - \frac{\eta}{\sqrt{s_t} + \epsilon}\,g_t.$$

Steep directions get damped, shallow ones get boosted.

## Adam

**Adam** (adaptive moment estimation) keeps both a momentum-style average of gradients and an RMSProp-style average of their squares, and corrects both for starting at zero:

$$\begin{aligned} m_t &= \beta_1 m_{t-1} + (1 - \beta_1)\, g_t \\ v_t &= \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 \end{aligned}$$

$$\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}$$

$$w_t = w_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}$$

Defaults: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. Without bias correction, the early steps would be several times too *large*. Both averages start at zero, but $v$ catches up far more slowly than $m$, so each step would be divided by a number that's much too small.

:::widget optimizers
{"surface": "valley"}
:::

## AdamW and weight decay

Adding an L2 penalty to the loss interacts badly with Adam's per-parameter scaling. **AdamW** applies weight decay directly to the weights, $w \leftarrow w - \eta\lambda w$, separately from the adaptive update. AdamW is the standard optimiser for training transformers.

## Learning-rate schedules

The best learning rate changes during training. A large rate makes fast progress early; a small one settles into a minimum at the end. Common schedules:

- **Warmup**: ramp the rate up linearly over the first few hundred or thousand steps. Adam's statistics are unreliable at first, and transformers often diverge without warmup.
- **Cosine decay**: after warmup, follow half a cosine wave down to near zero.
- **Step decay**: divide the rate by 10 at fixed epochs. This is classic in vision.

SGD with momentum and a good schedule still wins in some vision settings; Adam-family optimisers dominate language models and most new work.

:::exercise
id: nn-adam-step
title: Implement Adam
--- prompt
Write `adam_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8)` that performs one Adam update and returns the new `(w, m, v)`. `t` is the step number, starting at 1. Then write `minimise(grad_fn, w0, steps, lr)` that runs Adam from `w0` and returns the final weights.
--- starter
import numpy as np

def adam_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    return w - lr * g, m, v

def minimise(grad_fn, w0, steps=1000, lr=0.01):
    return np.asarray(w0, dtype=float)
--- solution
import numpy as np

def adam_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps), m, v

def minimise(grad_fn, w0, steps=1000, lr=0.01):
    w = np.asarray(w0, dtype=float).copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    for t in range(1, steps + 1):
        w, m, v = adam_step(w, grad_fn(w), m, v, t, lr)
    return w
--- tests
import numpy as np
w, m, v = adam_step(np.array([1.0, -2.0]), np.array([0.5, -4.0]), np.zeros(2), np.zeros(2), t=1, lr=0.1)
assert np.allclose(w, [0.9, -1.9], atol=1e-6), "With bias correction, Adam's first step has size lr in every coordinate"
assert np.allclose(m, [0.05, -0.4]) and np.allclose(v, [0.00025, 0.016]), "Check the moment updates"
grad = lambda w: np.array([2 * (w[0] - 3), 20 * (w[1] + 1)])
w = minimise(grad, [0.0, 0.0], steps=3000, lr=0.05)
assert np.allclose(w, [3, -1], atol=1e-3), "Adam should find the minimum of this narrow bowl at (3, −1)"
assert np.allclose(minimise(grad, [0.0, 0.0], steps=1, lr=0.05), [0.05, -0.05], atol=1e-6), "Count the steps from t = 1, so that the first one has size lr"
--- hint
Update m and v, bias-correct both with `1 - b ** t`, then step by `lr * m_hat / (sqrt(v_hat) + eps)`.
:::

:::quiz
Q: What problem does momentum mainly address?
+ Zig-zagging in narrow valleys
- Choosing the batch size for each step
- Overfitting, by adding noise to the steps
E: The velocity accumulates consistent directions and averages out oscillating ones. It also speeds up progress on plateaus.

Q: Why does Adam need bias correction?
+ Its moment estimates start at zero
- Because gradients computed on a small batch are always biased
- To prevent overfitting
E: Starting there biases them towards zero early in training. Dividing by 1 − βᵗ removes that bias.

Q: On Adam's first step with bias correction, roughly how big is the update in each coordinate (ignoring ε)?
+ About the learning rate, whatever the gradient's size
- The gradient times the learning rate
- Zero
E: m̂₁ = g and v̂₁ = g², so the step is η·g/|g| = ±η.

Q: What does AdamW change compared with Adam plus an L2 penalty?
+ It applies weight decay directly to the weights
- It removes momentum, which works badly with a penalty
- It uses a different learning rate for each layer
E: The decay no longer passes through the adaptive gradient scaling. Decoupled weight decay behaves more like true regularisation under adaptive scaling.
:::
