---
id: feature-learning-mup
title: Feature Learning and the Maximal Update Parameterisation
summary: How to scale a network up without losing feature learning or retuning everything. Parameterisations as choices of initialisation, multiplier and learning rate per layer, a one-step calculation that separates the standard, NTK and maximal update (μP) parameterisations, mean-field theory, hyperparameter transfer from small to large models, depth scaling, and the lazy-to-rich transition behind grokking.
minutes: 30
xp: 140
tags: mup, feature learning, hyperparameter transfer, mean-field, scaling, learning theory
added: 0.5.0
---

The previous lesson showed that infinitely wide networks in the NTK parameterisation don't learn features. Real networks do, and their power depends on it. So how should a network be parameterised so that it keeps learning features at every width? The answer, the **maximal update parameterisation** (μP), also solves a practical problem: it lets you tune hyperparameters on a small model and reuse them on a model a hundred times larger. The Latent Space track promised a derivation; here it is.

## Parameterisations

For a network of width $n$, a **parameterisation** fixes three things for every layer, each as a power of $n$:
- the **initialisation** scale of its weights;
- a constant **multiplier** applied to its output;
- its **learning rate**.

Yang and Hu (2021) called these abc-parameterisations. Different choices are equivalent at any one width, since you can move factors between the multiplier, the initialisation and the learning rate, but they behave completely differently as $n$ grows. Three matter here:
- **Standard (SP)**: initial variance $1/\text{fan-in}$, no multiplier, one learning rate for every layer. This is what most code does by default.
- **NTK**: standard normal weights, with each layer's output divided by $\sqrt{\text{fan-in}}$.
- **μP**: designed so that every layer's features change by a width-independent amount on each step.

## A one-step calculation

Take a two-layer network on a fixed input $x$ of fixed dimension:

$$f(x) = \alpha \sum_{j=1}^n v_j\, \phi(h_j), \qquad h = Wx$$

Initialise $W$ with standard normal entries, so each pre-activation $h_j$ is of order 1, and draw $v_j$ with standard deviation $\sigma_v$. Take one gradient step on $\tfrac12(f - y)^2$ with learning rate $\eta$, and write $\chi = f - y$. Then:
- Updating $v$ moves each $v_j$ by $-\eta\chi\alpha\phi(h_j)$. That changes the output by about $-\eta\chi\alpha^2\sum_j \phi(h_j)^2$, which is of order $\eta\alpha^2 n$.
- Updating $W$ moves each pre-activation by $\Delta h_j = -\eta\chi\alpha v_j \phi'(h_j)\|x\|^2$, of order $\eta\alpha\sigma_v$. Through $v$, those $n$ changes move the output by order $\eta\alpha^2 n\sigma_v^2$.
- At initialisation, $f$ is a sum of $n$ random terms, of order $\alpha\sqrt n\,\sigma_v$.

We want the output to change by order 1 per step, neither exploding nor vanishing, and the features $h_j$ also to change by order 1. Plug in the three choices:

| | $\alpha$ | $\sigma_v$ | $\eta$ | Output change | Feature change |
|---|---|---|---|---|---|
| SP | $1$ | $1/\sqrt n$ | $\eta_0$ | $\propto n$: explodes | $\propto 1/\sqrt n$ |
| NTK | $1/\sqrt n$ | $1$ | $\eta_0$ | order 1 | $\propto 1/\sqrt n$: vanishes |
| μP | $1/n$ | $1$ | $\eta_0 n$ | order 1 | order 1 |

- **SP** with a fixed learning rate blows up as width grows, so the best learning rate must shrink, roughly like $1/n$. Then the features change even less. The best hyperparameters drift with width.
- **NTK** is stable, but each feature moves by $O(1/\sqrt n)$. In the limit, nothing is learned except the last layer's combination of fixed random features: the lazy regime.
- **μP** is the unique choice, up to the equivalences above, where both the output and every feature change by order 1. The learning rate grows with $n$ here only because of how this table splits the factors; other bookkeepings move the $n$ into the initialisation and multiplier.

## Mean-field theory and μP in deep networks

For two-layer networks, the $1/n$ output scaling is the **mean-field** regime. The hidden units behave like particles, and training moves their whole distribution as a gradient flow in the space of distributions (Mei and others, 2018; Chizat and Bach, 2018; Rotskoff and Vanden-Eijnden, 2018). The features genuinely change, and under some conditions the flow provably reaches a global minimum.

Extending this to deep networks is what Yang and Hu's *Tensor Programs IV* did: μP is the parameterisation in which every layer learns features maximally in the infinite-width limit. For Adam, which is what large models use, the μP rules reduce to a few changes from the standard setup (Yang and others, 2022):
- hidden weights: initial variance $1/\text{fan-in}$ as usual, but learning rate $\propto 1/\text{width}$;
- output weights: learning rate $\propto 1/\text{width}$, and initial variance $\propto 1/\text{width}^2$, or equivalently a $1/\text{width}$ output multiplier;
- input weights and biases: width-independent learning rates.

The open-source `mup` package applies these rules automatically, given a base width.

## Hyperparameter transfer

In μP, the training dynamics converge to a limit as width grows, so the **optimal hyperparameters converge too**. That's **μTransfer** (Yang and others, 2022): sweep the learning rate, initialisation scale and other settings on a narrow proxy model, then copy them to the wide model. Tuning a 40-million-parameter proxy, they trained a 6.7-billion-parameter GPT-3 that beat the published model of the same size, for a tuning cost of about 7% of one pretraining run. Cerebras-GPT and several other open model families used μP.

The transfer has limits:
- **Depth.** Making a network deeper changes the dynamics too. Scaling each residual branch by $1/\sqrt{\text{depth}}$, called depth-μP, extends transfer across depth (Yang and others, 2023; Bordelon and others, 2023).
- **Other axes.** Batch size, training length and weight decay need their own scaling rules. For AdamW, the product of learning rate, weight decay and number of steps sets a timescale that should be held fixed (Wang and Aitchison, 2024).
- **Numerics.** Variants such as unit-scaled μP (Blake and others, 2024) also keep activations in a range that suits low-precision formats.

## Lazy versus rich, and grokking

The output scale at initialisation interpolates between two regimes. A large scale gives **lazy** training, kernel-like and feature-free. A small one gives **rich** training, with feature learning (Woodworth and others, 2020; Geiger and others, 2020). The same dial helps explain **grokking** (Power and others, 2022). Some networks first memorise their training set, with no improvement on held-out data, and then, long after training accuracy hits 100%, suddenly generalise. Kumar and others (2024) showed that this can be a transition from lazy to rich dynamics: the network first fits the data with its initial features, and only later learns the features that generalise.

:::exercise
id: mup
title: Which parameterisation keeps learning features?
--- prompt
Measure the one-step scaling laws from the lesson. Implement:

- `one_step(param, n, seed=0, eta=0.5)` builds a width-`n` network $f = \alpha\sum_j v_j\tanh(h_j)$ with $h = Wx$, on the fixed input `X0` (defined in the starter) with target $y = 1$, takes one gradient step on $\tfrac12(f - y)^2$ updating both `W` and `v` simultaneously, and returns `(feature_change, output_change)`: the root-mean-square change in $h$ and the absolute change in $f$.
  - Draw `W_half` with shape `(n // 2, 3)` and then `v_half` with shape `(n // 2,)`, both standard normal, from `np.random.default_rng(seed)`. Use a **symmetric initialisation**: `W` stacks `W_half` twice and `v` is `v_half` followed by `-v_half`, so $f$ starts at exactly 0.
  - `'sp'`: $\alpha = 1$, $v$ scaled by $1/\sqrt n$, learning rate $\eta$. `'ntk'`: $\alpha = 1/\sqrt n$, learning rate $\eta$. `'mup'`: $\alpha = 1/n$, learning rate $\eta n$.
  - The gradients are $\partial f / \partial v_j = \alpha\tanh(h_j)$ and $\partial f / \partial W_j = \alpha v_j (1 - \tanh^2 h_j)\, x^\top$, each multiplied by $f - y$.
- `slope(ns, values)` returns the least-squares slope of $\log(\text{values})$ against $\log(\text{ns})$: the exponent in a power law.
--- starter
import numpy as np

X0 = np.array([1.0, -0.5, 0.25]) / np.linalg.norm([1.0, -0.5, 0.25])

def one_step(param, n, seed=0, eta=0.5):
    return 1.0, 1.0

def slope(ns, values):
    return 0.0
--- solution
import numpy as np

X0 = np.array([1.0, -0.5, 0.25]) / np.linalg.norm([1.0, -0.5, 0.25])

def one_step(param, n, seed=0, eta=0.5):
    rng = np.random.default_rng(seed)
    W_half = rng.normal(size=(n // 2, 3))
    v_half = rng.normal(size=n // 2)
    W = np.vstack([W_half, W_half])
    v = np.concatenate([v_half, -v_half])
    if param == 'sp':
        alpha, lr, v = 1.0, eta, v / np.sqrt(n)
    elif param == 'ntk':
        alpha, lr = 1 / np.sqrt(n), eta
    else:
        alpha, lr = 1 / n, eta * n
    h = W @ X0
    f = alpha * v @ np.tanh(h)
    chi = f - 1.0
    gv = chi * alpha * np.tanh(h)
    gW = chi * alpha * np.outer(v * (1 - np.tanh(h) ** 2), X0)
    W2, v2 = W - lr * gW, v - lr * gv
    h2 = W2 @ X0
    f2 = alpha * v2 @ np.tanh(h2)
    return float(np.sqrt(np.mean((h2 - h) ** 2))), float(abs(f2 - f))

def slope(ns, values):
    return float(np.polyfit(np.log(ns), np.log(values), 1)[0])
--- tests
import numpy as np
assert abs(slope([1, 10, 100], [3, 30, 300]) - 1) < 1e-9 and abs(slope([4, 16, 64], [1, 0.5, 0.25]) + 0.5) < 1e-9, "Slopes of power laws"
ns = [256, 1024, 4096, 16384]
def exponents(param):
    feats, outs = zip(*[one_step(param, n) for n in ns])
    return slope(ns, feats), slope(ns, outs), outs
sp_f, sp_o, sp_out = exponents('sp')
ntk_f, ntk_o, _ = exponents('ntk')
mup_f, mup_o, mup_out = exponents('mup')
assert abs(sp_o - 1) < 0.1 and sp_out[-1] > 100, f"Standard parameterisation: the output change grows like n (exponent {sp_o:.2f}) and is already {sp_out[-1]:.0f} at width 16,384"
assert abs(sp_f + 0.5) < 0.1, f"…while each feature moves like n^(−1/2) (exponent {sp_f:.2f})"
assert abs(ntk_o) < 0.1 and abs(ntk_f + 0.5) < 0.1, f"NTK: a stable output (exponent {ntk_o:.2f}) but vanishing feature change ({ntk_f:.2f}): lazy"
assert abs(mup_o) < 0.1 and abs(mup_f) < 0.1, f"μP: both stay order 1 at every width (exponents {mup_o:.2f}, {mup_f:.2f})"
assert 0.05 < mup_out[-1] < 2 and one_step('mup', 16384)[0] > 0.05, "and both are a sensible size"
assert one_step('ntk', 64, seed=3) != one_step('ntk', 64, seed=4), "Different seeds give different networks"
def numeric_step(param, n, seed=0, eta=0.5):
    rng = np.random.default_rng(seed)
    half_W, half_v = rng.normal(size=(n // 2, 3)), rng.normal(size=n // 2)
    theta = np.concatenate([np.vstack([half_W, half_W]).ravel(), half_v, -half_v])
    alpha, lr = {'sp': (1.0, eta), 'ntk': (n ** -0.5, eta), 'mup': (1 / n, eta * n)}[param]
    if param == 'sp':
        theta[3 * n:] /= np.sqrt(n)
    hidden = lambda t: t[:3 * n].reshape(n, 3) @ X0
    output = lambda t: alpha * t[3 * n:] @ np.tanh(hidden(t))
    loss = lambda t: 0.5 * (output(t) - 1) ** 2
    slopes = np.array([(loss(theta + d) - loss(theta - d)) / 2e-5 for d in 1e-5 * np.eye(4 * n)])
    new = theta - lr * slopes
    return np.sqrt(np.mean((hidden(new) - hidden(theta)) ** 2)), abs(output(new) - output(theta))
for param in ('sp', 'ntk', 'mup'):
    assert np.allclose(one_step(param, 8, seed=2), numeric_step(param, 8, seed=2), atol=1e-6), f"{param}: your step should match one along a numerical gradient"
--- hint
Stack the halves with `np.vstack([W_half, W_half])` and `np.concatenate([v_half, -v_half])`. The gradient for W is an outer product: `np.outer(v * (1 - np.tanh(h) ** 2), X0)`, times α and f − y. `np.polyfit(np.log(ns), np.log(values), 1)[0]` gives the slope.
:::

:::quiz
Q: In the standard parameterisation, what happens to the best learning rate as a network gets wider?
+ It shrinks, roughly like 1/width
- It stays the same, so one search is enough for all sizes
- It grows with width, because wider layers average more noise
E: With a fixed learning rate the output change per step grows like the width, so stability forces a smaller rate. So hyperparameters tuned on a small model don't transfer to a large one.

Q: Why is the NTK parameterisation unable to learn features at large width?
+ Each pre-activation changes by only O(1/√width) per step
- Its learning rate must be zero, because the gradients are infinite in the limit
- Its output explodes
E: That vanishes as the width grows. The output still changes by O(1) because many tiny feature changes add up, but no individual feature moves: the lazy regime.

Q: What does μTransfer let you do?
+ Tune hyperparameters on a narrow proxy model and reuse them for a much wider one
- Train a model without any learning rate
- Transfer weights from a small model to a large one
E: In μP the optimal hyperparameters converge as width grows. Yang and others tuned a 40M proxy for a 6.7B GPT-3.

Q: Using Adam with μP, how should a hidden layer's learning rate change when you double the width?
+ Halve it
- Double it
- Leave it unchanged
E: Hidden and output weights get learning rates proportional to 1/width; input weights and biases keep width-independent rates.

Q: What has been proposed as an explanation of grokking?
+ A delayed switch from lazy to rich training
- Overfitting caused by too little data, which more data then reverses
- A bug in the evaluation code, which hid the improvement until late
E: The network first fits the data with its initial features, and only later learns features that generalise. Kumar and others (2024) showed this transition can produce the sudden late jump in test accuracy.
:::
