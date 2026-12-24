---
id: long-context-ssm
title: Long Context and State Space Models
summary: How models went from 2,000 tokens of context to millions, and the alternatives to attention. What long context costs; why RoPE fails beyond its training length and how interpolation, NTK scaling and YaRN fix it; attention sinks; testing whether a model really uses its context; state space models from first principles; linear attention as memory and the delta rule; and hybrid models.
minutes: 30
xp: 130
tags: long context, rope, yarn, state space models, mamba, linear attention, deltanet
added: 0.5.0
---

GPT-3 read 2,048 tokens. Llama 3.1 reads 128,000, Gemini 1.5 a million, and Llama 4 Scout claims ten million. Two lessons have touched on this already: the positions lesson introduced RoPE and its rescaling, and the efficient architectures lesson introduced state space models. This lesson goes into how each one works.

## What long context costs

**Memory.** The KV cache grows linearly with context. Llama 3 70B stores 320 KiB per token, so one conversation filling its 128K window (131,072 tokens) needs about 43 GB, more than half an 80 GB GPU.

**Compute.** Attention's cost per token grows with the context. At 128,000 tokens, attention costs an 8-billion-parameter model about twice as much as everything else (see the modern block lesson).

**Positions.** A model trained on 8,000-token sequences has never seen position 50,000, and with RoPE that matters (next section).

**Data.** Few documents are naturally long. Long-context training upweights books, long papers and code repositories, and adds synthetic tasks that need distant information.

## Teaching RoPE new lengths

RoPE rotates each pair $i$ of query and key coordinates by an angle proportional to the position, at frequency $\theta_i = b^{-2i/d}$ for base $b$. So pair $i$ completes a full turn every

$$\lambda_i = 2\pi\, b^{2i/d}$$

tokens, its **wavelength**. With $d = 128$ and $b = 10{,}000$, wavelengths range from about 6 tokens to about 54,000.

This explains why models fail beyond their training length. Fast pairs complete many turns within training, so they've seen every angle. Slow pairs whose wavelength exceeds the training length have only seen part of a turn. At base 10,000 and 8,192 training tokens, 14 of the 64 pairs never complete a turn. Beyond the training length those pairs produce angles the model has never seen, and attention breaks down.

The fixes all slow the rotations down, by a scale $s$ equal to the new length divided by the old one:
- **Position interpolation** (2023) divides every position by $s$, so all angles stay within the trained range. But fast pairs get squeezed too, and neighbouring tokens become harder to tell apart. A short fine-tune on long sequences repairs most of the damage.
- **NTK-aware scaling** raises the base instead, to $b' = b\,s^{d/(d-2)}$. This leaves the fastest pair exactly as it was and slows the slowest pair by exactly $s$, with the others in between.
- **YaRN** (2023) treats each pair according to its wavelength. Pairs with wavelengths much shorter than the training length are left alone, pairs with longer wavelengths are fully interpolated, and pairs in between are blended. It also sharpens attention slightly, because interpolation flattens the attention scores. Llama 3.1 uses a similar frequency-dependent rule.

Models can also be prepared from the start. Llama 3 used a base of 500,000, then extended its context from 8,000 to 128,000 tokens in six stages of continued training on about 800 billion tokens.

## Attention sinks

Trained models put a surprisingly large share of attention on the first token, whatever it is. A softmax must spread a total weight of 1 somewhere, so a head with nothing relevant to attend to learns to park its weight on a fixed position. Xiao and colleagues (2023) called these **attention sinks**. Their StreamingLLM keeps the first few tokens' keys and values plus a sliding window of recent ones, and generates stably for millions of tokens, though anything that has left the window is forgotten. Some newer models add a learned term to the softmax's denominator, so a head can effectively attend to nothing.

## Does the model really use its context?

- **Needle in a haystack.** Hide a fact at a chosen depth in a long filler document and ask for it, across a grid of lengths and depths. Most modern models now pass this.
- **RULER** (2024) adds harder synthetic tasks, such as several needles, tracing a chain of variable assignments, and counting the most common words. It found that many models' *effective* context, where their accuracy stays high, was far shorter than the length they claimed.
- **Lost in the middle.** Liu and colleagues (2023) found that models use information at the start and end of a long context better than in the middle.
- **Realistic tasks** such as answering questions about a whole book, or editing code across a repository, are the final test.

## State space models from first principles

A **state space model** maps an input signal $x(t)$ to an output $y(t)$ through a hidden state $h(t)$:

$$h'(t) = A\,h(t) + B\,x(t), \qquad y(t) = C\,h(t)$$

To apply it to tokens, discretise with a step size $\Delta$. For diagonal $A$, the zero-order-hold rule gives a decay $\bar A = e^{\Delta A}$ and an input weight $\bar B = (e^{\Delta A} - 1)B/A$, which is about $\Delta B$ when $\Delta$ is small. The result is a linear recurrence:

$$h_t = \bar A\, h_{t-1} + \bar B\, x_t, \qquad y_t = C\, h_t$$

**If $\bar A$, $\bar B$ and $C$ are the same at every step**, as in S4, unrolling the recurrence gives $y_t = \sum_j C \bar A^{j} \bar B\, x_{t-j}$. That's a convolution with the kernel $K_j = C \bar A^j \bar B$, so training can process the whole sequence in parallel with fast Fourier transforms. Generation, meanwhile, uses the recurrence with a fixed-size state.

**Mamba makes them depend on the input.** $\Delta$, $B$ and $C$ are computed from each token. There is no longer a fixed kernel, but the recurrence is still linear in $h$, so a parallel *scan* computes it in about $\log_2 T$ sequential rounds. The step size acts as a gate:
- **A large $\Delta$** makes $\bar A \approx 0$, which forgets the past and takes in the current token.
- **A small $\Delta$** makes $\bar A \approx 1$, which keeps the state and mostly ignores the token.

**Mamba-2** (2024) restricted $A$ to a scalar times the identity. The whole layer can then be written as masked attention without the softmax, with a mask of accumulated decays, which lets it use the GPU's matrix-multiply units. Its authors called this the *state space duality*.

## Linear attention as a memory

Drop the softmax from attention and each output becomes $y_t = \sum_{s \le t} (q_t \cdot k_s)\, v_s$. This rearranges to $y_t = S_t\, q_t$, with a state that is a $d \times d$ matrix:

$$S_t = S_{t-1} + v_t k_t^\top$$

So linear attention is an RNN with constant memory per token. Think of $S$ as an **associative memory**: each step writes value $v_t$ under key $k_t$, and a query reads it back. With orthogonal keys, reading is exact. Otherwise memories interfere, and a $d$-dimensional key space can hold at most $d$ associations cleanly. Two refinements help:
- **Decay** forgets old content: $S_t = \gamma_t S_{t-1} + v_t k_t^\top$, with a fixed $\gamma$ (RetNet) or one computed from the input (GLA, Mamba-2).
- **The delta rule** (DeltaNet) writes only what the memory gets wrong: $S_t = S_{t-1} + \beta_t (v_t - S_{t-1}k_t)\,k_t^\top$. That's one step of online least squares, so new associations overwrite stale ones instead of piling interference on top. Gated DeltaNet combines it with decay.

## Hybrids

A fixed-size state can't remember everything, so pure recurrent models struggle with **exact recall**: copying a phone number from 50,000 tokens back, or looking up an arbitrary earlier fact. Experiments on associative recall show attention doing this easily and recurrent layers failing as the number of facts grows. The practical answer is a hybrid, mostly cheap recurrent layers with a few full attention layers for recall:
- **Jamba:** one attention layer for every 7 Mamba layers, with MoE.
- **MiniMax-01:** 7 linear-attention layers for every softmax-attention layer.
- **Qwen3-Next:** 3 Gated DeltaNet layers for every attention layer.
- **NVIDIA's Nemotron-H:** 10 attention layers alongside 54 Mamba-2 layers in the 56-billion-parameter model.

These hybrids keep most of the efficiency of recurrent layers, and most of attention's recall.

:::exercise
id: long-context
title: Positions, scans and memories
--- prompt
Implement these in Python with NumPy.

- `rope_wavelengths(d, base=10000.0)`: the wavelength of each of the `d // 2` RoPE pairs.
- `ntk_base(base, d, scale)`: the NTK-aware base.
- `zoh(a, b, delta)`: zero-order-hold discretisation for a diagonal state matrix with entries `a` (negative numbers). Return `(a_bar, b_bar)`.
- `ssm_scan(a_bar, b_bar, c, x)`: run the recurrence over a scalar input sequence `x` of length `T`. The parameters have shape `(N,)`, which means they're the same at every step, or `(T, N)`, one row per step. Return `y` of length `T`.
- `ssm_conv(a_bar, b_bar, c, x)`: for parameters of shape `(N,)`, build the kernel `K[j] = sum(c * b_bar * a_bar**j)` and return the causal convolution `y[t] = sum over j ≤ t of K[j] * x[t − j]`.
- `linear_attention_parallel(q, k, v)` and `linear_attention_recurrent(q, k, v)`: causal attention without the softmax, computed all at once with a lower-triangular mask (including the diagonal), and step by step with the state `S`.
- `write_memory(keys, values, rule="add", beta=1.0, passes=1)`: start from `S = 0`, of shape `(value dim, key dim)`, and write each `(key, value)` pair in order, `passes` times over. With `"add"`, add `outer(v, k)`; with `"delta"`, add `beta * outer(v − S @ k, k)`.
--- starter
import numpy as np


def recall_error(S, keys, values):
    return float(np.max(np.abs(keys @ S.T - values)))


def rope_wavelengths(d, base=10000.0):
    return base ** (-2 * np.arange(d // 2) / d)


def ntk_base(base, d, scale):
    return base * scale


def zoh(a, b, delta):
    return 1 + delta * np.asarray(a, dtype=float), delta * np.asarray(b, dtype=float)


def ssm_scan(a_bar, b_bar, c, x):
    return np.asarray(x, dtype=float) * float(np.sum(c * b_bar))


def ssm_conv(a_bar, b_bar, c, x):
    return ssm_scan(a_bar, b_bar, c, x)


def linear_attention_parallel(q, k, v):
    return (q @ k.T) @ v


def linear_attention_recurrent(q, k, v):
    return linear_attention_parallel(q, k, v)


def write_memory(keys, values, rule="add", beta=1.0, passes=1):
    return np.zeros((values.shape[1], keys.shape[1]))
--- solution
import numpy as np


def recall_error(S, keys, values):
    return float(np.max(np.abs(keys @ S.T - values)))


def rope_wavelengths(d, base=10000.0):
    return 2 * np.pi * base ** (2 * np.arange(d // 2) / d)


def ntk_base(base, d, scale):
    return base * scale ** (d / (d - 2))


def zoh(a, b, delta):
    a = np.asarray(a, dtype=float)
    a_bar = np.exp(delta * a)
    return a_bar, (a_bar - 1) / a * b


def ssm_scan(a_bar, b_bar, c, x):
    x = np.asarray(x, dtype=float)
    T = len(x)
    a_bar, b_bar, c = (np.broadcast_to(np.asarray(p, dtype=float), (T, np.shape(p)[-1])) for p in (a_bar, b_bar, c))
    h = np.zeros(a_bar.shape[1])
    y = np.zeros(T)
    for t in range(T):
        h = a_bar[t] * h + b_bar[t] * x[t]
        y[t] = c[t] @ h
    return y


def ssm_conv(a_bar, b_bar, c, x):
    x = np.asarray(x, dtype=float)
    a_bar, b_bar, c = (np.asarray(p, dtype=float) for p in (a_bar, b_bar, c))
    powers = np.arange(len(x))[:, None]
    kernel = (c * b_bar * a_bar ** powers).sum(axis=1)
    return np.array([kernel[: t + 1][::-1] @ x[: t + 1] for t in range(len(x))])


def linear_attention_parallel(q, k, v):
    return np.tril(q @ k.T) @ v


def linear_attention_recurrent(q, k, v):
    S = np.zeros((v.shape[1], k.shape[1]))
    out = np.zeros((q.shape[0], v.shape[1]))
    for t in range(q.shape[0]):
        S += np.outer(v[t], k[t])
        out[t] = S @ q[t]
    return out


def write_memory(keys, values, rule="add", beta=1.0, passes=1):
    S = np.zeros((values.shape[1], keys.shape[1]))
    for _ in range(passes):
        for k, v in zip(keys, values):
            if rule == "add":
                S += np.outer(v, k)
            else:
                S += beta * np.outer(v - S @ k, k)
    return S
--- tests
import numpy as np

w = rope_wavelengths(128)
assert w.shape == (64,) and abs(w[0] - 2 * np.pi) < 1e-9 and abs(w[-1] - 54410.14) < 0.01, f"From 2π up to about 54,000 tokens. Got {w[0]:.3f} … {w[-1]:.2f}"
assert (w > 8192).sum() == 14, f"14 pairs never complete a turn in 8,192 tokens. Got {(w > 8192).sum()}"
assert (rope_wavelengths(128, 500000.0) > 8192).sum() == 29, "A larger base makes more pairs slow"

nb = ntk_base(10000.0, 128, 4)
assert abs(nb - 40889.94) < 0.01, f"Got {nb:.2f}"
ratio = rope_wavelengths(128, nb) / w
assert abs(ratio[0] - 1) < 1e-12 and abs(ratio[-1] - 4) < 1e-9, "NTK scaling leaves the fastest pair alone and slows the slowest by exactly the scale"

a_bar, b_bar = zoh(np.array([-1.0, -10.0]), np.array([1.0, 1.0]), 0.01)
assert np.allclose(a_bar, np.exp([-0.01, -0.1])) and np.allclose(b_bar, [0.0099502, 0.0095163], atol=1e-7), f"Got {a_bar}, {b_bar}"
a_big, b_big = zoh(np.array([-1.0]), np.array([2.0]), 50.0)
assert a_big[0] < 1e-20 and abs(b_big[0] - 2.0) < 1e-12, "A large step forgets the past: a_bar → 0 and b_bar → −b/a"

rng = np.random.default_rng(0)
a, b, c = np.array([0.9, 0.5, -0.3]), np.array([1.0, 0.5, 2.0]), np.array([0.2, -1.0, 0.5])
x = rng.normal(size=20)
assert np.allclose(ssm_scan(a, b, c, x), ssm_conv(a, b, c, x)), "With fixed parameters the recurrence is a convolution"
assert np.allclose(ssm_conv(a, b, c, np.eye(3)[0]), [0.7, -0.37, 0.127]), "An impulse returns the kernel C·B, C·A·B, C·A²·B"
a_steps = np.tile(a, (20, 1))
a_steps[10] = 0.0
changed = x.copy()
changed[:10] += 5.0
assert np.allclose(ssm_scan(a_steps, b, c, x)[10:], ssm_scan(a_steps, b, c, changed)[10:]), "A step with a_bar = 0 wipes the state: later outputs can't depend on earlier inputs"
assert not np.allclose(ssm_scan(a, b, c, x)[10:], ssm_scan(a, b, c, changed)[10:])

q, k, v = rng.normal(size=(6, 4)), rng.normal(size=(6, 4)), rng.normal(size=(6, 3))
par = linear_attention_parallel(q, k, v)
assert par.shape == (6, 3) and np.allclose(par, linear_attention_recurrent(q, k, v)), "The two forms must agree"
assert np.allclose(par[0], (q[0] @ k[0]) * v[0]), "The first position sees only itself"

ortho = np.eye(8)[:6]
values = rng.normal(size=(6, 4))
assert recall_error(write_memory(ortho, values), ortho, values) < 1e-12, "Orthogonal keys are recalled exactly"
keys = rng.normal(size=(6, 8))
keys /= np.linalg.norm(keys, axis=1, keepdims=True)
assert recall_error(write_memory(keys, values, "add"), keys, values) > 0.5, "Additive writes interfere when keys overlap"
assert recall_error(write_memory(keys, values, "delta", 1.0, 200), keys, values) < 1e-4, "Repeated delta-rule writes converge to exact recall"
many = rng.normal(size=(12, 8))
many /= np.linalg.norm(many, axis=1, keepdims=True)
many_values = rng.normal(size=(12, 4))
assert recall_error(write_memory(many, many_values, "delta", 1.0, 200), many, many_values) > 0.5, "12 associations can't fit in an 8-dimensional key space"
--- hint
Wavelengths are `2π · base**(2i/d)`. For the zero-order hold, `a_bar = exp(delta * a)` and `b_bar = (a_bar - 1) / a * b`. In `ssm_scan`, `np.broadcast_to(p, (T, N))` turns fixed parameters into one row per step, then loop `h = a_bar[t] * h + b_bar[t] * x[t]`. Linear attention in parallel is `np.tril(q @ k.T) @ v`; step by step, add `np.outer(v[t], k[t])` to `S` and read `S @ q[t]`.
:::

:::quiz
Q: A model trained on 8,192 tokens is extended to 32,768 with position interpolation. Which position does token 20,000 map to?
= 5000 ~ 0
E: 20,000 × 8,192 / 32,768 = 5,000, inside the trained range.

Q: Llama 3 70B stores 327,680 bytes of KV cache per token. How many gigabytes (10⁹ bytes) does a 131,072-token context need?
= 42.9 ~ 0.3
E: 327,680 × 131,072 ≈ 42.9 GB for a single sequence.

Q: Which RoPE pairs are the problem when a model reads beyond its training length?
+ The slow pairs, which meet angles they've never seen
- The fast pairs, because they rotate too often to be told apart
- Every pair equally
- None: RoPE extrapolates perfectly to any length you give it
E: Fast pairs have seen every angle many times. Slow pairs, whose wavelength exceeds the training length, have seen only part of a turn.

Q: Why do attention sinks form on the first token?
+ Idle heads must still put their weight somewhere
- The first token always carries the most information
- Positional encodings make the first token the largest
- The KV cache stores the first token in higher precision
E: Softmax weights must sum to 1, so heads with nothing relevant to attend to learn to park them on a fixed position. StreamingLLM exploits this by always keeping the first few tokens' keys and values.

Q: In a selective state space model, what does a large step size Δ do?
+ It makes the decay near 0, forgetting the past and taking in the current token
- It makes the decay near 1, keeping the past and ignoring the token
- It doubles the size of the state
- It switches the layer to softmax attention
E: Δ works like a gate. A small Δ keeps the state; a large one resets it to the current input.

Q: A linear-attention layer has 64-dimensional keys. At most how many associations can it store without interference?
= 64 ~ 0
E: Only d keys can be mutually orthogonal in d dimensions. Beyond that, memories overlap.

Q: Why do hybrid models keep a few full attention layers among their recurrent layers?
+ A fixed-size state can't recall everything exactly
- Recurrent layers can't be trained in parallel, so attention fills in for them
- Attention layers use less memory per token
- They need attention to compute positions
E: Most layers can be cheap and recurrent, while a few attention layers handle exact lookups.
:::
