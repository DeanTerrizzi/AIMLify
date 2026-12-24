---
id: quantization-deep
title: Quantisation in Depth
summary: Making every number smaller. Number formats from bf16 to fp8, MX and NF4; the affine quantiser and where its error comes from; why scales must factor out of a matrix multiply; outliers and the methods built to tame them, from LLM.int8 and SmoothQuant to GPTQ, AWQ and rotations; quantising the KV cache; quantisation-aware training; and training in fp8.
minutes: 32
xp: 130
tags: quantization, int8, fp8, gptq, awq, efficiency
added: 0.5.0
---

The inference lesson introduced quantisation: store each number in fewer bits, with a scale, and accept a little rounding error. For large models it is the most effective compression there is. An 8-bit model is half the size of a 16-bit one, a 4-bit model a quarter, and because decoding is limited by memory bandwidth, that translates almost directly into speed. This lesson goes further: which formats exist, exactly where the error comes from, why some tensors are so much harder to quantise than others, and the algorithms that make 4 bits and below work.

## Number formats

A floating-point number has a sign, an exponent and a mantissa. Exponent bits buy **range**: how large and how small a value can be. Mantissa bits buy **precision**: with $m$ mantissa bits, neighbouring values differ by about $2^{-m}$ of their size. Integers are different: their levels are evenly spaced, so they need a separate scale to say what one step is worth.

| Format | Bits | Exponent / mantissa | Used for |
|---|---|---|---|
| fp32 | 32 | 8 / 23 | master weights, optimiser state, accumulation |
| bf16 | 16 | 8 / 7 | training and inference: fp32's range, less precision |
| fp16 | 16 | 5 / 10 | more precision but a narrow range |
| fp8 E4M3 | 8 | 4 / 3 | weights and activations; largest value 448 |
| fp8 E5M2 | 8 | 5 / 2 | gradients, which need range; largest 57,344 |
| int8 | 8 | — | weights and activations, with scales |
| int4 | 4 | — | weights, with a scale per small group |
| NF4 | 4 | — | weights: 16 levels at the quantiles of a normal distribution |
| MXFP4 | 4 | 2 / 1 | blocks of 32 values sharing a power-of-two scale |

A few things stand out:
- **bf16 won for training.** It keeps fp32's 8 exponent bits, so values that overflow or underflow in fp16 are fine in bf16, and training needs no loss scaling.
- **fp8 comes in two shapes.** E4M3 has more precision for the forward pass. E5M2 has more range, for gradients that span many orders of magnitude.
- **Floats suit bell-shaped data.** Their levels are dense near zero and sparse far out, like the values in a weight matrix. Integers waste levels in the tails but treat every part of their range equally.
- **NF4**, introduced with QLoRA, places its 16 levels so that each is equally likely for normally distributed values. That suits trained weights, which are roughly normal.
- **Block formats.** The **MX** (microscaling) formats, standardised through the Open Compute Project, give each block of 32 values its own shared 8-bit power-of-two scale, with the values themselves in fp8, fp6, fp4 or int8. NVIDIA's NVFP4 uses blocks of 16 with an fp8 scale. The newest GPUs do arithmetic in these formats directly.

## The affine quantiser

The general integer quantiser maps a real value $x$ to an integer code with a **scale** $s$ and a **zero point** $z$:

$$q = \operatorname{round}(x / s) + z$$

clamped to the grid $0 \dots 2^b - 1$, and maps the code back with:

$$\hat x = s\,(q - z)$$

To cover a range from $x_{\min}$ to $x_{\max}$, set $s = (x_{\max} - x_{\min})/(2^b - 1)$ and $z = \operatorname{round}(-x_{\min}/s)$. First widen the range to include zero if it doesn't already, so that zero is exactly representable. That matters more than it sounds: zero padding, ReLU outputs and pruned weights must stay exactly zero after a round trip.

**Symmetric** quantisation fixes $z = 0$ and uses a signed grid from $-(2^{b-1} - 1)$ to $2^{b-1} - 1$, with $s = \max|x| / (2^{b-1} - 1)$. It's simpler and faster, because a zero point adds extra terms to every dot product. It wastes half the grid on one-sided data, such as the outputs of a ReLU.

The error has two sources:
- **Rounding.** Inside the range, each value moves by at most half a step, and the error is close to uniform, with mean square $s^2/12$. Each extra bit halves the step and divides that by four, which is the familiar 6 dB of signal-to-noise per bit.
- **Clipping.** Values outside the range are clamped to its edge, and the error can be large.

$$\mathbb{E}\big[(x - \hat x)^2\big] \approx \frac{s^2}{12}$$

The two pull against each other. Stretch the range to avoid all clipping, and a single outlier makes the step large for every other value. Clip harder, and the outliers themselves are damaged. Choosing the range is a trade-off: by minimum and maximum, by a percentile, or by searching for the clipping point that minimises the total mean squared error.

## Granularity and the matrix multiply

A layer computes $Y = XW^\top$, with $X$ holding tokens by input channels and $W$ holding output channels by input channels. Each output is a dot product over the input channels $j$. An integer matrix multiply is fast only if the scales can be pulled *outside* that sum. With one scale per token for $X$ (a row of $X$) and one per output channel for $W$ (a row of $W$), they can:

$$Y_{ik} \approx s^X_i\, s^W_k \sum_j q^X_{ij}\, q^W_{kj}$$

The sum runs entirely in integers, and one multiply per output applies the scales. A scale that varies with $j$, along the dimension being summed, can't be pulled out. That rules out one scale per *input* channel of the activations, which is exactly the one you'd want for outliers. Per-group scales are the compromise: sum each block of, say, 128 channels in integers, then scale and accumulate the blocks in floating point. Weight-only kernels and the block formats work this way.

The Quantisation Lab shows how granularity changes the error. As you try it, note which of its scales could be pulled out of a matrix multiply.

:::widget quantization
:::

## Outliers

Weights are well-behaved. They are roughly bell-shaped, a scale per output channel handles most of the variation, and groups of 128 handle the rest. The activations of large transformers are not. A handful of hidden dimensions carry values tens of times larger than the rest, in nearly every token and every layer, and they matter: zero them and the model falls apart. Dettmers and colleagues found that these systematic outlier features emerge in models of around 6.7 billion parameters and above. Because they sit in fixed *input* channels, along the summed dimension, a per-token scale can't isolate them. Each token's single scale must stretch to cover its outlier, leaving the ordinary channels only a few levels.

Three ideas tame them.

**Keep the outliers in high precision.** LLM.int8() splits each matrix multiply in two. The few input channels that contain a large value (above 6, say) go through in fp16; everything else goes through in int8 with per-token and per-channel scales. It is accurate, but the split costs speed.

**Move the difficulty into the weights.** SmoothQuant divides each activation channel $j$ by a factor $s_j$ and multiplies the matching weight column by the same factor, so the product doesn't change. The weights absorb part of the outliers, which they tolerate much better, and the division can be folded into the previous layer's weights or normalisation, so it costs nothing at inference. The factor balances the two:

$$s_j = \frac{\max |X_{:,j}|^{\alpha}}{\max |W_{:,j}|^{1-\alpha}}$$

With $\alpha = 0.5$ the difficulty is split evenly. This makes 8-bit weights *and* activations (W8A8) work with ordinary per-token and per-channel integer kernels.

**Rotate them away.** For any orthogonal matrix $Q$, the layer's output is unchanged if you rotate both the activations and the weights:

$$XW^\top = (XQ)(WQ)^\top$$

A random rotation, or a fast Hadamard transform, spreads each outlier channel across all the channels, so the activations look far more uniform. That makes 4-bit activations feasible. QuaRot uses Hadamard transforms, and SpinQuant learns the rotation. QuIP# applies the same idea to the weights.

## Weight-only quantisation

Decoding one token at a time is memory-bound, so the usual choice for LLM inference is to quantise only the weights, to 4 bits or fewer, and leave the activations in 16 bits. The kernel reads the packed weights, expands them to 16 bits in registers, and multiplies as usual. For small batches the speed-up is close to the reduction in bytes. For work that is compute-bound, such as long prompts or large batches, weight-only quantisation does not reduce the arithmetic at all, and the unpacking can even cost time. There you need both operands in low precision, such as W8A8 in int8 or fp8, running on tensor cores that support it.

Rounding each weight to the nearest level, with a scale per group of 128, works surprisingly well at 4 bits for many models. At 3 bits it breaks. Two families of methods do better.

**GPTQ** (Frantar and colleagues, 2023) uses the same layer-by-layer objective as SparseGPT from the pruning lesson: keep the layer's outputs on calibration inputs close to the original. It quantises the weight matrix one column at a time. After each column, it pushes that column's rounding error onto the columns not yet quantised, weighted by the inverse of the Hessian $H = 2X^\top X$, so that they can compensate. The efficient form uses the upper Cholesky factor $U$ of $H^{-1}$. For column $i$, with original values $w_{:,i}$ and quantised values $q_{:,i}$, take:

$$\delta = \frac{w_{:,i} - q_{:,i}}{U_{ii}}$$

and subtract $\delta\, U_{ij}$ from every later column $j$. Every row uses the same $H$, so the whole matrix is processed at once. In practice $H$ is damped first, by adding about 1% of its mean diagonal, for numerical stability. GPTQ quantised 175-billion-parameter models to 3 or 4 bits in a few GPU hours, with modest loss.

**AWQ** (Lin and colleagues, 2024) starts from the observation that a small fraction of input channels, those with the largest activations, matter most. Keeping their weights in fp16 would need awkward mixed-precision kernels. Instead, AWQ scales those channels' weights *up* before quantising, and the matching activations down, folded into the previous operation. A larger weight suffers a smaller error *relative to its size*, so the important channels are protected. The scale for each channel is its average activation size raised to a power, and the power is chosen by a small grid search per layer that minimises the output error. There's no reconstruction and no backpropagation, and the result depends little on the exact calibration set.

Beyond these, codebook methods such as AQLM and QuIP# quantise small groups of weights together, as vectors, and reach about 2 bits per weight with tolerable loss.

## Quantising the KV cache

At long contexts and large batches the KV cache can outgrow the weights. Its size in bytes is $2 \times$ layers $\times$ KV heads $\times$ head size $\times$ tokens $\times$ batch $\times$ bytes per value. An fp8 KV cache is now routine in serving, and 4 or even 2 bits is possible with care. Keys have outlier channels, much like activations, so keys are quantised per channel and values per token (the approach of KIVI), and the most recent tokens are often kept in full precision. Keys need more care than values, because an error in a key distorts the attention scores before the softmax amplifies it.

## Quantisation-aware training

At very low bit widths, quantising after training loses too much. **Quantisation-aware training** puts the quantiser into training: each forward pass quantises and immediately dequantises the weights (and possibly the activations), so the network learns to live on the grid. The obstacle is that rounding has zero gradient almost everywhere. The **straight-through estimator** ignores the rounding in the backward pass. It treats the quantiser as the identity inside the clipping range, and blocks the gradient outside it:

$$\frac{\partial \hat x}{\partial x} \approx \begin{cases} 1 & x_{\min} \le x \le x_{\max} \\ 0 & \text{otherwise} \end{cases}$$

The scales can be trained too. Learned step size quantisation (LSQ) gives each scale its own gradient. Some open model releases now ship 4-bit versions made with a short quantisation-aware training phase, which recover much of the gap to the 16-bit model. QLoRA is a related trick for fine-tuning: the base model is frozen in NF4, and the trainable LoRA adapters stay in 16 bits.

## Training in low precision

**Mixed precision** is standard. Matrix multiplies run in bf16 or fp16 and accumulate in fp32, while the master weights and optimiser state stay in fp32. In fp16, the loss is multiplied by a large factor before the backward pass so that small gradients don't underflow, then divided out before the update. bf16 doesn't need this.

**fp8 training** halves the bytes again and roughly doubles the tensor-core throughput over bf16. The usual recipe uses E4M3 for weights and activations and E5M2 for gradients, with one scale per tensor set from the largest values seen over recent steps; NVIDIA's Transformer Engine works this way. DeepSeek-V3 was trained in fp8 with much finer scales instead: one per 1 × 128 tile of activations and one per 128 × 128 block of weights. Because the tensor cores' fp8 accumulation has limited precision, it also moved partial sums into fp32 at regular intervals. In every recipe, the sensitive parts stay in higher precision: the embeddings, the output layer, normalisation, the attention softmax, and the optimiser state.

## Measuring the damage

- **Perplexity is a coarse check.** A small change in perplexity can hide a large drop on particular abilities. Maths, code, long contexts and less common languages usually suffer first.
- **Evaluate the tasks you care about,** against the unquantised model, with the same prompts and decoding settings.
- **Find the sensitive layers.** Quantise one layer at a time and measure. Keeping a few layers in higher precision, often the first and last, is a cheap way to recover most of the loss.

:::exercise
id: quant-toolkit
title: A quantisation toolkit
--- prompt
Implement these in NumPy. Weight matrices are output channels × input channels, calibration inputs `X` are samples × input channels, and a layer's outputs are `X @ W.T`.

- `affine_params(lo, hi, bits)`: the scale and integer zero point for an unsigned `bits`-bit grid covering `[lo, hi]`, after widening the range to include zero.
- `quantize(x, scale, zero, bits)` and `dequantize(q, scale, zero)`: the affine quantiser and its inverse. Clip codes to `0 … 2^bits − 1`.
- `group_fake_quant(W, bits, group)`: symmetric quantisation with one scale per group of `group` consecutive values in each row, `max|group| / (2^(bits−1) − 1)`. Return the dequantised matrix. A group of zeros should stay zero.
- `smooth(X, W, alpha)`: SmoothQuant. Return `(X_s, W_s, s)`, where `s[j] = max|X[:, j]|^alpha / max|W[:, j]|^(1 − alpha)`, the activations are divided by `s` and the weight columns multiplied by it.
- `gptq(W, X, bits, damp)`: GPTQ with one symmetric scale per row, `max|row| / (2^(bits−1) − 1)`, computed from the original `W`. Form `H = 2 Xᵀ X`, add `damp` times the mean of its diagonal to the diagonal, and take the upper Cholesky factor `U` of its inverse. Then, for each column `i` in order: quantise it, and subtract `δ × U[i, j]` from every column `j ≥ i`, where `δ = (w_i − q_i) / U[i, i]`. Return the quantised (dequantised-value) matrix, and don't modify the `W` passed in.
- `ste_grad(x, grad_out, lo, hi)`: the straight-through estimator's gradient for a quantiser clipping at `lo` and `hi`.
--- starter
import numpy as np


def affine_params(lo, hi, bits):
    return (hi - lo) / 2 ** bits, 0


def quantize(x, scale, zero, bits):
    return np.round(np.asarray(x) / scale).astype(int)


def dequantize(q, scale, zero):
    return scale * np.asarray(q)


def group_fake_quant(W, bits, group):
    # One scale per row: the group size is ignored.
    scale = np.abs(W).max(axis=1, keepdims=True) / (2 ** (bits - 1) - 1)
    return np.round(W / scale) * scale


def smooth(X, W, alpha=0.5):
    return X, W, np.ones(X.shape[1])


def gptq(W, X, bits, damp=0.01):
    # Round to nearest, ignoring the calibration data.
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(W).max(axis=1, keepdims=True) / qmax
    return np.clip(np.round(W / scale), -qmax, qmax) * scale


def ste_grad(x, grad_out, lo, hi):
    return grad_out
--- solution
import numpy as np


def affine_params(lo, hi, bits):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    scale = (hi - lo) / (2 ** bits - 1)
    zero = int(np.clip(np.round(-lo / scale), 0, 2 ** bits - 1))
    return scale, zero


def quantize(x, scale, zero, bits):
    return np.clip(np.round(np.asarray(x) / scale) + zero, 0, 2 ** bits - 1).astype(int)


def dequantize(q, scale, zero):
    return scale * (np.asarray(q) - zero)


def group_fake_quant(W, bits, group):
    rows, cols = W.shape
    groups = W.reshape(rows, cols // group, group)
    scale = np.abs(groups).max(axis=-1, keepdims=True) / (2 ** (bits - 1) - 1)
    scale = np.where(scale == 0, 1.0, scale)
    return (np.round(groups / scale) * scale).reshape(rows, cols)


def smooth(X, W, alpha=0.5):
    s = np.abs(X).max(axis=0) ** alpha / np.abs(W).max(axis=0) ** (1 - alpha)
    return X / s, W * s, s


def gptq(W, X, bits, damp=0.01):
    W = np.array(W, dtype=float)
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(W).max(axis=1) / qmax
    H = 2 * X.T @ X
    H += damp * np.mean(np.diag(H)) * np.eye(len(H))
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    Q = np.zeros_like(W)
    for i in range(W.shape[1]):
        q = np.clip(np.round(W[:, i] / scale), -qmax, qmax) * scale
        delta = (W[:, i] - q) / U[i, i]
        W[:, i:] -= np.outer(delta, U[i, i:])
        Q[:, i] = q
    return Q


def ste_grad(x, grad_out, lo, hi):
    x = np.asarray(x)
    return np.where((x >= lo) & (x <= hi), grad_out, 0.0)
--- tests
import numpy as np

scale, zero = affine_params(-0.3, 1.2, 8)
assert abs(scale - 1.5 / 255) < 1e-12 and zero == 51, f"Expected a scale of 1.5/255 and a zero point of 51. Got {scale}, {zero}"
x = np.linspace(-0.3, 1.2, 101)
q = np.asarray(quantize(x, scale, zero, 8))
assert q.min() >= 0 and q.max() <= 255, "Codes must stay on the 8-bit grid"
assert np.abs(dequantize(q, scale, zero) - x).max() <= scale / 2 + 1e-12, "Inside the range, the error is at most half a step"
assert dequantize(quantize(0.0, scale, zero, 8), scale, zero) == 0.0, "Zero must survive the round trip exactly"
assert int(quantize(5.0, scale, zero, 8)) == 255 and int(quantize(-5.0, scale, zero, 8)) == 0, "Values outside the range are clipped"
scale, zero = affine_params(0.5, 2.0, 4)
assert zero == 0 and abs(scale - 2.0 / 15) < 1e-12, "Widen the range to include zero first"

rng = np.random.default_rng(3)
Wg = rng.normal(size=(4, 64))
Wg[0, 5] = 30.0
errors = [np.linalg.norm(Wg - group_fake_quant(Wg, 4, g)) for g in (64, 32, 8)]
assert errors[0] > errors[1] > errors[2], f"Smaller groups confine the outlier's damage, so the error should fall: {np.round(errors, 2)}"
assert np.abs(group_fake_quant(Wg, 8, 8) - Wg).max() < 0.15, "8 bits in groups of 8 should be very close"
Wz = np.zeros((2, 8))
Wz[1] = 1.0
assert np.array_equal(group_fake_quant(Wz, 4, 4), Wz), "A group of zeros must stay zero, without dividing by zero"

X = rng.normal(size=(64, 8))
X[:, 3] *= 40
W = rng.normal(size=(5, 8))
Xs, Ws, s = smooth(X, W, 0.5)
assert np.allclose(Xs @ Ws.T, X @ W.T), "Smoothing must not change the layer's outputs"


def spread(A):
    peaks = np.abs(A).max(axis=0)
    return peaks.max() / np.median(peaks)


assert spread(Xs) < spread(X) / 3, f"The outlier channel should shrink relative to the rest: spread {spread(X):.0f} became {spread(Xs):.1f}"


def w8a8_error(X, W):
    sx = np.abs(X).max() / 127
    sw = np.abs(W).max(axis=1, keepdims=True) / 127
    return np.linalg.norm(X @ W.T - (np.round(X / sx) * sx) @ (np.round(W / sw) * sw).T)


assert w8a8_error(Xs, Ws) < w8a8_error(X, W) / 2, "With one scale for all the activations, smoothing should make 8-bit outputs much more accurate"

Xc = rng.normal(size=(400, 32)) @ (rng.normal(size=(32, 32)) * 0.3 + np.eye(32))
Wc = rng.normal(size=(24, 32))
Wc_before = Wc.copy()
Q = np.asarray(gptq(Wc, Xc, 4), dtype=float)
assert np.array_equal(Wc, Wc_before), "Don't modify the W passed in"
assert Q.shape == Wc.shape
levels = Q / (np.abs(Wc).max(axis=1, keepdims=True) / 7)
assert np.allclose(levels, np.round(levels)) and np.abs(np.round(levels)).max() <= 7, "Every value must sit on its row's 4-bit grid"


def round_to_nearest(W, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(W).max(axis=1, keepdims=True) / qmax
    return np.clip(np.round(W / scale), -qmax, qmax) * scale


nearest = np.linalg.norm(Xc @ (Wc - round_to_nearest(Wc, 4)).T)
ours = np.linalg.norm(Xc @ (Wc - Q).T)
assert ours < 0.85 * nearest, f"Pushing each column's error onto later columns should beat rounding to nearest on the outputs: {ours:.1f} against {nearest:.1f}"

g = ste_grad(np.array([-2.0, -0.5, 0.3, 1.5]), np.array([1.0, 2.0, 3.0, 4.0]), -1.0, 1.0)
assert np.allclose(g, [0, 2, 3, 0]), f"Pass the gradient straight through inside the range and block it outside. Got {g}"
scale, zero = affine_params(-0.7, 1.2, 4)
assert abs(scale - 1.9 / 15) < 1e-12 and zero == 6, f"0.7 / (1.9 / 15) = 5.53, which rounds to 6. Got {zero}"
scale, zero = affine_params(-2.0, -0.5, 4)
assert abs(scale - 2 / 15) < 1e-12 and zero == 15, "A range below zero is widened too, up to 0"

rows = np.array([[1.0, -0.6, 0.2, 0.3, 0.0, 6.0, -3.5, 1.4], [-4.0, 1.0, 0.5, -2.9, 0.5, 0.5, -0.5, 0.1]])
want = np.array([[1, -2 / 3, 1 / 3, 1 / 3, 0, 6, -4, 2], [-4, 4 / 3, 0, -8 / 3, 0.5, 0.5, -0.5, 1 / 6]])
got = group_fake_quant(rows, 3, 4)
assert np.allclose(got, want), f"3 bits give whole steps from -3 to 3, and each group's step is a third of its largest magnitude. Got {np.round(got, 3).tolist()}"

Xp, Wp = np.array([[1.0, -16.0], [-4.0, 2.0]]), np.array([[0.5, -0.25], [-1.0, 0.1]])
for alpha, want in ((0.5, [2, 8]), (0.75, [2 ** 1.5, 8 * 2 ** 0.5]), (1.0, [4, 16])):
    Xq, Wq, factors = smooth(Xp, Wp, alpha)
    assert np.allclose(factors, want), f"The activation peaks are 4 and 16 and the weight peaks 1 and 0.25, so with alpha = {alpha} s should be {np.round(want, 3)}. Got {np.round(factors, 3)}"
    assert np.allclose(Xq, Xp / factors) and np.allclose(Wq, Wp * factors), "Divide the activations by s and multiply the weight columns by it"


def gptq_by_solving(W, X, bits, damp):
    # The same method without Cholesky: after rounding a column, move the later columns to the exact minimum of the quadratic.
    W, qmax, n = W.copy(), 2 ** (bits - 1) - 1, W.shape[1]
    step = np.abs(W).max(axis=1) / qmax
    H = X.T @ X
    H = H + damp * np.trace(H) / n * np.eye(n)
    for i in range(n):
        rounded = np.clip(np.round(W[:, i] / step), -qmax, qmax) * step
        change, later = rounded - W[:, i], np.arange(i + 1, n)
        W[:, i] = rounded
        if len(later):
            W[:, later] -= np.outer(change, np.linalg.solve(H[np.ix_(later, later)], H[later, i]))
    return W


assert np.allclose(gptq(Wc, Xc, 4, 0.5), gptq_by_solving(Wc, Xc, 4, 0.5)), "Each column's error should move the later columns to the minimum of the damped quadratic. Check the damping: damp times the mean of the diagonal"
few = np.asarray(gptq(Wc, Xc[:8], 4, 0.01), dtype=float)
assert np.isfinite(few).all() and np.allclose(few, gptq_by_solving(Wc, Xc[:8], 4, 0.01)), "With fewer calibration samples than inputs, only the damping makes H invertible"
--- hint
For the zero point, divide `-lo` by the scale and round. For groups, reshape each row into `(cols // group, group)` and take the maximum along the last axis with `keepdims=True`. In GPTQ, `np.linalg.cholesky` returns a lower-triangular factor, so take the transpose of the Cholesky factor of `np.linalg.inv(H)`; then `np.outer(delta, U[i, i:])` updates every remaining column at once.
:::

:::quiz
Q: Why is bf16, not fp16, the usual 16-bit format for training?
+ It has fp32's exponent range, so loss scaling isn't needed
- It has more mantissa bits than fp16, so that small differences between gradients survive
- It is faster on every GPU
- It is an integer format, so rounding is exact
E: bf16 trades precision for range. fp16 has more precision but a narrow range, which is why fp16 training needs loss scaling.

Q: An unsigned 8-bit affine quantiser covers the range −0.3 to 1.2. What is its zero point?
= 51 ~ 0
E: The scale is 1.5 / 255, and the zero point is round(0.3 / scale) = round(51) = 51.

Q: Adding one bit to a uniform quantiser covering a fixed range divides the mean squared rounding error by how much?
= 4 ~ 0
E: The step halves, and the error variance s²/12 goes with the square of the step.

Q: Why can't an int8 matrix multiply simply use one scale per input channel of the activations?
+ The channels are summed over, so the scale can't come out
- Activations don't have input channels, because only weights do
- Per-channel scales need more than 8 bits, so they'd overflow int8
- It would make the weights asymmetric
E: Scales per token and per output channel factor out of the sum. A scale that changes inside the sum would have to be applied to every term.

Q: SmoothQuant divides activation channel j by $s_j$ and multiplies weight column j by $s_j$. What stays exactly the same?
+ The layer's output, before any quantisation
- The largest activation value
- The weights
- The quantisation error
E: The two scalings cancel in the product. The point is to make both factors easier to quantise.

Q: In GPTQ, what happens to the rounding error of a column after it is quantised?
+ The columns that are left adjust to make up for it
- It is discarded, as each error is too small to matter
- It is added to the bias, which stays in full precision
- It is stored separately in fp16, and added back at inference
E: The error is spread over the columns not yet quantised, weighted by the inverse Hessian. This is the Optimal Brain Surgeon update applied to quantisation, one column at a time.

Q: You quantise a model's weights to 4 bits and leave activations in 16 bits. Prefilling long prompts at a large batch size barely gets faster. Why?
+ Prefill is compute-bound, and the arithmetic hasn't changed
- 4-bit weights can't be used in prefill, which always reads a second copy in 16 bits
- The KV cache is quantised too
- Prefill reads no weights
E: Weight-only quantisation cuts bytes read, which helps memory-bound decoding. Compute-bound work needs both operands in low precision on tensor cores that support it.

Q: A model has 32 layers, 8 KV heads of size 128, and serves 16 sequences of 8,192 tokens. How many gigabytes (10⁹ bytes) does its fp16 KV cache take?
= 17.2 ~ 0.2
E: 2 × 32 × 8 × 128 × 8,192 × 16 × 2 bytes ≈ 17.2 GB. An fp8 cache halves it.
:::
