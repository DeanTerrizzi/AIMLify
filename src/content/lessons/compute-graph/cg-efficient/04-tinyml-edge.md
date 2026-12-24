---
id: tinyml-edge
title: TinyML and the Edge
summary: Running models where the data is made, from phones down to microcontrollers with a few hundred kilobytes of memory. Why on-device, what the budgets are, peak activation memory, efficient building blocks, integer-only inference with fixed-point requantisation, where the energy goes, runtimes and compilers, and learning on the device itself.
minutes: 26
xp: 110
tags: tinyml, edge, microcontrollers, mobile, energy, int8
added: 0.5.0
---

Most of this track has been about the biggest machines: clusters of GPUs with terabytes of memory. This lesson goes to the other end. A **microcontroller** (MCU) is the small chip inside a thermostat, a hearing aid or a vibration sensor. A typical one has a few hundred kilobytes of RAM, a megabyte or two of flash, no operating system, and draws a few milliwatts. Running machine learning on such chips is called **TinyML**, and it is a different discipline: every kilobyte and every millijoule counts.

## Why run models on the device

- **Latency.** A wake-word detector or a car's emergency brake can't wait for a network round trip.
- **Privacy.** Audio, video and health data never leave the device.
- **Bandwidth and cost.** A sensor that sends one alert a day instead of a continuous stream needs no cloud bill.
- **Energy.** Transmitting data by radio costs far more energy than processing it locally, so a battery lasts much longer if the device sends only the result.
- **Availability.** It works offline.

Typical tasks are small and always on: spotting a keyword in audio, detecting whether a person is in view, recognising a gesture from an accelerometer, or flagging an unusual vibration in a machine. The **MLPerf Tiny** benchmark is built around tasks like these: keyword spotting, visual wake words, small-image classification, anomaly detection and, since version 1.3, spotting a wake word in a continuous stream of audio.

## The spectrum of devices

| Device | Memory | Compute | Power |
|---|---|---|---|
| Data-centre GPU | 80–200 GB | 1,000–2,000 TFLOP/s | 700 W and up |
| Phone | 8–16 GB shared | a few TFLOP/s on its GPU, tens of trillions of 8-bit operations a second on its neural accelerator | a few watts |
| Single-board computer | 1–8 GB | tens of GFLOP/s, more with an accelerator | 5–15 W |
| Microcontroller | 256 KB–1 MB SRAM, 1–2 MB flash | tens to hundreds of MOP/s | milliwatts |

Phones are now capable enough to run language models with a few billion parameters, using 4-bit weights. The same rule as in the data centre applies: decoding reads every weight once per token, so its speed is capped by memory bandwidth divided by the model's size in bytes.

## Memory: flash and SRAM

An MCU has two kinds of memory, and a model uses them differently:
- **Flash** is read-only during execution. It holds the program and the **weights**.
- **SRAM** is small, fast read–write memory. It holds the **activations** and the runtime's working buffers.

So two budgets must be met separately: the model's size in bytes must fit in flash, alongside the code, and its **peak activation memory** must fit in SRAM. For a plain sequential network, each layer needs its input and its output in memory at the same time, and nothing else, if buffers are reused. If $|a_i|$ is the size of the activation after layer $i$, with $a_0$ the input:

$$\text{peak} = \max_i \big(|a_i| + |a_{i+1}|\big)$$

Skip connections make it worse: the tensor a skip carries must stay alive until the addition that uses it. This is the memory planning from the frameworks module, on a budget a million times smaller.

The peak usually comes early. The first layers of an image model work at full resolution, with enough channels to make them large. MobileNetV2 at 224 × 224 pixels needs over a megabyte for the expanded activations of its early blocks alone, even in int8, which is several times the SRAM of a typical MCU. TinyML models use lower input resolutions, such as 96 × 96, and fewer channels. MCUNetV2 went further and ran the memory-hungry first stages one patch of the image at a time, cutting the peak several-fold.

## Efficient building blocks

**Depthwise-separable convolutions** do most of the work in mobile vision models. A standard $k \times k$ convolution mixes space and channels at once, costing $H \cdot W \cdot C_{\text{in}} \cdot C_{\text{out}} \cdot k^2$ multiply–adds for an $H \times W$ output. A separable one splits that into a **depthwise** step, one $k \times k$ filter per input channel ($H \cdot W \cdot C_{\text{in}} \cdot k^2$), and a **pointwise** $1 \times 1$ convolution that mixes the channels ($H \cdot W \cdot C_{\text{in}} \cdot C_{\text{out}}$). The ratio of the costs is:

$$\frac{\text{separable}}{\text{standard}} = \frac{1}{C_{\text{out}}} + \frac{1}{k^2}$$

For a $3 \times 3$ convolution with 128 output channels, that's about 12% of the cost, an 8× saving, usually for a small loss in accuracy.

Other ideas from the MobileNet family:
- **Inverted residual blocks** expand a thin input with a $1 \times 1$ convolution, apply a cheap depthwise convolution in the wide space, and project back down with a linear $1 \times 1$ layer. The skip connection joins the thin ends, so the tensors kept alive for it are small.
- **Squeeze-and-excitation** reweights channels using globally pooled features, cheaply.
- **Compound scaling** (EfficientNet) scales depth, width and input resolution together by fixed ratios, which beats scaling any one of them alone.

**Hardware-aware architecture search** searches over such blocks for the best accuracy that meets a latency, memory or energy limit measured on the real device. Examples are MnasNet, ProxylessNAS and Once-for-All. MCUNet searched the design space and the inference engine together, to make ImageNet classification fit on an off-the-shelf microcontroller.

## Integer-only inference

Many MCUs have no floating-point unit, or a slow one, so TinyML models run entirely in integers: int8 weights with one scale per output channel, int8 activations with one scale and zero point per tensor, and int32 accumulators. Kernel libraries such as CMSIS-NN use the chips' SIMD instructions to do several 8-bit multiply–adds per cycle.

The one awkward step is the **requantisation** at the end of each layer. The int32 accumulator has scale $s_x s_w$, and the output must be converted to the next layer's int8 scale $s_y$. That means multiplying by a real number:

$$M = \frac{s_x\, s_w}{s_y}$$

and then computing $y = z_y + \operatorname{round}(M \cdot \text{acc})$, clamped to the int8 range. To avoid floats, $M$ is stored as a 32-bit integer multiplier and a shift: write $M = m \cdot 2^{e}$ with $m$ between 0.5 and 1, store $m$ as the integer $m_0 = \operatorname{round}(m \cdot 2^{31})$, and compute the product with an integer multiply followed by a rounding right shift. This scheme, from Jacob and colleagues at Google in 2018, is still how integer inference works on phones and MCUs. Biases are stored as int32 with scale $s_x s_w$, so they can be added straight to the accumulator.

## Where the energy goes

Arithmetic is cheap. Moving data is not. These are approximate figures for a 45 nm chip, from Horowitz's widely cited measurements:

| Operation | Energy |
|---|---|
| 8-bit integer add | 0.03 pJ |
| 32-bit integer add | 0.1 pJ |
| 8-bit integer multiply | 0.2 pJ |
| 32-bit float multiply | 3.7 pJ |
| 32-bit read from a small SRAM | 5 pJ |
| 32-bit read from DRAM | 640 pJ |

Reading a value from DRAM costs over a hundred times more than multiplying it in floating point, and three thousand times more than an 8-bit multiply. Newer chips have smaller numbers but similar ratios. Three rules follow, and they apply equally to data-centre accelerators:
- **Keep data on chip.** MCUs have no DRAM at all, which is part of why they are so frugal.
- **Reuse every value you load,** as tiling does.
- **Use fewer bits.** An 8-bit model moves a quarter of the bytes of an fp32 one, and its multiplies cost a fraction as much.

Battery life is a budget too. Average power is the energy per inference times the inference rate, plus the power drawn while asleep. A coin cell holds roughly 225 mAh at 3 V, about 2.4 kJ. Duty cycling stretches it: the chip sleeps, wakes on a timer or a sensor interrupt, runs one inference, and sleeps again. **Cascades** stretch it further. A tiny always-on model, such as a voice-activity detector, decides when to wake a larger and more accurate one.

## Runtimes and compilers

- **Interpreters.** TensorFlow Lite for Microcontrollers (now part of LiteRT) reads a serialised model and runs each operator from a kernel library. All tensors live in a single statically allocated **arena**, planned ahead of time from their lifetimes, because there's no dynamic memory allocation.
- **Compilers.** Research engines such as MCUNet's TinyEngine, and some chip makers' own tools, generate code specialised to one model. They remove the interpreter's overhead, fuse operators, and can run depthwise convolutions in place, which saves both time and memory.
- **On phones,** Core ML, LiteRT and ExecuTorch hand the work to the GPU or neural accelerator, for operations the accelerator supports.
- **Accelerators** have reached small devices too: Arm's Ethos-U micro-NPUs sit beside Cortex-M cores, and Google's Edge TPU runs int8 models at a couple of watts.

## Learning on the device

Most edge devices only run inference. Training on them is hard, because backpropagation needs activations stored for the backward pass, and optimiser state too. A few techniques make limited on-device learning practical:
- **Update only what's cheap.** Fine-tune only the biases, or a small added module, as TinyTL does. Bias updates don't need the stored activations that weight updates do.
- **Update only what matters.** Sparse updates train only the layers and channels found most useful offline. MCUNetV3 showed training within 256 KB of memory this way.
- **Learn across many devices.** Federated learning trains a shared model across many devices without collecting their data. Each device computes an update locally and only the updates are combined, often with secure aggregation and differential privacy.

:::exercise
id: tinyml-budget
title: Fit a model on a microcontroller
--- prompt
Implement the arithmetic of a TinyML deployment in Python (NumPy is optional).

- `conv_macs(h, w, c_in, c_out, k)`: multiply–adds of a standard `k × k` convolution with an `h × w` output.
- `separable_macs(h, w, c_in, c_out, k)`: multiply–adds of a depthwise `k × k` convolution followed by a pointwise one.
- `peak_activation_bytes(shapes, bytes_per_value)`: for a sequential network whose activations have the given shapes (the input first), the peak memory when each layer's input and output must be in memory together.
- `quantize_multiplier(M)`: for `0 < M < 1`, return `(m0, e)`, where `M ≈ m0 × 2^(e − 31)` and `m0` is an integer from `2^30` up to, but not including, `2^31`.
- `requantize(acc, m0, e, zero_point)`: convert an int32 accumulator to int8 using integer arithmetic only: `round(acc × m0 × 2^(e − 31))`, with halves rounded up, plus `zero_point`, clamped to `−128 … 127`.
- `battery_days(capacity_mah, volts, joules_per_inference, inferences_per_second, sleep_watts)`: how many days the battery lasts.
--- starter
def conv_macs(h, w, c_in, c_out, k):
    return h * w * c_in * c_out


def separable_macs(h, w, c_in, c_out, k):
    return conv_macs(h, w, c_in, c_out, k) // 2


def peak_activation_bytes(shapes, bytes_per_value=1):
    sizes = [1] * len(shapes)
    for i, shape in enumerate(shapes):
        for d in shape:
            sizes[i] *= d
    return max(sizes) * bytes_per_value


def quantize_multiplier(M):
    return int(M * 2 ** 31), 0


def requantize(acc, m0, e, zero_point):
    return int(acc * m0 / 2 ** 31) + zero_point


def battery_days(capacity_mah, volts, joules_per_inference, inferences_per_second, sleep_watts):
    return capacity_mah / (joules_per_inference * inferences_per_second) / 24
--- solution
import math


def conv_macs(h, w, c_in, c_out, k):
    return h * w * c_in * c_out * k * k


def separable_macs(h, w, c_in, c_out, k):
    return h * w * c_in * k * k + h * w * c_in * c_out


def peak_activation_bytes(shapes, bytes_per_value=1):
    sizes = [math.prod(shape) * bytes_per_value for shape in shapes]
    return max(a + b for a, b in zip(sizes, sizes[1:]))


def quantize_multiplier(M):
    m, e = math.frexp(M)
    m0 = round(m * 2 ** 31)
    if m0 == 2 ** 31:
        m0 //= 2
        e += 1
    return m0, e


def requantize(acc, m0, e, zero_point):
    shift = 31 - e
    y = (acc * m0 + (1 << (shift - 1))) >> shift
    return max(-128, min(127, y + zero_point))


def battery_days(capacity_mah, volts, joules_per_inference, inferences_per_second, sleep_watts):
    joules = capacity_mah / 1000 * 3600 * volts
    watts = joules_per_inference * inferences_per_second + sleep_watts
    return joules / watts / 86400
--- tests
assert conv_macs(32, 32, 64, 128, 3) == 75_497_472, f"H × W × C_in × C_out × k². Got {conv_macs(32, 32, 64, 128, 3)}"
sep = separable_macs(32, 32, 64, 128, 3)
assert sep == 8_978_432, f"Depthwise (H·W·C_in·k²) plus pointwise (H·W·C_in·C_out). Got {sep}"
ratio = sep / conv_macs(32, 32, 64, 128, 3)
assert abs(ratio - (1 / 128 + 1 / 9)) < 1e-12, "The ratio should be 1/C_out + 1/k²"

shapes = [(96, 96, 3), (48, 48, 16), (48, 48, 96), (24, 24, 24)]
peak = peak_activation_bytes(shapes, 1)
assert peak == 258_048, f"The worst pair is 48×48×16 in and 48×48×96 out: 36,864 + 221,184 bytes. Got {peak}"
assert peak_activation_bytes(shapes, 4) == 4 * 258_048, "fp32 activations take four times as much"

m0, e = quantize_multiplier(0.0005)
assert 2 ** 30 <= m0 < 2 ** 31, f"m0 must lie in [2^30, 2^31). Got {m0}"
assert e == -10 and m0 == 1_099_511_628, f"0.0005 = 0.512 × 2^-10, so m0 = round(0.512 × 2^31). Got {m0}, {e}"
for M in [0.9999999999, 0.25, 0.3, 1e-6]:
    m0, e = quantize_multiplier(M)
    assert 2 ** 30 <= m0 < 2 ** 31 and abs(m0 * 2.0 ** (e - 31) - M) <= M * 2 ** -30, f"Bad representation of {M}: {m0}, {e}"

m0, e = quantize_multiplier(0.0005)
assert requantize(12_345, m0, e, -5) == 1, f"12,345 × 0.0005 = 6.17, which rounds to 6, then add the zero point −5. Got {requantize(12_345, m0, e, -5)}"
assert requantize(-4_321, m0, e, 3) == 1, "−2.16 rounds to −2; add 3"
assert requantize(10_000_000, m0, e, 0) == 127 and requantize(-10_000_000, m0, e, 0) == -128, "Clamp to the int8 range"
assert requantize(1_000, m0, e, 0) == 1, "Exactly one half rounds up (here 0.5 + a hair)"
for acc in range(-250_000, 250_000, 7_919):
    got = requantize(acc, m0, e, 0)
    assert abs(got - acc * 0.0005) <= 0.5 + 1e-6, f"acc={acc}: {acc * 0.0005:.3f} should round to the nearest integer. Got {got}"
assert isinstance(requantize(12_345, m0, e, 0), int), "Return a Python int"

days = battery_days(225, 3.0, 1e-3, 1.0, 10e-6)
assert abs(days - 27.85) < 0.01, f"2,430 J at 1.01 mW lasts about 27.85 days. Got {days:.2f}"
assert battery_days(225, 3.0, 1e-3, 0.1, 10e-6) > 9 * days, "Ten times fewer inferences should last almost ten times longer"
--- hint
`math.frexp(M)` returns `(m, e)` with `M = m × 2^e` and `0.5 ≤ m < 1`. Scale `m` by `2^31` and round; if that rounds up to exactly `2^31`, halve it and add one to `e`. To requantise with integers, add half of `2^shift` before shifting right by `shift = 31 − e`: Python's `>>` rounds down, so this rounds halves up.
:::

:::quiz
Q: On a microcontroller, where do a model's weights and its activations usually live?
+ Weights in flash, activations in SRAM
- Both in SRAM
- Both in flash
- Weights in SRAM, activations in flash
E: Flash is large but read-only while running; SRAM is small but writable. So the two budgets are checked separately: model size against flash, peak activations against SRAM.

Q: A 3 × 3 convolution with 64 output channels is replaced by a depthwise-separable one. Roughly what fraction of the multiply–adds remain, as a percentage?
= 12.7 ~ 0.3
E: 1/64 + 1/9 ≈ 0.0156 + 0.1111 = 0.127.

Q: A sequential network's activations are 30 KB, 120 KB, 60 KB and 10 KB, in order. What is its peak activation memory in KB, if each layer holds only its input and output?
= 180 ~ 0
E: The pairs are 150, 180 and 70 KB; the peak is the largest, 180 KB.

Q: Why does integer-only inference store the requantisation factor M as an integer multiplier and a shift?
+ So the whole layer runs without floating point
- Because M is always a power of two, so that a shift is enough
- To make M more accurate than a 32-bit float could ever be
- Because int8 can't hold the accumulator
E: Many microcontrollers lack a fast floating-point unit. A 32-bit fixed-point multiplier and a rounding shift give the same result in integer instructions.

Q: Using the 45 nm energy figures, roughly how many 8-bit integer multiplies cost the same energy as one 32-bit read from DRAM?
= 3200 ~ 100
E: 640 pJ / 0.2 pJ = 3,200. Moving data dominates, which is why reuse and fewer bits matter so much.

Q: A phone with 60 GB/s of memory bandwidth runs a 3-billion-parameter model with 4-bit weights. What is the upper bound on tokens per second when decoding a single sequence?
= 40 ~ 1
E: The weights take 1.5 GB, and decoding reads them all for every token: 60 / 1.5 = 40 tokens per second, before any other overhead.

Q: Why are bias-only updates much cheaper to train on a device than weight updates?
+ They don't need the layer's stored activations
- Biases have no gradient, so there's nothing to compute
- Biases are stored in flash, where writing costs nothing
- Bias updates don't need a loss function or a backward pass
E: A weight's gradient is the output gradient times the layer's input, so the input must be kept from the forward pass. A bias's gradient is just the output gradient.
:::
