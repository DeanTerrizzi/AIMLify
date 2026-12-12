---
id: cnn-architectures
title: Modern CNN Architectures
summary: The design ideas behind today's vision backbones and the arithmetic to reason about them. Parameter and compute counts, receptive fields, bottlenecks, residual blocks, depthwise separable convolutions, squeeze-and-excitation, compound scaling, ConvNeXt, and why the training recipe matters as much as the architecture.
minutes: 26
xp: 90
tags: vision, cnn, architecture, resnet, mobilenet, efficientnet, convnext
added: 0.5.0
---

The CNNs lesson introduced convolution, pooling and the landmark networks from LeNet to ResNet. This lesson is about **why** those designs look the way they do. You'll learn to count a layer's parameters and compute in your head, follow a receptive field through a network, and choose a backbone for a job.

## Counting parameters and compute

A convolution with $k \times k$ kernels, $C_{\text{in}}$ input channels and $C_{\text{out}}$ output channels has

$$\text{params} = k^2 C_{\text{in}} C_{\text{out}} + C_{\text{out}}$$

where the last term is the biases. Each output value needs $k^2 C_{\text{in}}$ multiply-accumulates (MACs), and there are $C_{\text{out}} H_{\text{out}} W_{\text{out}}$ output values:

$$\text{MACs} = k^2 C_{\text{in}} C_{\text{out}} \, H_{\text{out}} W_{\text{out}}$$

Two consequences shape every architecture:

- **Parameters don't depend on image size; compute does.** A 3×3 convolution from 256 to 256 channels has 590 thousand weights whatever the input. On a 56×56 feature map it costs 1.85 billion MACs.
- **Halving the resolution quarters the compute.** So networks downsample in stages and **double the channels each time** they halve the resolution. Compute per layer then stays roughly constant, because $(2C)^2 / 4 = C^2$.

## Receptive fields and stacked small kernels

The **receptive field** of a unit is the patch of input pixels that can influence it. VGG (2014) showed you rarely need big kernels: two stacked 3×3 layers see a 5×5 patch, and three see 7×7. The stack uses fewer weights ($2 \cdot 9C^2 = 18C^2$ against $25C^2$ for one 5×5 layer) and adds a nonlinearity between the layers.

Strides grow the receptive field quickly. Track two numbers through the network, the receptive field $r$ and the **jump** $j$ (the distance in input pixels between neighbouring units), starting from $r = j = 1$. A layer with kernel $k$ and stride $s$ updates them as

$$r \leftarrow r + (k - 1)\,j, \qquad j \leftarrow j \cdot s$$

Deep in a ResNet the theoretical receptive field covers the whole image. The *effective* receptive field is much smaller: pixels near the centre of the patch have far more influence than those at its edge.

## 1×1 convolutions and bottlenecks

A 1×1 convolution mixes channels at each pixel separately: it's a small linear layer applied everywhere. Inception (2014) used 1×1 layers to shrink the channels before its expensive 3×3 and 5×5 branches.

ResNet's **bottleneck block** does the same thing:

1. A 1×1 layer reduces 256 channels to 64.
2. A 3×3 layer works at 64 channels.
3. A 1×1 layer expands back to 256.

That's about 70 thousand weights, against 1.2 million for two 3×3 layers at 256 channels. Bottlenecks let ResNet-50 and deeper versions stay affordable.

## Residual connections, revisited

A residual block computes $y = x + F(x)$. The identity path lets gradients flow straight through, so networks with 100 or more layers train, and each block only has to learn a *correction* to its input. When the shape changes, the shortcut gets a strided 1×1 projection.

**Pre-activation** ordering (normalise, activate, then convolve) keeps the identity path completely clean and helped very deep ResNets train.

**Batch normalisation** normalises each channel using statistics of the current batch during training, and stored running averages at inference. Forgetting to switch to evaluation mode is a classic bug: predictions change with the batch. With very small batches, as in detection and segmentation, use **group normalisation** or **layer normalisation** instead.

## Depthwise separable convolutions

A standard convolution filters space and mixes channels in one step. A **depthwise separable** convolution splits them:

- a **depthwise** $k \times k$ convolution filters each channel on its own;
- a **pointwise** 1×1 convolution then mixes the channels.

Its parameter count is $k^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}$. As a fraction of a standard convolution's, that's

$$\frac{1}{C_{\text{out}}} + \frac{1}{k^2}$$

which is about one ninth for 3×3 kernels with many channels. MobileNet (2017) was built from these layers. MobileNetV2 added **inverted residuals**: expand the channels about six times, filter depthwise, then project back down with no activation (a "linear bottleneck").

:::callout warning Fewer FLOPs is not the same as faster
A depthwise convolution does very little arithmetic per byte it reads, so on GPUs it's limited by memory bandwidth, not compute. A model with eight times fewer FLOPs can be only slightly faster. Always measure latency on the hardware you'll deploy to.
:::

## Channel attention and compound scaling

A **squeeze-and-excitation** (SE) block re-weights channels:

1. Average each channel over the whole image (squeeze).
2. Pass the result through a tiny two-layer network ending in a sigmoid (excite).
3. Multiply each channel by its weight.

It adds little compute and gives a consistent gain. SENet won the last ImageNet challenge, in 2017.

**EfficientNet** (2019) asked how to scale a network up. Making it only deeper, only wider or only higher-resolution gives diminishing returns, so it scales all three together with one knob $\phi$:

$$\text{depth} \propto \alpha^\phi, \qquad \text{width} \propto \beta^\phi, \qquad \text{resolution} \propto \gamma^\phi$$

The constants satisfy $\alpha \beta^2 \gamma^2 \approx 2$, so each step of $\phi$ roughly doubles the FLOPs. A small grid search on the base model found $\alpha = 1.2$, $\beta = 1.1$ and $\gamma = 1.15$.

## ConvNeXt: a CNN with transformer-era habits

When vision transformers overtook CNNs, it wasn't clear how much was due to attention itself. ConvNeXt (2022) modernised a ResNet one step at a time with choices borrowed from transformers:

- a "patchify" stem (a 4×4 convolution with stride 4);
- large 7×7 depthwise kernels;
- inverted bottlenecks;
- fewer normalisation and activation layers, with layer norm and GELU;
- AdamW and long training with heavy augmentation.

The result matched the Swin transformer at similar compute. Much of the transformers' advantage in vision came from training recipes and design details that a CNN can adopt too.

## The training recipe matters as much as the architecture

Modern ImageNet recipes combine:

- **augmentation**: random resized crops, flips and colour jitter, plus automated policies such as RandAugment;
- **label-mixing methods**: **mixup** blends two images and their labels, and **CutMix** pastes a patch of one image into another and mixes the labels by area;
- **regularisation**: label smoothing, stochastic depth (randomly skipping residual blocks), and an exponential moving average of the weights;
- **long schedules** with warm-up and cosine decay.

Retrained with such a recipe, the same ResNet-50 architecture rose from about 76% to about 80% ImageNet top-1 accuracy. When you compare architectures, compare them under the same recipe.

## Choosing a backbone

| Situation | Sensible starting point |
|---|---|
| Phones and edge devices | MobileNetV3 or EfficientNet-Lite, at a lower input resolution |
| General transfer learning | A pretrained ResNet-50, ConvNeXt-Tiny or ViT-Base |
| Detection and segmentation | A backbone with multi-scale features, such as ResNet or ConvNeXt with a feature pyramid, or Swin |
| Huge data and multimodal models | A vision transformer |

:::exercise
id: cv-conv-cost
title: The cost of a convolution
--- prompt
Write four helpers for reasoning about CNNs:

- `conv_params(k, c_in, c_out, bias=True)`: the number of parameters of a $k \times k$ convolution from `c_in` to `c_out` channels, including one bias per output channel when `bias` is true.
- `conv_macs(k, c_in, c_out, h_out, w_out)`: its multiply-accumulates for an output of size `h_out` × `w_out`.
- `separable_params(k, c_in, c_out)`: the parameters of a depthwise separable convolution (depthwise $k \times k$ then pointwise 1×1), with no biases.
- `receptive_field(layers)`: `layers` is a list of `(kernel, stride)` pairs, applied in order. Return the receptive field in input pixels of one unit after the last layer (1 for an empty list).
--- starter
def conv_params(k, c_in, c_out, bias=True):
    return 0


def conv_macs(k, c_in, c_out, h_out, w_out):
    return 0


def separable_params(k, c_in, c_out):
    return 0


def receptive_field(layers):
    return 1
--- solution
def conv_params(k, c_in, c_out, bias=True):
    return k * k * c_in * c_out + (c_out if bias else 0)


def conv_macs(k, c_in, c_out, h_out, w_out):
    return k * k * c_in * c_out * h_out * w_out


def separable_params(k, c_in, c_out):
    return k * k * c_in + c_in * c_out


def receptive_field(layers):
    r, jump = 1, 1
    for kernel, stride in layers:
        r += (kernel - 1) * jump
        jump *= stride
    return r
--- tests
assert conv_params(3, 64, 128) == 73856, "9 × 64 × 128 weights plus 128 biases"
assert conv_params(1, 256, 64, bias=False) == 16384
assert conv_macs(3, 256, 256, 56, 56) == 1849688064, "590 thousand weights, each used at 56 × 56 positions"
assert conv_macs(3, 256, 256, 28, 28) * 4 == conv_macs(3, 256, 256, 56, 56), "Halving the resolution quarters the compute"
assert separable_params(3, 256, 256) == 67840
ratio = separable_params(3, 256, 256) / conv_params(3, 256, 256, bias=False)
assert abs(ratio - (1 / 256 + 1 / 9)) < 1e-12, f"Expected about 0.115 of a standard convolution, got {ratio:.3f}"
assert receptive_field([]) == 1
assert receptive_field([(3, 1), (3, 1)]) == 5, "Two 3×3 layers see 5×5"
assert receptive_field([(3, 1)] * 3) == 7
assert receptive_field([(7, 2), (3, 2), (3, 1), (3, 1)]) == 27, "Strides multiply the jump: 1 → 7 → 11 → 19 → 27"
--- hint
Keep two numbers as you loop over the layers: the receptive field `r` and the jump (the product of the strides so far). Each layer adds `(kernel - 1) * jump` to `r` *before* its own stride is multiplied in.
:::

:::quiz
Q: How many weights (no biases) does a 3×3 convolution from 128 to 256 channels have?
= 294912
E: 3 × 3 × 128 × 256 = 294,912. The count is the same for any image size.

Q: Why does VGG stack two 3×3 convolutions instead of using one 5×5?
+ They see the same 5×5 patch with fewer weights and an extra nonlinearity
- Two layers always run faster than one
- 5×5 kernels can't be trained with backpropagation
- It removes the need for pooling
E: 18C² weights against 25C², and a ReLU in between makes the pair more expressive.

Q: A depthwise separable 3×3 convolution maps 256 channels to 256. What fraction of a standard 3×3 convolution's weights does it use?
= 0.115 ~ 2%
E: (9 × 256 + 256 × 256) / (9 × 256 × 256) = 1/256 + 1/9 ≈ 0.115.

Q: Your new mobile model needs eight times fewer FLOPs than ResNet-50 but runs only 1.5 times faster on a GPU. What's the most likely reason?
+ Its depthwise convolutions do little arithmetic per byte moved, so memory bandwidth limits them
- FLOPs are always counted wrongly for CNNs
- GPUs can't run depthwise convolutions at all
- Fewer FLOPs always means proportionally lower latency, so the measurement must be wrong
E: Low arithmetic intensity makes depthwise layers memory-bound. Measure latency on the target hardware.

Q: Which of these help very deep CNNs train? (Select all that apply.)
+ Residual connections
+ Normalisation layers
- Removing every nonlinearity
- Replacing all 3×3 kernels with 11×11 kernels
E: Identity shortcuts keep gradients flowing, and normalisation keeps activations in a healthy range.

Q: What did ConvNeXt suggest about vision transformers' early lead over CNNs?
+ Much of it came from training recipes and design details that CNNs can adopt
- Attention is the only thing that matters in vision
- CNNs can't use large kernels
- Transformers need less data than CNNs
E: A ResNet modernised step by step with transformer-era choices matched Swin at similar compute.
:::
