---
id: cnns
title: Convolutional Neural Networks
summary: Why images need convolutions, kernels, stride, padding and channels, pooling, receptive fields and the architectures from LeNet to ResNet.
minutes: 20
xp: 80
tags: cnn, convolution, computer vision
---

A 224 × 224 colour image has 150,528 numbers. Connecting each one to each of 1,000 hidden units would take 150 million weights in the first layer alone, and the network would have to learn separately that a cat in the top-left corner is the same as a cat in the bottom-right. **Convolutional neural networks** solve both problems with two ideas: local connections and shared weights.

## The convolution operation

A **kernel** (filter) is a small grid of weights, say 3 × 3. Slide it across the image; at each position, multiply the overlapping pixels by the kernel weights and sum. The result is a **feature map** that lights up wherever the kernel's pattern appears.

:::widget convolution
{"kernel": "Vertical edges"}
:::

(Strictly, deep-learning libraries compute *cross-correlation*: they don't flip the kernel. Since the weights are learned, the distinction doesn't matter.)

Two properties make convolutions ideal for images:

- **Local connectivity**: each output depends only on a small neighbourhood, matching the local structure of images.
- **Weight sharing**: the same kernel is used everywhere, so a pattern learned in one place is detected in every place (translation equivariance), and the parameter count doesn't depend on the image size.

## Shapes: stride, padding and channels

For input size $H$, kernel size $k$, padding $p$ and stride $s$, the output size is

$$H_{\text{out}} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1.$$

A 3 × 3 kernel with padding 1 and stride 1 keeps the size; stride 2 halves it. Real layers have **channels**: an input with $C_{\text{in}}$ channels (3 for RGB) and $C_{\text{out}}$ kernels, each of shape $C_{\text{in}} \times k \times k$, produce $C_{\text{out}}$ feature maps. That layer has $C_{\text{out}}(C_{\text{in}}k^2 + 1)$ parameters. A 3 × 3 convolution from 64 to 128 channels has about 74,000, however large the image.

## Pooling and receptive fields

**Max pooling** takes the maximum over small windows (typically 2 × 2 with stride 2), halving the spatial size and adding a little tolerance to small shifts. Many modern networks use strided convolutions instead.

Each layer sees a slightly larger region of the original image, its **receptive field**. Two stacked 3 × 3 convolutions see 5 × 5; three see 7 × 7, with fewer parameters than one 7 × 7 layer. Stacking builds a hierarchy: early layers detect edges and colours, middle layers textures and parts, and late layers whole objects.

## Landmark architectures

- **LeNet (1998)**: small CNNs for handwritten digits.
- **AlexNet (2012)**: deep CNN on GPUs that won ImageNet and started the deep-learning boom.
- **VGG (2014)**: deep stacks of 3 × 3 convolutions.
- **ResNet (2015)**: residual connections enabled 50–150+ layers.
- **Vision Transformers (2020)**: cut images into patches and use attention instead of convolutions. With enough data they match or beat CNNs, and hybrids are common.

For many practical vision tasks the answer is to **fine-tune a pretrained model**, which is the subject of the last lesson in this module.

:::exercise
id: dl-conv2d
title: A 2-D convolution layer
--- prompt
Write `conv2d(img, kernel, stride=1, padding=0)` for a single-channel 2-D image and a square kernel, computing cross-correlation (no kernel flip) with zero padding, as deep-learning libraries do. Return the output feature map.
--- starter
import numpy as np

def conv2d(img, kernel, stride=1, padding=0):
    return np.asarray(img, dtype=float)
--- solution
import numpy as np

def conv2d(img, kernel, stride=1, padding=0):
    x = np.pad(np.asarray(img, dtype=float), padding)
    k = np.asarray(kernel, dtype=float)
    kh, kw = k.shape
    out_h = (x.shape[0] - kh) // stride + 1
    out_w = (x.shape[1] - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = x[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(patch * k)
    return out
--- tests
import numpy as np
img = np.arange(16, dtype=float).reshape(4, 4)
k = np.array([[1.0, 0.0], [0.0, -1.0]])
out = conv2d(img, k)
assert out.shape == (3, 3), "A 2 × 2 kernel on a 4 × 4 image with no padding gives 3 × 3"
assert np.allclose(out, -5), "Each output is img[i, j] − img[i+1, j+1] = −5"
assert conv2d(img, np.ones((3, 3)), stride=2, padding=1).shape == (2, 2), "Padding 1, stride 2: (4 + 2 − 3) // 2 + 1 = 2"
from scipy.signal import correlate2d
rng = np.random.default_rng(0)
a, b = rng.normal(size=(9, 7)), rng.normal(size=(3, 3))
assert np.allclose(conv2d(a, b), correlate2d(a, b, mode="valid")), "Should match SciPy's 'valid' cross-correlation"
assert np.allclose(conv2d(a, b, padding=1), correlate2d(a, b, mode="same")), "Padding 1 with a 3 × 3 kernel should match 'same'"
--- hint
Pad with `np.pad(x, padding)`, compute the output size with the formula, then sum `patch * kernel` for each output position.
:::

:::quiz
Q: A 32 × 32 input goes through a 5 × 5 convolution with stride 1 and no padding. What is the output height?
= 28
E: (32 + 0 − 5)/1 + 1 = 28.

Q: How many parameters does a 3 × 3 convolution from 3 input channels to 16 output channels have, including biases?
= 448
E: 16 × (3 × 3 × 3 + 1) = 16 × 28 = 448.

Q: What lets a CNN detect the same pattern anywhere in an image?
+ Using the same kernel at every position
- Max pooling alone, without any convolutions
- Fully connected layers that see the whole image
E: This is called weight sharing. A shared kernel responds to its pattern wherever it appears.

Q: What is the receptive field of two stacked 3 × 3 convolutions (stride 1)?
+ 5 × 5
- 6 × 6
- 3 × 3
- 9 × 9
E: Each extra 3 × 3 layer extends the view by one pixel on each side.
:::
