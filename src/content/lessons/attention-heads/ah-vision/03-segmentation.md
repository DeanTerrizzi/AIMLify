---
id: segmentation
title: Segmentation
summary: Labelling every pixel. Semantic, instance and panoptic segmentation, fully convolutional networks and upsampling, U-Net, dilated convolutions, Mask R-CNN, losses for imbalanced pixels, IoU and Dice, and promptable foundation models like Segment Anything.
minutes: 24
xp: 90
tags: vision, segmentation, u-net, mask r-cnn, dice, iou, sam
added: 0.5.0
---

Detection draws boxes. **Segmentation** goes down to the pixel: which pixels are road, which are this car, where exactly the tumour's edge is. It's needed wherever shape matters: medical imaging, satellite maps, photo editing, robotics and autonomous driving.

## Three kinds of segmentation

- **Semantic segmentation** gives every pixel a class. Two touching cars are one blob of "car".
- **Instance segmentation** separates individual objects, usually only countable "things" like people and cars, each with its own mask.
- **Panoptic segmentation** does both. Every pixel gets a class, and pixels of countable things also get an instance id. Amorphous "stuff" such as sky, grass and road only gets a class.

## Fully convolutional networks and upsampling

A classifier ends in dense layers that throw away *where* things are. A **fully convolutional network** (FCN, 2015) replaces them with convolutions, so the output is a coarse grid of class scores, one per location. Upsampling then brings it back to the input's size, and fusing in earlier, higher-resolution feature maps sharpens the boundaries.

There are two common ways to upsample:

- **Interpolation**, such as bilinear. It's smooth and has no parameters, and is usually followed by a convolution.
- **Transposed convolution**, a learned upsampler. It turns an $n \times n$ map into one of size $(n - 1)s - 2p + k$ for stride $s$, padding $p$ and kernel $k$. When the kernel size isn't divisible by the stride, it can leave checkerboard artefacts, which is why "resize, then convolve" is often preferred.

## U-Net

**U-Net** (2015) was designed for biomedical images with only a few dozen labelled examples. It has two halves:

- a **contracting path** that halves the resolution and doubles the channels at each stage, capturing context;
- an **expanding path** that upsamples back to full resolution.

At each resolution, a **skip connection** concatenates the encoder's features onto the decoder's. The decoder then has both the "what" from deep layers and the precise "where" from shallow ones, which gives sharp boundaries. With heavy augmentation it trains well on tiny datasets.

U-Net is still the default in medical imaging. It's also the classic denoising network inside diffusion models.

## Keeping resolution: dilated convolutions

Pooling grows the receptive field but loses resolution. A **dilated** (or atrous) convolution spaces out the kernel's taps instead. A 3×3 kernel with dilation $d$ covers a square of side

$$k_{\text{eff}} = k + (k - 1)(d - 1)$$

so dilation 2 covers 5×5 with only 9 weights. The DeepLab models used dilated convolutions to keep feature maps large. Their **atrous spatial pyramid pooling** runs several dilation rates in parallel to see context at several scales.

Stacking layers whose dilations share a factor (2, 2, 2) samples a sparse grid and misses pixels between the taps. Mixing rates such as 1, 2 and 3 avoids these "gridding" holes.

## Instance segmentation: Mask R-CNN

**Mask R-CNN** (2017) adds a small branch to Faster R-CNN. For each detected box, a tiny FCN predicts a 28×28 mask, which is then resized to the box. Two details mattered:

- It predicts a separate binary mask for each class with a sigmoid, so classes don't compete for pixels. The detector's class decides which mask is used.
- **RoIAlign** samples the feature map with bilinear interpolation at exact, unrounded positions. The older RoI pooling rounded coordinates to whole cells, which shifted masks by a few pixels.

## Losses for imbalanced pixels

The plain loss is cross-entropy averaged over pixels. But background usually dominates, and thin structures such as blood vessels or road markings are a tiny fraction of all pixels. Common fixes:

- **weighted cross-entropy**, which gives rare classes larger weights;
- the **focal loss**, as in detection;
- the **Dice loss**, which optimises the overlap directly. With predicted probabilities $p_i$ and true labels $g_i$ (0 or 1):

$$\mathcal{L}_{\text{Dice}} = 1 - \frac{2\sum_i p_i g_i}{\sum_i p_i + \sum_i g_i}$$

The Dice loss doesn't care how many background pixels there are, so it suits small targets. It's often added to cross-entropy, which keeps gradients well behaved early in training.

## Measuring segmentation

| Metric | What it measures | Watch out for |
|---|---|---|
| Pixel accuracy | Share of pixels labelled correctly | Background inflates it: if 95% of pixels are background, predicting it everywhere scores 95% |
| IoU per class (Jaccard) | Overlap ÷ union of predicted and true pixels | Report the mean over classes (**mIoU**) |
| Dice (F1 for pixels) | 2 × overlap ÷ (predicted + true) | Always at least the IoU: $\text{Dice} = 2\,\text{IoU}/(1 + \text{IoU})$ |
| Mask AP | Detection AP, matched by mask IoU | Used for instance segmentation |
| Panoptic quality | Segment quality × recognition quality | Used for panoptic segmentation |

## Foundation models: Segment Anything

**Segment Anything** (SAM, 2023) is a promptable segmentation model. Give it a point, a box or a rough mask and it returns a mask of the object there. It was trained on more than a billion masks over 11 million images, collected by a data engine in which the model helped annotators label more images.

- A heavy ViT image encoder runs once per image. A light prompt decoder then answers each click in milliseconds, fast enough for interactive tools.
- Prompts are ambiguous: a click on a shirt could mean the shirt or the whole person. SAM returns several candidate masks with confidence scores.
- The original SAM doesn't name what it segments, so pair it with a detector or CLIP when you need classes.

SAM 2 (2024) extends the idea to video, carrying a memory of the object from frame to frame. SAM 3 (2025) adds concepts: give it a short phrase such as "striped umbrella", or an example region, and it finds and tracks every match. In practice these models are most valuable as labelling accelerators: an annotator clicks once and corrects, instead of tracing outlines by hand.

:::exercise
id: cv-seg-metrics
title: IoU and Dice for segmentation
--- prompt
Label maps are NumPy integer arrays of the same shape.

- `iou_per_class(pred, true, n_classes)`: a NumPy array of length `n_classes` with each class's IoU. A class absent from both maps has IoU `nan`.
- `mean_iou(pred, true, n_classes)`: the mean of the per-class IoUs, ignoring `nan`.
- `dice(pred_mask, true_mask)`: the Dice score of two boolean masks; return 1.0 when both are empty.
- `soft_dice_loss(probs, target, eps=1e-6)`: the Dice loss from the lesson for predicted probabilities and a 0/1 target, with `eps` added to the numerator and denominator.
--- starter
import numpy as np


def iou_per_class(pred, true, n_classes):
    return np.zeros(n_classes)


def mean_iou(pred, true, n_classes):
    return 0.0


def dice(pred_mask, true_mask):
    return 0.0


def soft_dice_loss(probs, target, eps=1e-6):
    return 1.0
--- solution
import numpy as np


def iou_per_class(pred, true, n_classes):
    out = np.full(n_classes, np.nan)
    for c in range(n_classes):
        p, t = pred == c, true == c
        union = np.logical_or(p, t).sum()
        if union > 0:
            out[c] = np.logical_and(p, t).sum() / union
    return out


def mean_iou(pred, true, n_classes):
    return float(np.nanmean(iou_per_class(pred, true, n_classes)))


def dice(pred_mask, true_mask):
    p, t = np.asarray(pred_mask, bool), np.asarray(true_mask, bool)
    total = p.sum() + t.sum()
    return 1.0 if total == 0 else 2 * np.logical_and(p, t).sum() / total


def soft_dice_loss(probs, target, eps=1e-6):
    inter = (probs * target).sum()
    return 1 - (2 * inter + eps) / (probs.sum() + target.sum() + eps)
--- tests
import numpy as np
true = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 2, 2]])
pred = np.array([[0, 1, 1, 1], [0, 0, 1, 1], [2, 2, 0, 2]])
ious = iou_per_class(pred, true, 4)
assert np.allclose(ious[:3], [3 / 5, 4 / 5, 3 / 4]), f"Expected [0.6, 0.8, 0.75] for classes 0–2, got {ious[:3]}"
assert np.isnan(ious[3]), "Class 3 appears in neither map, so its IoU is nan"
assert abs(mean_iou(pred, true, 4) - (0.6 + 0.8 + 0.75) / 3) < 1e-12, "Ignore nan classes when averaging"
a = np.array([1, 1, 1, 0, 0], bool)
b = np.array([0, 1, 1, 1, 0], bool)
assert abs(dice(a, b) - 2 * 2 / 6) < 1e-12
assert dice(np.zeros(4, bool), np.zeros(4, bool)) == 1.0
iou_ab = 2 / 4
assert abs(dice(a, b) - 2 * iou_ab / (1 + iou_ab)) < 1e-12, "Dice = 2 IoU / (1 + IoU)"
t = np.array([1.0, 1.0, 0.0, 0.0])
assert abs(soft_dice_loss(t.copy(), t)) < 1e-6, "A perfect prediction has loss near 0"
assert abs(soft_dice_loss(1 - t, t) - 1) < 1e-6, "A completely wrong prediction has loss near 1"
assert abs(soft_dice_loss(np.full(4, 0.5), t) - (1 - 2 / 4)) < 1e-6
--- hint
For each class, build two boolean masks, `pred == c` and `true == c`. Their `&` is the intersection and their `|` is the union. `np.nanmean` skips the `nan` entries.
:::

:::quiz
Q: A transposed convolution with kernel 4, stride 2 and padding 1 is applied to a 16 × 16 feature map. What's the output's side length?
= 32
E: (16 − 1) × 2 − 2 × 1 + 4 = 32: it exactly doubles the resolution.

Q: A 3 × 3 convolution with dilation 4 covers a square of what side length?
= 9
E: k + (k − 1)(d − 1) = 3 + 2 × 3 = 9, still with only 9 weights.

Q: A segmentation has an IoU of 0.5 with the ground truth. What's its Dice score?
= 0.6667 ~ 1%
E: Dice = 2 × 0.5 / (1 + 0.5) = 2/3.

Q: In panoptic segmentation, what does a pixel of sky get?
+ A class label only, because sky is "stuff" rather than a countable thing
- A class and an instance id
- Nothing: panoptic segmentation ignores background
- A bounding box
E: Countable things get instance ids; stuff classes only get a class.

Q: Why do U-Net's skip connections help?
+ They give the decoder the precise spatial detail from early layers alongside the context from deep layers
- They reduce the number of parameters to almost zero
- They remove the need for labels
- They make the network invariant to colour
E: Deep features know what is there; shallow features know exactly where the edges are.
:::
