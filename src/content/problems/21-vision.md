---
topic: vision
---

:::problem
id: vis-dilated-receptive-field
title: Receptive Field with Dilation
difficulty: 3
tags: convolutions, dilation, receptive field
answer: 1 + 2*(1+2+4)
tolerance: 0
source: AIMLify
added: 0.5.0
--- prompt
Three 3×3 convolutions with stride 1 are stacked, with dilation rates 1, 2 and 4. What is the receptive field of one output pixel, in pixels along each side?
--- hint
A 3×3 convolution with dilation $r$ widens the receptive field by $2r$.
--- solution
$1 + 2(1 + 2 + 4) = 15$. With ordinary 3×3 layers you'd need 7 layers for the same reach. Doubling the dilation at every layer grows the receptive field exponentially with depth without losing resolution, which is why segmentation and audio models use them.
:::

:::problem
id: vis-separable-cost
title: The Cost of a Depthwise Separable Convolution
difficulty: 3
tags: convolutions, efficiency, mobilenet
answer: (9*256 + 256*256)/(9*256*256)
tolerance: 2%
source: AIMLify
added: 0.5.0
--- prompt
A 3×3 convolution maps 256 channels to 256 channels. A depthwise separable version does a 3×3 depthwise convolution followed by a 1×1 convolution from 256 to 256 channels. Per output position, what fraction of the standard convolution's multiply-adds does it need?
--- hint
Standard: $9 \times 256 \times 256$. Separable: $9 \times 256 + 256 \times 256$.
--- solution
$(2{,}304 + 65{,}536) / 589{,}824 \approx 0.115$, nearly 9 times cheaper. Most of the remaining cost is the 1×1 convolution, which is why efficient architectures also shrink or group the 1×1 layers. Fewer multiply-adds don't always mean proportionally faster: depthwise convolutions have low arithmetic intensity and often run below peak on GPUs.
:::

:::problem
id: vis-batchnorm-detection
title: BatchNorm with Two Images per GPU
difficulty: 3
tags: batch normalisation, detection, small batches
source: AIMLify
added: 0.5.0
--- prompt
An object detector trains on high-resolution images, so each GPU fits only 2 images. Accuracy is poor, and the problem goes away with frozen normalisation statistics. What's going on, and what are the usual fixes?
--- choices
+ Statistics from 2 images are too noisy; use GroupNorm
- The learning rate is too low for such large images; increase it
- Detectors can't use normalisation layers; remove them all
- The images are too large to learn from; downscale all of them
--- hint
What does BatchNorm estimate from each batch?
--- solution
BatchNorm normalises with the mean and variance of the current batch. With 2 images, those estimates are noisy during training and don't match the running averages used at test time. GroupNorm normalises within each image, so it doesn't depend on batch size; synchronised BatchNorm computes statistics across all GPUs; freezing keeps the pretrained statistics.
:::

:::problem
id: vis-small-dataset
title: 2,000 Images of a New Domain
difficulty: 2
tags: transfer learning, fine-tuning
source: AIMLify
added: 0.5.0
--- prompt
You have 2,000 labelled photos of circuit boards, sorted into 5 defect classes. What's the best starting point?
--- choices
+ Start from a pretrained network, and train a linear classifier on its features
- Train a large network from scratch, because circuit boards look nothing like ordinary photos
- Use k-nearest neighbours on raw pixels
- Collect a million more images before starting
--- hint
Pretrained features capture edges, textures and shapes that transfer across domains.
--- solution
Pretrained features give a strong baseline in minutes, and the linear probe tells you how well they transfer. Fine-tuning everything with a learning rate around a tenth of the original, plus augmentation, usually adds more. Training from scratch on 2,000 images overfits badly. If the domain is very different from natural photos, self-supervised pretraining on your own unlabelled images can help.
:::

:::problem
id: vis-label-preserving-augmentation
title: Augmentations That Change the Label
difficulty: 2
tags: data augmentation, label noise
source: AIMLify
added: 0.5.0
--- prompt
For which task is a random horizontal flip a **harmful** augmentation?
--- choices
+ Recognising handwritten letters such as "b" and "d"
- Classifying photos of cats and dogs
- Detecting cars in street scenes
- Recognising bird species
--- hint
Does flipping the image change the right answer?
--- solution
A mirrored "b" is a "d", so flipping creates mislabelled examples. Every augmentation encodes an assumption that the label doesn't change, and it's worth checking for each task: vertical flips are wrong for street scenes, colour jitter for tasks where colour matters (ripe fruit), and crops can remove the object entirely.
:::

:::problem
id: vis-map-thresholds
title: What mAP@[.5:.95] Rewards
difficulty: 2
tags: object detection, evaluation, map
source: AIMLify
added: 0.5.0
--- prompt
Detector A has a higher mAP at IoU 0.5 than detector B, but B has a higher mAP averaged over IoU thresholds 0.5, 0.55, ..., 0.95. What does that suggest?
--- choices
+ A finds objects roughly but places its boxes less precisely; B's boxes fit the objects more tightly
- A is better in every way
- B finds more objects but with more false positives
- The two metrics measure the same thing, so one of them is wrong
--- hint
What changes as the IoU threshold rises?
--- solution
At IoU 0.5 a loosely placed box counts as correct; at 0.9 only tight boxes do. Averaging over thresholds rewards precise localisation. Which matters depends on the application: counting people needs only rough boxes, while robotic grasping or measuring objects needs tight ones.
:::

:::problem
id: vis-average-precision
title: Average Precision by Hand
difficulty: 3
tags: object detection, average precision, ranking
answer: (1 + 2/3 + 3/5)/3
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
An image has 3 objects. The detector's 5 detections, sorted by confidence, are: correct, wrong, correct, wrong, correct. Average precision is the mean, over the 3 objects, of the precision at the rank where each is found. What is it?
--- hint
Precision at each correct detection: correct so far divided by detections so far.
--- solution
The correct detections come at ranks 1, 3 and 5, with precisions $1/1$, $2/3$ and $3/5$. Their mean is $(1 + 0.667 + 0.6)/3 \approx 0.756$. Benchmarks often interpolate the precision–recall curve first, which gives slightly different numbers, so always compare AP computed the same way.
:::

:::problem
id: vis-dice-by-hand
title: Dice Score by Hand
difficulty: 1
tags: segmentation, dice, iou
answer: 2*30/(40+60)
tolerance: 0.01
source: AIMLify
added: 0.5.0
--- prompt
A predicted tumour mask covers 40 pixels, the true mask 60 pixels, and they overlap in 30 pixels. What is the Dice coefficient, $2|A \cap B| / (|A| + |B|)$?
--- hint
Twice the overlap over the sum of the sizes.
--- solution
$60 / 100 = 0.6$. The IoU of the same masks is $30/70 \approx 0.43$. Dice and IoU always rank predictions the same way ($\text{Dice} = 2\,\text{IoU}/(1 + \text{IoU})$), but Dice is larger, so don't compare a Dice score from one paper with an IoU from another.
:::

:::problem
id: vis-tiny-lesions
title: Segmenting Something Tiny
difficulty: 2
tags: segmentation, class imbalance, losses
source: AIMLify
added: 0.5.0
--- prompt
In a segmentation task, lesions cover 0.5% of each image's pixels. A model trained with plain pixel-wise cross-entropy predicts "background" everywhere and gets 99.5% pixel accuracy. What should you change?
--- choices
+ Use a loss that counts overlap with the lesions, such as Dice
- Train longer with the same loss, because small objects are always learned last
- Report pixel accuracy, which is already excellent
- Downsample the images, so that lesions take up a larger share of the pixels
--- hint
Which metric would notice that the model never finds a lesion?
--- solution
A weighted or focal loss also helps, and Dice is often combined with cross-entropy. Pixel accuracy is dominated by the background, and so is unweighted cross-entropy. A Dice loss directly rewards overlap with the lesions, however small. Reporting per-class Dice and the share of lesions detected at all tells you whether the model is actually useful.
:::

:::problem
id: vis-unet-skips
title: Why U-Net Has Skip Connections
difficulty: 2
tags: segmentation, u-net, architectures
source: AIMLify
added: 0.5.0
--- prompt
In a U-Net, feature maps from the downsampling path are concatenated into the upsampling path at the same resolution. Why?
--- choices
+ To bring back the fine detail that downsampling loses
- To reduce the number of parameters in the upsampling path
- To make the network train faster, as fewer layers are needed
- To let the network give one label to the image as a whole
--- hint
What does the decoder lack when it starts from the bottleneck?
--- solution
The bottleneck knows *what* is in the image but only coarsely *where*. The skip connections reinject the precise locations from early layers, and the decoder combines both. Without them, predicted masks are blurry at the edges.
:::

:::problem
id: vis-vit-resolution
title: Fine-Tuning a ViT at Higher Resolution
difficulty: 3
tags: vision transformers, positional embeddings, resolution
source: AIMLify
added: 0.5.0
--- prompt
A Vision Transformer pretrained at 224 px with 16 px patches is fine-tuned at 384 px. What has to change, and what does it cost?
--- choices
+ The positional embeddings are resized to 24 × 24, and attention costs about 8.6 times more
- Nothing: ViTs work at any resolution unchanged, and the cost grows only in line with the number of patches
- The patch size must change to 27 px to keep 196 patches
- The class token must be removed
--- hint
Count the patches at each resolution.
--- solution
$384/16 = 24$ patches per side, 576 in total instead of 196. The pretrained positional embeddings exist only for a 14 × 14 grid, so they're resized with 2-D interpolation. Attention scales with the square of the number of tokens, so it costs $(576/196)^2 \approx 8.6$ times as much, though the higher resolution usually improves accuracy.
:::

:::problem
id: vis-contrastive-temperature
title: The Temperature in Contrastive Learning
difficulty: 3
tags: self-supervised learning, contrastive learning, temperature
source: AIMLify
added: 0.5.0
--- prompt
In a contrastive loss, similarities are divided by a temperature $\tau$ before the softmax. What does lowering $\tau$ do?
--- choices
+ It makes the loss concentrate on the hardest negatives
- It makes all negatives count equally, however similar they are to the anchor
- It adds more negatives to each batch
- It makes training faster without changing what the loss rewards
--- hint
Dividing by a small number spreads the logits apart.
--- solution
With a low temperature, the most similar negatives dominate the loss and its gradients, pushing the model to separate hard cases. Too low, and the model is pushed to separate even near-duplicates and semantically similar images, which can hurt. Typical values are around 0.05 to 0.2, and some methods learn it.
:::

:::problem
id: vis-linear-probe
title: Linear Probe or Fine-Tuning?
difficulty: 2
tags: self-supervised learning, evaluation, representations
source: AIMLify
added: 0.5.0
--- prompt
Two self-supervised methods are compared. Method A wins when a linear classifier is trained on frozen features; method B wins when the whole network is fine-tuned. What do the two evaluations measure?
--- choices
+ How useful the features are as they are, and how good a start they give
- They measure the same thing, so one of the two results has to be a mistake
- Fine-tuning measures only the classifier, and the probe the whole network
- The linear probe measures training speed, and fine-tuning the model's size
--- hint
Masked image modelling methods often probe poorly but fine-tune very well.
--- solution
The linear probe tests the frozen features, and fine-tuning tests the network as a starting point, so the two can differ. Contrastive methods tend to produce features that separate classes linearly, so they shine in linear probes. Masked autoencoders learn features that need some adaptation but transfer extremely well once fine-tuned. Report both, along with few-shot results, because users of the features do different things with them.
:::

:::problem
id: vis-domain-shift
title: Studio Photos, Phone Photos
difficulty: 2
tags: distribution shift, robustness, data collection
source: AIMLify
added: 0.5.0
--- prompt
A product-recognition model trained on clean studio photos gets 95% accuracy on a studio test set, but 70% on photos users take with their phones. What is the most effective response?
--- choices
+ Collect and label phone photos, and use them for training and evaluation
- Train the same model for more epochs, until it reaches the same accuracy on phone photos too
- Increase the model's size
- Tell users to take better photos
--- hint
The training data doesn't look like the data the model sees in use.
--- solution
This is a distribution shift between training and deployment. Augmentation that mimics phone photos (blur, lighting, clutter, odd angles) helps, but real data from the target domain, even a little, helps most. An evaluation set drawn from real use is essential, because the studio test set will keep reporting 95%.
:::

:::problem
id: vis-tta
title: Test-Time Augmentation
difficulty: 1
tags: inference, augmentation, ensembles
source: AIMLify
added: 0.5.0
--- prompt
What is test-time augmentation, and what does it cost?
--- choices
+ Averaging predictions over several altered copies of each image, at several times the cost
- Training for a few more steps on augmented copies of the test images, at the cost of a second training run
- Augmenting the training set at test time
- Removing the augmentations used in training once the model is deployed, at the cost of a little accuracy
--- hint
It's a cheap ensemble.
--- solution
The copies are flipped or cropped versions, for example. Each augmented view gives a slightly different prediction, and averaging reduces variance like a small ensemble. It's common in competitions and in offline settings such as medical imaging, and rarely worth it in latency-sensitive production.
:::

:::problem
id: vis-design-inspection
title: Visual Inspection on a Factory Line
difficulty: 4
tags: system design, anomaly detection, edge deployment
source: Design case
added: 0.5.0
--- prompt
A factory wants a camera system that flags defective parts on a conveyor moving 10 parts per second. Defects are rare (about 1 in 1,000 parts), varied, and new kinds appear. Missed defects are costly; false alarms stop the line for a manual check. Design the system: data, model, thresholds, deployment and monitoring.
--- hint
With 1 defect in 1,000, you'll have far more good parts than defects to learn from.
--- hint
Each frame must be processed in under 100 ms, next to the line.
--- solution
**Data.** Fixed cameras and lighting make images consistent, which helps a lot. Collect many images of good parts and every defect you can find, labelled by the quality team; keep a rolling set of new defects.

**Model.** Because defects are rare and varied, combine two approaches: anomaly detection trained on good parts only (comparing each part's features with a memory of normal features, or reconstruction-based) to catch new kinds of defect, and a supervised classifier or segmenter for known defect types where labels exist. Start from pretrained backbones.

**Thresholds.** Choose the operating point from the costs: estimate recall on held-out defects and the false alarm rate on good parts, and set the threshold so false alarms stay within what the line can absorb (for example, one stop per hour is 1 in 36,000 parts). Route borderline cases to a human rather than stopping the line.

**Deployment.** An edge device beside the line running a quantised model, within 100 ms per frame including image capture, with a fallback if the device fails.

**Monitoring.** Track alarm rates, image statistics (lighting drift, a dirty lens), and audit a sample of passed parts so missed defects are found; add confirmed defects to the training set and retrain regularly.
:::

:::problem
id: vis-code-conv2d
title: A 2-D Convolution from Scratch
difficulty: 2
tags: convolutions, numpy, from scratch
source: AIMLify
added: 0.5.0
--- prompt
Write `conv2d(x, k, stride=1)` for a single-channel image `x` (H × W) and kernel `k` (kh × kw). Compute the "valid" cross-correlation, as deep learning libraries do: output pixel $(i, j)$ is $\sum_{a,b} x[i s + a, j s + b]\,k[a, b]$ with stride $s$, for every position where the kernel fits entirely inside the image.
--- starter
import numpy as np

def conv2d(x, k, stride=1):
    # TODO: this ignores the stride and flips the kernel
    kh, kw = k.shape
    H, W = x.shape
    out = np.zeros((H - kh + 1, W - kw + 1))
    kf = k[::-1, ::-1]
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(x[i:i + kh, j:j + kw] * kf)
    return out
--- reference
import numpy as np

def conv2d(x, k, stride=1):
    kh, kw = k.shape
    H, W = x.shape
    oh = (H - kh) // stride + 1
    ow = (W - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            r, c = i * stride, j * stride
            out[i, j] = np.sum(x[r:r + kh, c:c + kw] * k)
    return out
--- tests
import numpy as np
x = np.arange(25, dtype=float).reshape(5, 5)
k = np.array([[1.0, 0.0], [0.0, -1.0]])
assert np.allclose(conv2d(x, k), -6 * np.ones((4, 4))), "Cross-correlation: don't flip the kernel"
out = conv2d(x, np.ones((3, 3)), stride=2)
assert out.shape == (2, 2), "Output size is (H - kh) // stride + 1"
assert np.allclose(out, [[54, 72], [144, 162]])
rng = np.random.default_rng(0)
x2, k2 = rng.normal(size=(7, 9)), rng.normal(size=(3, 2))
from scipy.signal import correlate2d
assert np.allclose(conv2d(x2, k2), correlate2d(x2, k2, mode="valid"))
--- hint
The output has $\lfloor (H - k_h)/s \rfloor + 1$ rows.
--- hint
Deep learning "convolutions" don't flip the kernel. Since kernels are learned, flipping would make no difference to what can be learned, but it does to the numbers.
--- solution
Slide the kernel over the image in steps of the stride and take the elementwise product and sum at each position. Mathematical convolution flips the kernel first; deep learning libraries skip the flip and still call it convolution, which matters when you load weights or compare with signal-processing code. Real implementations reshape the patches into a matrix (im2col) or use specialised kernels, so the work becomes one large matmul.
:::

:::problem
id: vis-code-iou-matrix
title: Pairwise IoU Without Loops
difficulty: 3
tags: object detection, iou, numpy, vectorisation
source: AIMLify
added: 0.5.0
--- prompt
Write `iou_matrix(A, B)`, where `A` is an $(n, 4)$ array and `B` an $(m, 4)$ array of boxes `[x1, y1, x2, y2]`. Return the $(n, m)$ matrix of IoUs between every box in `A` and every box in `B`, using NumPy broadcasting rather than Python loops over boxes.
--- starter
import numpy as np

def iou_matrix(A, B):
    # TODO: intersection only, and it doesn't handle boxes that don't overlap
    x1 = np.maximum(A[:, None, 0], B[None, :, 0])
    y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2])
    y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    return (x2 - x1) * (y2 - y1)
--- reference
import numpy as np

def iou_matrix(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0])
    y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2])
    y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)
--- tests
import numpy as np
A = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=float)
B = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [0, 0, 5, 5]], dtype=float)
M = iou_matrix(A, B)
assert M.shape == (2, 3)
assert np.allclose(M[0], [1.0, 0.0, 0.25]), "Identical boxes give 1; separate boxes give 0, never a negative number"
assert np.isclose(M[1, 0], 25 / 175)
assert np.isclose(M[1, 2], 0.0), "Boxes that only touch at a corner have IoU 0"
wide, tall = [[0, 0, 4, 2], [3, 1, 5, 7]], [[1, 1, 7, 2], [0, 5, 4, 6], [9, 0, 10, 2]]
got = iou_matrix(wide, tall)
assert np.allclose(got, [[3 / 11, 0, 0], [2 / 16, 1 / 15, 0]]), f"Boxes that aren't square, and boxes that overlap along one axis only (IoU 0). Got {np.round(got, 3).tolist()}"
--- hint
Index with `A[:, None, k]` and `B[None, :, k]` so every pair is compared at once.
--- hint
If the boxes don't overlap, `x2 - x1` or `y2 - y1` is negative; clip each to 0 before multiplying.
--- solution
Broadcasting an $(n, 1)$ array against a $(1, m)$ array gives all $n \times m$ pairs at once. Two details matter: clip the width and height of the intersection at zero (otherwise two negative sides multiply into a positive "overlap"), and divide by the union, not the intersection. Pairwise IoU matrices are used to match predictions to ground truth, in NMS, and in assigning anchors during training.
:::

:::problem
id: vis-assist-hflip
title: The Assistant's Flip Augmentation
difficulty: 2
tags: data augmentation, bounding boxes, code review
source: AIMLify
added: 0.5.0
--- prompt
You asked an AI assistant for `hflip(image, boxes)`, a horizontal-flip augmentation for object detection. `image` is an array of shape `(H, W, 3)` and `boxes` an $(n, 4)$ array of pixel boxes `[x1, y1, x2, y2]` with `x1 < x2`. It should return the mirrored image and the boxes moved to match, still with `x1 < x2`.

The draft runs without errors, but the boxes and the image come out wrong. Find the bugs and fix them.
--- assistant
import numpy as np

def hflip(image, boxes):
    H, W = image.shape[:2]
    flipped = image[::-1]
    out = boxes.copy()
    out[:, 0] = W - boxes[:, 0]
    out[:, 2] = W - boxes[:, 2]
    return flipped, out
--- reference
import numpy as np

def hflip(image, boxes):
    H, W = image.shape[:2]
    flipped = image[:, ::-1]
    out = boxes.copy()
    out[:, 0] = W - boxes[:, 2]
    out[:, 2] = W - boxes[:, 0]
    return flipped, out
--- tests
import numpy as np
img = np.zeros((4, 10, 3))
img[1, 2] = 1.0
boxes = np.array([[1.0, 0.0, 4.0, 3.0]])
f, b = hflip(img, boxes)
assert f.shape == img.shape
assert f[1, 7, 0] == 1.0, "A pixel in column 2 of a 10-wide image moves to column 7"
assert np.allclose(b, [[6.0, 0.0, 9.0, 3.0]]), "The box spanning x = 1..4 becomes x = 6..9"
assert np.all(b[:, 0] < b[:, 2]), "Boxes must keep x1 < x2"
f2, b2 = hflip(f, b)
assert np.array_equal(f2, img) and np.allclose(b2, boxes), "Flipping twice gives back the original"
--- hint
Which axis of an `(H, W, 3)` array is horizontal?
--- hint
After a mirror, the box's old right edge becomes its new left edge.
--- solution
Two bugs:

1. **The image is flipped vertically.** `image[::-1]` reverses the first axis, the rows. A horizontal flip reverses the columns: `image[:, ::-1]`.
2. **The box edges aren't swapped.** Mirroring maps $x \mapsto W - x$, which turns the old right edge into the new left edge, so `x1' = W - x2` and `x2' = W - x1`. The draft produces boxes with `x1 > x2`, which many training pipelines silently treat as empty.

Bugs in augmentation are among the hardest to notice, because training still runs and accuracy is only somewhat worse. Draw a few augmented images with their boxes before training.
:::
