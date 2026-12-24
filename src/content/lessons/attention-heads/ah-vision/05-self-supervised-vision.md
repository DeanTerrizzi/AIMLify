---
id: self-supervised-vision
title: Self-Supervised Learning for Vision
summary: Learning visual features without labels. Pretext tasks, contrastive learning with InfoNCE (SimCLR and MoCo), temperature, alignment and uniformity, collapse and how BYOL, SimSiam and DINO avoid it, masked image modelling with MAE, and how learned representations are evaluated.
minutes: 28
xp: 100
tags: vision, self-supervised, contrastive, infonce, simclr, dino, mae
added: 0.5.0
---

Labelling images is slow and expensive; unlabelled images are nearly free. **Self-supervised learning** (SSL) invents a task whose answer is already in the data, so the data supervises itself. A network trained on that task learns features that transfer to tasks people actually care about. Today's best general-purpose image features come from SSL.

## Pretext tasks

The first approaches set puzzles:

- predict how much an image was rotated (0°, 90°, 180° or 270°);
- put shuffled tiles of an image back in order;
- colour in a greyscale photo;
- predict where one patch sits relative to another.

To solve these, a network has to notice objects, edges and textures. The features helped, but they stayed well short of supervised pretraining, and the network could also learn shortcuts specific to the puzzle.

## Contrastive learning

Contrastive methods learn **invariance**. Take an image and make two random augmentations of it, called **views**. Their embeddings should be close, and far from the embeddings of views of other images.

For a batch of $N$ images you get $2N$ views. Each view $i$ has one positive $p(i)$, its partner, and $2N - 2$ negatives. With cosine similarity $\text{sim}$ and a **temperature** $\tau$, the **InfoNCE** loss for view $i$ is

$$\ell_i = -\log \frac{\exp\big(\text{sim}(z_i, z_{p(i)})/\tau\big)}{\sum_{k \ne i} \exp\big(\text{sim}(z_i, z_k)/\tau\big)}$$

averaged over all $2N$ views. It's a softmax classification: out of everything else in the batch, pick your partner.

- **SimCLR** (2020) showed what matters. Strong augmentations are crucial, especially random crops combined with colour distortion; without colour distortion the network cheats by matching colour histograms. A small **projection head** sits after the encoder: the loss is applied after it, but the features *before* it transfer better. Big batches, such as 4,096 images, supply many negatives.
- **MoCo** keeps a long queue of negatives from previous batches, encoded by a slowly updated **momentum encoder** (an exponential moving average of the main encoder's weights). You get many negatives without giant batches.

**Temperature** sets how hard the loss pushes. A low $\tau$ concentrates on the most similar negatives, the hard ones; too low and training becomes unstable. Values from about 0.05 to 0.5 are typical.

There's a neat way to see what the loss does. It has two jobs: **alignment**, keeping positives together, and **uniformity**, spreading all embeddings evenly over the sphere so they keep as much information as possible.

:::widget contrastive
:::

## Without negatives: avoiding collapse

Negatives are expensive and can be false: two different photos of dogs are treated as a "negative" pair. But simply dropping them fails. If the loss only pulls positives together, the encoder can output the same vector for every image and get a perfect score. This is **collapse**.

Several methods avoid it without negatives:

- **BYOL** (2020) predicts the output of a target network from an online network. The target is an exponential moving average of the online network and receives no gradients. An extra **predictor** head on the online side creates the asymmetry that prevents collapse in practice.
- **SimSiam** (2021) showed that the momentum encoder isn't essential. A predictor and a **stop-gradient** on one branch are enough.
- **DINO** (2021) uses self-distillation. A student network matches the softmax outputs of a momentum teacher across different crops: large "global" crops for the teacher, small "local" crops as well for the student. **Centring** and **sharpening** the teacher's outputs prevent collapse. DINO's ViT attention maps outline objects even though it never saw a label.
- **Barlow Twins** and **VICReg** keep embeddings informative directly. They push the dimensions of the embedding to vary and to be uncorrelated with each other.

## Masked image modelling

Language models learn by filling in masked words. **MAE** (masked autoencoders, 2021) does the same with patches:

1. Hide a random 75% of an image's patches.
2. Encode only the visible 25% with a ViT, which also makes training cheap.
3. A small decoder reconstructs the pixels of the hidden patches. The loss is computed only on those.

The high masking ratio matters: images are so redundant that hiding a few patches makes the task trivial. BEiT predicts discrete codes for the hidden patches instead of pixels.

MAE features fine-tune extremely well. Frozen, they're weaker than contrastive or DINO features, so how you evaluate matters.

| Family | Learns by | Avoids collapse by | Known for |
|---|---|---|---|
| Contrastive (SimCLR, MoCo) | Matching two views against negatives | The negatives | Strong frozen features; sensitive to augmentation |
| Distillation (BYOL, DINO) | Predicting a momentum teacher | Asymmetry, stop-gradient, centring | No negatives; DINO's attention finds objects |
| Redundancy reduction (Barlow Twins, VICReg) | Matching views while decorrelating dimensions | The decorrelation terms | Simple; no negatives or momentum encoder |
| Masked modelling (MAE, BEiT) | Reconstructing hidden patches | The reconstruction target | Cheap to train; excellent after fine-tuning |

## Evaluating representations

You can't judge features by the SSL loss itself. The standard checks:

- **Linear probe**: freeze the encoder and train only a linear classifier on top. It measures how *linearly accessible* the information is.
- **k-NN classification** on frozen features: no training at all.
- **Fine-tuning** the whole network.
- **Low-shot** accuracy with 1% or 10% of the labels.
- **Transfer** to other tasks and datasets: detection, segmentation, depth estimation.

**DINOv2** (2023) combined DINO-style and masked objectives with a carefully curated dataset of 142 million images. Its frozen features work across classification, segmentation and depth estimation with only a light head on top. **DINOv3** (2025) scaled the approach up to 1.7 billion images and a model of about 7 billion parameters, then distilled that model into smaller ones. For many vision problems, a frozen SSL backbone plus a small task head is now the strongest cheap baseline.

:::exercise
id: ssl-info-nce
title: The InfoNCE loss
--- prompt
Write `info_nce(z1, z2, tau=0.1)`. `z1` and `z2` are NumPy arrays of shape `(n, d)`: row `i` of `z1` and row `i` of `z2` are two views of the same image.

Stack the $2n$ embeddings, normalise each to unit length, and compute the loss from the lesson for every view, using every *other* view as a candidate. Return the mean over all $2n$ views.

Compute the softmax in a numerically stable way: subtract each row's maximum before exponentiating.
--- starter
import numpy as np


def info_nce(z1, z2, tau=0.1):
    return 0.0
--- solution
import numpy as np


def info_nce(z1, z2, tau=0.1):
    n = len(z1)
    z = np.concatenate([z1, z2]).astype(float)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    logits = z @ z.T / tau
    np.fill_diagonal(logits, -np.inf)
    logits -= logits.max(axis=1, keepdims=True)
    log_prob = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    partner = np.concatenate([np.arange(n, 2 * n), np.arange(n)])
    return float(-log_prob[np.arange(2 * n), partner].mean())
--- tests
import numpy as np

def slow(z1, z2, tau):
    z = [v / np.linalg.norm(v) for v in list(z1) + list(z2)]
    n = len(z1)
    total = 0.0
    for i in range(2 * n):
        p = (i + n) % (2 * n)
        denom = sum(np.exp(z[i] @ z[k] / tau) for k in range(2 * n) if k != i)
        total += -np.log(np.exp(z[i] @ z[p] / tau) / denom)
    return total / (2 * n)

rng = np.random.default_rng(1)
a, b = rng.normal(size=(5, 8)), rng.normal(size=(5, 8))
for tau in (0.1, 0.5, 1.0):
    assert abs(info_nce(a, b, tau) - slow(a, b, tau)) < 1e-9, f"Mismatch with the direct formula at tau={tau}"
assert abs(info_nce(3 * a, 0.5 * b) - info_nce(a, b)) < 1e-9, "Embeddings must be normalised first"
same = np.ones((4, 3))
assert abs(info_nce(same, same) - np.log(7)) < 1e-9, "Collapsed embeddings give log(2n - 1)"
eye = np.eye(4)
assert info_nce(eye, eye, 0.05) < 1e-6, "Perfectly aligned, orthogonal views give a loss near zero"
assert np.isfinite(info_nce(eye, eye, 0.001)), "Use a numerically stable softmax"
--- hint
Build the $2n \times 2n$ matrix of cosine similarities divided by `tau`, and set its diagonal to `-inf` so a view never counts itself. View `i`'s partner is `i + n` for the first half and `i - n` for the second. Then it's a cross-entropy over each row.
:::

:::quiz
Q: A batch has 256 images, each augmented into two views. In InfoNCE, how many negatives does each view have?
= 510
E: 512 views in total, minus the view itself and its positive partner.

Q: If every embedding collapses to the same vector, what does InfoNCE equal for a batch of n images?
+ log(2n − 1), because the positive is no more likely than any other view
- 0, a perfect score
- Infinity
- It depends on the temperature
E: All similarities are equal, so the softmax gives the partner probability 1/(2n − 1).

Q: Which of these prevent collapse in methods without negatives? (Select all that apply.)
+ A stop-gradient on one branch with a predictor head (SimSiam)
+ Centring and sharpening a momentum teacher's outputs (DINO)
+ Decorrelating the embedding dimensions (Barlow Twins, VICReg)
- Using a larger learning rate
E: Each breaks the trivial solution of mapping every image to the same output.

Q: SimCLR applies its loss after a projection head. Which features should you transfer to a new task?
+ The encoder's output, before the projection head
- The projection head's output
- The raw pixels
- The loss value
E: The projection head discards information the contrastive task doesn't need; the features before it transfer better.

Q: Why does MAE hide as much as 75% of the patches?
+ Images are highly redundant, so hiding only a few patches makes reconstruction too easy to teach anything
- To reduce the size of the dataset
- Because the decoder can only output 25% of an image
- To make the model faster at inference
E: A hard task forces the encoder to understand objects and scenes. Encoding only the visible quarter also makes training cheap.
:::
