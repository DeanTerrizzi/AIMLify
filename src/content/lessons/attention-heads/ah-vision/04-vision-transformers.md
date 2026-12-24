---
id: vision-transformers
title: Vision Transformers
summary: Treating an image as a sequence of patches. Patch embeddings, the class token and position embeddings, why ViTs need more data than CNNs (and how DeiT got around it), how patch size and resolution drive cost, hierarchical designs like Swin, and where ViTs sit in today's vision systems.
minutes: 24
xp: 90
tags: vision, vit, transformers, patches, swin, deit
added: 0.5.0
---

For years, vision meant convolutions. In 2020, "An Image is Worth 16×16 Words" showed that a plain transformer, with almost no image-specific design, could match the best CNNs once it was trained on enough data. Vision transformers (ViTs) now sit inside CLIP, most vision-language models and the strongest self-supervised image models.

You've already met the transformer block in the transformer architecture lesson. Here we look at what changes for images.

## Images as sequences of patches

A ViT cuts the image into a grid of $P \times P$ patches. An $H \times W$ image gives

$$N = \frac{H W}{P^2}$$

patches. A 224×224 image with 16×16 patches gives a 14×14 grid: **196 tokens**.

Each patch is flattened (16 × 16 × 3 = 768 numbers for a colour image) and multiplied by a learned matrix to get a $d$-dimensional embedding. In practice this is a convolution whose kernel size and stride both equal $P$.

Two more ingredients turn the patches into a transformer's input:

- **A class token.** A learned extra token is put at the front of the sequence. After the final layer, its output feeds the classification head. Averaging all the patch outputs works about as well.
- **Position embeddings.** Attention ignores order, so a learned vector is added to each patch embedding to say where it came from.

The rest is the standard pre-norm encoder. The common sizes:

| Model | Layers | Width $d$ | Heads | Parameters |
|---|---|---|---|---|
| ViT-B/16 | 12 | 768 | 12 | 86 million |
| ViT-L/16 | 24 | 1024 | 16 | 307 million |
| ViT-H/14 | 32 | 1280 | 16 | 632 million |

The number after the slash is the patch size.

## Inductive bias and the appetite for data

A CNN builds in two assumptions: nearby pixels matter most (**locality**), and a pattern means the same thing wherever it appears (**translation equivariance**). A ViT assumes neither. It has to learn them from data, which costs examples:

- Trained on ImageNet's 1.3 million images alone, the original ViT fell behind comparable ResNets.
- Pretrained on 14 million (ImageNet-21k) or 300 million images and then fine-tuned, it pulled ahead, and kept improving with more data where CNNs levelled off.

**DeiT** (2021) showed that ViTs *can* train well on ImageNet alone. It used strong augmentation and regularisation, plus distillation: a dedicated token learns to match a CNN teacher's predictions.

What do ViTs learn? Some heads in early layers attend locally, like small convolutions, while others look across the whole image from the very first layer. The average attention distance grows with depth.

## Patch size, resolution and cost

Self-attention compares every token with every other one, so its cost grows with $N^2$. Patch size is therefore a strong lever:

| Input | Patch | Tokens | Attention cost vs. 224/16 |
|---|---|---|---|
| 224 × 224 | 16 | 196 | 1× |
| 384 × 384 | 16 | 576 | 8.6× |
| 224 × 224 | 8 | 784 | 16× |
| 224 × 224 | 32 | 49 | 0.06× |

Smaller patches see finer detail at a steep price. A common recipe is to pretrain at 224 and fine-tune briefly at a higher resolution such as 384. The learned position embeddings are resized to the larger grid by 2-D interpolation.

## Hierarchical vision transformers

Detection and segmentation need features at several scales, and their high-resolution inputs make global attention expensive. The **Swin Transformer** (2021) borrows a CNN's structure:

- Attention runs only within local windows of, say, 7×7 patches, so the cost grows linearly with image size.
- Alternate layers **shift** the windows by half a window, so information flows across window borders.
- **Patch merging** layers combine neighbouring patches between stages, halving the resolution and building a feature pyramid.

Swin became a popular backbone for dense prediction. Later work (ViTDet) showed that a plain ViT backbone with a simple feature pyramid can also work well for detection.

## ViTs in practice

- **The default in multimodal and self-supervised models.** CLIP's image encoder, the encoders of most vision-language models, MAE and DINOv2 are all ViTs. Their output is a set of patch tokens, which plugs naturally into a language model.
- **Registers.** Large ViTs were found to repurpose some background patches as scratch space, producing high-norm artefacts in their attention maps. Adding a few extra "register" tokens that are discarded at the output gives the model somewhere else to store that information, and cleaner attention maps.
- **Flexible inputs.** Patches don't have to come from a fixed square. Models such as NaViT pack patches from images of different sizes and aspect ratios into one sequence, avoiding resizing and padding.
- **When a CNN is still the better choice:** small datasets without a strong pretrained ViT, very high-resolution inputs, and devices where convolutions are far better optimised than attention.

:::exercise
id: vit-patchify
title: Patchify an image
--- prompt
Write `patchify(img, p)` and its inverse `unpatchify(patches, h, w, p)`.

- `img` is a NumPy array of shape `(h, w, c)` whose height and width are multiples of `p`.
- `patchify` returns an array of shape `(n, p * p * c)`: one row per patch, in reading order (left to right along the top row of patches, then the next row). Each row is its patch flattened in `(row, column, channel)` order, the same as `img[y:y+p, x:x+p].reshape(-1)`.
- `unpatchify` rebuilds the image from such an array.

Use reshapes and transposes rather than Python loops.
--- starter
import numpy as np


def patchify(img, p):
    return img.reshape(1, -1)


def unpatchify(patches, h, w, p):
    return patches.reshape(h, w, -1)
--- solution
import numpy as np


def patchify(img, p):
    h, w, c = img.shape
    x = img.reshape(h // p, p, w // p, p, c)
    return x.transpose(0, 2, 1, 3, 4).reshape(-1, p * p * c)


def unpatchify(patches, h, w, p):
    c = patches.shape[1] // (p * p)
    x = patches.reshape(h // p, w // p, p, p, c)
    return x.transpose(0, 2, 1, 3, 4).reshape(h, w, c)
--- tests
import numpy as np
img = np.arange(4 * 6 * 3).reshape(4, 6, 3)
out = patchify(img, 2)
assert out.shape == (6, 12), f"A 4 × 6 image with 2 × 2 patches has 6 patches of 12 values; got shape {out.shape}"
assert np.array_equal(out[0], img[0:2, 0:2].reshape(-1)), "The first patch is the top-left corner"
assert np.array_equal(out[1], img[0:2, 2:4].reshape(-1)), "The second patch is to the right of the first"
assert np.array_equal(out[3], img[2:4, 0:2].reshape(-1)), "The fourth patch starts the second row of patches"
assert np.array_equal(unpatchify(out, 4, 6, 2), img), "unpatchify must undo patchify"
big = np.random.default_rng(0).random((224, 224, 3))
tokens = patchify(big, 16)
assert tokens.shape == (196, 768), "224 × 224 with 16 × 16 patches: 196 tokens of 768 values"
assert np.array_equal(unpatchify(tokens, 224, 224, 16), big)
--- hint
Reshape to `(h // p, p, w // p, p, c)` so the patch-row and patch-column indices are separate axes, then move the two grid axes to the front with `transpose(0, 2, 1, 3, 4)` before flattening.
:::

:::quiz
Q: How many tokens does a ViT with 16 × 16 patches produce from a 384 × 384 image (not counting the class token)?
= 576
E: (384 / 16)² = 24² = 576.

Q: Halving the patch size from 16 to 8 at a fixed resolution multiplies the cost of self-attention by roughly how much?
= 16
E: Four times as many tokens, and attention cost grows with the square of the token count.

Q: Why did the original ViT trained only on ImageNet-1k fall behind ResNets?
+ It must learn locality that a CNN has built in
- Transformers can't process images as well as they do text
- Its patches were too small to hold any useful detail
- It had no position embeddings to tell patches apart
E: The same goes for translation equivariance, and learning both takes more data. With large-scale pretraining, or DeiT's augmentation and distillation, the gap closes or reverses.

Q: How does the Swin Transformer keep attention affordable on large images?
+ It attends within windows that shift from layer to layer
- It removes attention entirely, and mixes the patches with large convolutions instead
- It uses one token per image
- It runs at 32 × 32 pixels only
E: The shift lets information cross the window borders. Windowed attention grows linearly with image size, and patch merging builds a CNN-like pyramid.

Q: You fine-tune a ViT pretrained at 224 × 224 on 384 × 384 images. What has to change?
+ The position embeddings must be interpolated to the larger grid of patches
- The patch size must change to 27 pixels
- The class token must be removed
- Nothing: the model sees exactly the same number of tokens
E: The grid grows from 14 × 14 to 24 × 24, so the learned 2-D position embeddings are resized.
:::
