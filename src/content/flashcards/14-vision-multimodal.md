---
id: vision-multimodal
title: Vision & Multimodal
description: Convolutions, detection, segmentation, vision transformers and image–text models.
icon: ScanEye
---

Q: Receptive field of stacked 3×3 convolutions
A: Each stride-1 3×3 layer adds 2 pixels, so $L$ layers see $2L + 1$ pixels across. A dilation of $r$ adds $2r$ per layer, so stacks with doubling dilations grow exponentially.

Q: Depthwise separable convolution
A: A per-channel $k \times k$ (depthwise) convolution followed by a $1 \times 1$ (pointwise) one. It costs about $1/C_{\text{out}} + 1/k^2$ of a standard convolution: roughly 8 to 9 times cheaper for 3×3.

Q: Intersection over union (IoU)
A: The area of overlap divided by the area of union of two boxes or masks. A detection usually counts as correct at IoU ≥ 0.5; COCO-style mAP averages over thresholds from 0.5 to 0.95.

Q: Non-maximum suppression
A: Sort detections by score, keep the best, drop others of the same class that overlap it above an IoU threshold, and repeat. It removes duplicate boxes around one object.

Q: Two-stage versus one-stage detectors
A: Two-stage detectors (the R-CNN family) propose regions, then classify them: accurate but slower. One-stage detectors (YOLO, RetinaNet) predict boxes densely in one pass and need tricks such as focal loss for the flood of easy background.

Q: Focal loss
A: $-(1 - p_t)^\gamma \log p_t$: cross-entropy scaled down for well-classified examples, so rare hard ones dominate training. $\gamma = 0$ gives plain cross-entropy.

Q: Mean average precision (mAP)
A: For each class, average precision summarises the precision–recall curve of its ranked detections; mAP averages that over classes (and, COCO-style, over IoU thresholds).

Q: Dice coefficient
A: $2|A \cap B| / (|A| + |B|)$ for predicted and true masks. Used as a segmentation loss when the foreground is small, where pixel accuracy is dominated by background.

Q: Why does U-Net have skip connections?
A: The encoder downsamples to gather context but loses fine detail. Skips pass high-resolution features straight to the decoder, so boundaries come out sharp.

Q: Vision Transformer (ViT) input
A: Split the image into patches (for example 16×16), flatten and linearly project each into a token, then add position embeddings and a class token. A 224×224 image gives 196 patch tokens.

Q: Changing the image resolution of a ViT
A: More patches means a longer sequence, so the learned position embeddings must be interpolated to the new grid. A short fine-tune at the new resolution usually recovers accuracy.

Q: Contrastive learning (InfoNCE)
A: Pull two views of the same example together and push the other examples in the batch away, using a softmax over similarities divided by a temperature. Bigger batches give more negatives.

Q: CLIP
A: An image encoder and a text encoder trained contrastively on image–caption pairs, so matching pairs have high cosine similarity. Zero-shot classification compares an image with prompts like "a photo of a {class}".

Q: Linear probe
A: Freeze a pretrained encoder and train only a linear classifier on its features. It measures how usable the representation is as it stands; fine-tuning measures how well it adapts.

Q: Masked autoencoder (MAE)
A: Hide most image patches (around 75%), encode only the visible ones and reconstruct the missing pixels. The high masking ratio makes the task hard enough to teach useful features, cheaply.

Q: Label-preserving augmentation
A: Changes that don't change the right answer for your task. Mirroring is fine for cats but not for text or left-turn signs, and a half-turn changes a 6 into a 9. Choose augmentations from the task's invariances.

Q: Test-time augmentation
A: Average predictions over several augmented copies of each test image. Cheap gains in accuracy and calibration, at a multiple of the inference cost.

Q: Batch norm with small batches
A: Batch statistics get noisy with a few images per GPU, which is common in detection and segmentation. Use group norm, batch norm synchronised across devices, or frozen statistics.

Q: Domain shift in vision
A: Deployment images differ from training ones (camera, lighting, hospital, season). Detect it by monitoring embedding statistics; address it with diverse data, augmentation and fine-tuning on a little target data.

Q: Typical vision–language model architecture
A: A pretrained image encoder, a small projector that maps image features into the language model's embedding space, and a language model that reads the image tokens alongside the text.
