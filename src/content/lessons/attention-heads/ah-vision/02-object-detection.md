---
id: object-detection
title: Object Detection
summary: Finding every object in an image with a box and a label. IoU, anchors and box regression, two-stage detectors and feature pyramids, one-stage detectors and the focal loss, non-maximum suppression, DETR's set prediction, and how AP and mAP measure a detector.
minutes: 28
xp: 95
tags: vision, detection, iou, nms, yolo, faster r-cnn, detr, map
added: 0.5.0
---

A classifier says "there's a cat". A **detector** says where every object is: a box and a class for each one, however many there are. Detection runs self-driving perception, shelf monitoring in shops, document layout analysis, wildlife counts from drone footage and the first stage of many medical-imaging tools.

## Boxes and IoU

A box is usually stored as its corners $(x_1, y_1, x_2, y_2)$. To compare a predicted box with a true one, use **intersection over union**:

$$\text{IoU}(A, B) = \frac{\text{area}(A \cap B)}{\text{area}(A \cup B)}$$

IoU is 1 for identical boxes and 0 for boxes that don't overlap. The intersection is itself a box: its width is $\max(0, \min(x_2^A, x_2^B) - \max(x_1^A, x_1^B))$, and likewise for its height. The union is the two areas added together, minus the intersection so it isn't counted twice.

An IoU of 0.5 is the classic threshold for "this prediction found that object". It's stricter than it sounds: two equal squares offset by a third of their width have an IoU of exactly 0.5.

## Two-stage detectors

The R-CNN family first proposes regions that might contain objects, then classifies each one:

- **R-CNN** (2014) cropped about 2,000 proposals per image and ran a CNN on every crop. It was accurate and very slow.
- **Fast R-CNN** (2015) ran the CNN once on the whole image and pooled features for each proposal from the shared feature map.
- **Faster R-CNN** (2015) replaced the hand-made proposals with a **region proposal network** trained end to end.

The proposal network works with **anchors**: boxes of several sizes and aspect ratios placed at every position of the feature map. For each anchor it predicts an "objectness" score and an adjustment to the box. Adjustments are relative, so the same outputs work for big and small anchors:

$$x = x_a + \delta_x w_a, \qquad w = w_a e^{\delta_w}$$

and the same for $y$ and $h$. Predicting the log of the scale keeps widths positive.

Objects vary hugely in size. A **feature pyramid network** (2017) combines the deep, coarse feature maps with shallow, detailed ones through a top-down pathway. Small objects are then detected on high-resolution maps and large ones on coarse maps. Almost every modern detector has some kind of feature pyramid.

## One-stage detectors and the focal loss

**YOLO** and **SSD** (both 2016) skip the proposals. They predict classes and boxes straight from a dense grid of locations in one pass, fast enough for real-time video.

The catch is imbalance: tens of thousands of candidate locations per image, and almost all of them are background. The flood of easy negatives drowns the loss. **RetinaNet** (2017) fixed this with the **focal loss**:

$$\text{FL}(p_t) = -(1 - p_t)^{\gamma} \log p_t$$

Here $p_t$ is the probability the model gives the correct class. With $\gamma = 2$, an easy example classified with $p_t = 0.9$ contributes 100 times less than with plain cross-entropy, so training concentrates on the hard examples. One-stage detectors became as accurate as two-stage ones.

Later designs dropped anchors altogether. **Anchor-free** detectors such as FCOS and CenterNet predict, at each point, an object centre or the distances to the four sides of a box. Recent YOLO versions are anchor-free too.

## Non-maximum suppression

A detector fires many overlapping boxes around each object. **Non-maximum suppression** (NMS) keeps one per object:

1. Sort the boxes by score.
2. Keep the highest-scoring box.
3. Remove every remaining box whose IoU with it is above a threshold, often 0.5.
4. Repeat with the next box still standing.

NMS runs separately for each class. The threshold is a real trade-off. Set it too low and two people standing close together merge into one detection. Set it too high and duplicates survive. **Soft-NMS** lowers the scores of overlapping boxes instead of deleting them, which helps in crowds.

:::widget detection
:::

## DETR: detection as set prediction

**DETR** (2020) treats detection as predicting a *set*. A CNN backbone feeds a transformer encoder–decoder with a fixed number of learned **object queries**, say 100. Each query outputs either a box and class or "no object".

During training, the **Hungarian algorithm** finds the best one-to-one matching between predictions and true objects, and the loss is computed on matched pairs. Because each object is matched to exactly one query, the model learns not to produce duplicates, and no NMS is needed.

The first DETR converged slowly and struggled with small objects. Later versions (Deformable DETR, the DINO detector and the real-time RT-DETR) fixed both. (This DINO is unrelated to the self-supervised method of the same name, two lessons on.) **Open-vocabulary** detectors such as OWL-ViT and Grounding DINO go further and take text queries, so they can find "a red backpack" without being trained on that class.

## Measuring a detector: AP and mAP

Detection metrics have to judge both the boxes and the scores. For one class:

1. Sort all detections across the test set by score.
2. Go down the list. A detection is a **true positive** if it overlaps a not-yet-matched true box of its class with IoU at or above the threshold. Otherwise it's a **false positive**, and that includes duplicates of objects already found.
3. Each prefix of the list gives a precision and a recall, which trace out a precision–recall curve.
4. **Average precision** (AP) is the area under that curve, after making precision non-increasing.

**mAP** averages AP over classes. The datasets define it differently:

| Benchmark | IoU threshold | Notes |
|---|---|---|
| Pascal VOC | 0.5 | Often written AP50 |
| COCO | 0.50, 0.55, …, 0.95, averaged | The headline "AP"; rewards tight boxes |
| COCO by size | the same | AP for small, medium and large objects separately |

## Practical notes

- **Small objects** are the usual weak spot. Use a higher input resolution, or cut very large images (aerial photos, pathology slides) into tiles.
- **Label quality** sets your ceiling. An object nobody labelled turns every correct detection of it into a false positive.
- **Report latency honestly**: say the batch size and resolution, and include pre-processing and NMS, not just the network.

:::exercise
id: cv-iou-nms
title: IoU and non-maximum suppression
--- prompt
Boxes are tuples `(x1, y1, x2, y2)` with `x1 < x2` and `y1 < y2`.

- `iou(a, b)`: the intersection over union of two boxes (0.0 when they don't overlap or only touch).
- `nms(boxes, scores, iou_threshold=0.5)`: greedy non-maximum suppression. Visit boxes from the highest score to the lowest (ties in their original order) and keep a box unless its IoU with an already-kept box is **greater than** the threshold. Return the indices of the kept boxes, highest score first.
--- starter
def iou(a, b):
    return 0.0


def nms(boxes, scores, iou_threshold=0.5):
    return list(range(len(boxes)))
--- solution
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, iou_threshold=0.5):
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    keep = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) <= iou_threshold for j in keep):
            keep.append(i)
    return keep
--- tests
assert abs(iou((0, 0, 2, 2), (1, 1, 3, 3)) - 1 / 7) < 1e-12, "Overlap 1, union 4 + 4 - 1 = 7"
assert iou((0, 0, 2, 2), (0, 0, 2, 2)) == 1.0
assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0, "Separate boxes"
assert iou((0, 0, 1, 1), (1, 0, 2, 1)) == 0.0, "Boxes that only touch don't overlap"
assert abs(iou((0, 0, 4, 4), (1, 1, 2, 2)) - 1 / 16) < 1e-12, "A box inside another"
assert abs(iou((0, 0, 3, 1), (1, 0, 4, 1)) - 0.5) < 1e-12, "Equal boxes offset by a third of their width"
boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (20, 20, 30, 30), (0, 0, 9, 10)]
scores = [0.9, 0.8, 0.7, 0.95]
assert nms(boxes, scores) == [3, 2], f"Box 3 suppresses boxes 0 and 1; got {nms(boxes, scores)}"
assert nms(boxes, scores, 0.7) == [3, 1, 2], "Box 1 overlaps box 3 with IoU 0.61, which survives a threshold of 0.7"
assert nms([], []) == []
assert nms([(0, 0, 1, 1), (0, 0, 1, 1)], [0.5, 0.5]) == [0], "Ties keep the earlier box"
assert abs(iou((2, 3, 6, 5), (4, 1, 7, 4)) - 2 / 15) < 1e-12, "Areas 8 and 9, and an overlap 2 wide and 1 high: 2 / (8 + 9 - 2)"
--- hint
For `iou`, the overlap's width is `max(0, min(right edges) - max(left edges))`. For `nms`, sort the indices by score, then keep each box only if it doesn't overlap any box you've already kept by more than the threshold.
:::

:::quiz
Q: Two 10 × 10 boxes overlap in a 5 × 10 strip. What's their IoU?
= 0.3333 ~ 1%
E: Intersection 50, union 100 + 100 − 50 = 150, so IoU = 1/3.

Q: Why did one-stage detectors trail two-stage ones until the focal loss?
+ Almost all of the dense candidate locations are easy background, and they dominated the loss
- One-stage detectors couldn't use convolutions
- They had no way to predict boxes
- They needed NMS and two-stage detectors didn't
E: The focal loss down-weights easy examples so the rare hard ones drive learning.

Q: You set the NMS IoU threshold very low, at 0.1. What goes wrong first in a crowded scene?
+ Neighbouring objects suppress each other, so some are missed
- Duplicate boxes survive around every object
- Training becomes unstable
- The model stops predicting scores
E: Any two boxes overlapping by more than 10% are merged, including boxes on different people.

Q: How does DETR avoid needing NMS?
+ Hungarian matching assigns each true object to exactly one query during training, so it learns not to output duplicates
- It only ever predicts one box per image
- It uses a very high score threshold
- It runs NMS inside the transformer
E: The one-to-one matching loss penalises duplicate predictions directly.

Q: Which statements about COCO's headline AP are true? (Select all that apply.)
+ It averages AP over IoU thresholds from 0.50 to 0.95
+ It rewards tightly fitting boxes more than AP at IoU 0.5 does
- It only counts the single highest-scoring detection per image
- It ignores the detection scores
E: Averaging over stricter thresholds means loose boxes score less.
:::
