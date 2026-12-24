---
id: debugging-training
title: Debugging Neural Network Training
summary: A systematic playbook for when training fails, from checking the loss at initialisation to overfitting one batch, reading loss curves, and the bugs that hide in plain sight.
minutes: 22
xp: 90
tags: debugging, training, deep learning
---

Neural networks fail quietly. A bug rarely crashes anything; the model just trains a little worse, and you can lose days blaming the architecture. Experienced engineers debug with a fixed routine that rules out the common failures first. This lesson is that routine. (Andrej Karpathy's essay *A Recipe for Training Neural Networks* is the classic longer version.)

## Before training: sanity checks

1. **Look at the data going in.** Plot a batch of images with their labels; print a batch of tokenized text decoded back into words. Many bugs are visible right here: images scaled to 0–255 instead of 0–1, labels misaligned with inputs, augmentations that destroy the signal.
2. **Check the loss at initialisation.** With $C$ balanced classes and a small random initialisation, the model should predict roughly uniformly, so the cross-entropy should start near $\ln C$ (about 2.30 for 10 classes). Much higher means overconfident garbage at the start: check the initialisation and the last layer.
3. **Overfit a single batch.** Take 10–100 examples and train on them alone. Any reasonable model should drive the loss close to zero. If it can't, there's a bug in the model, the loss or the labels, and no amount of data or tuning will fix it.

## During training: watch the signals

- **Loss curves** for training and validation. Their shapes diagnose most problems (see the table below, and practise in the Training Run Doctor game).
- **Gradient norms** per layer. Zeros mean dead units or detached graphs; huge spikes mean instability.
- **Learning-rate sanity**: a short **learning-rate range test** (increase the rate exponentially over a few hundred steps and plot the loss) shows where training is fast and where it blows up.
- **NaNs**: stop at the first non-finite loss and inspect the batch and the gradients. Usual suspects: the learning rate, $\log 0$, division by zero, or fp16 overflow.

| Symptom | Likely cause | First thing to try |
|---|---|---|
| Loss explodes or turns to NaN | Learning rate too high; exploding gradients | Lower the rate 10×, add warmup, clip gradients |
| Loss barely moves | Learning rate too low; dead units; bug | Rate range test; overfit one batch |
| Loss stuck exactly at $\ln C$ | Labels don't match the inputs; nothing being learned | Inspect a batch; check the label pipeline |
| Train ↓, validation ↑ | Overfitting | Regularise, augment, early stop, more data |
| Validation better than training, and suspiciously good | Leakage | Audit the splits and features |
| Repeating saw-tooth each epoch | Data not shuffled | Shuffle every epoch |
| Noisy validation, smooth training | Forgot evaluation mode | `model.eval()` and `torch.no_grad()` |

## Bugs that hide in plain sight

- Applying softmax before a loss that expects logits.
- Forgetting `zero_grad()`, so gradients accumulate.
- Broadcasting: predictions of shape `(n, 1)` against targets of shape `(n,)` produce an `(n, n)` loss matrix.
- A frozen layer you meant to train, or a trainable one you meant to freeze.
- Different preprocessing at training and serving time (**training–serving skew**).
- Evaluating with test-time augmentation or dropout accidentally enabled.

:::callout tip Practise it
The **Training Run Doctor** in Interview Prep gives you eight sick training runs per shift. Diagnosing loss curves quickly is a real interview skill, and an even more valuable everyday one.
:::

:::exercise
id: forge-clip-grad
title: Clip gradients by global norm
--- prompt
Write `clip_grad_norm(grads, max_norm)` like PyTorch's `clip_grad_norm_`: compute the **global** L2 norm over all the gradient arrays in the list, and if it exceeds `max_norm`, scale **every** array by `max_norm / (total_norm + 1e-6)`. Return `(clipped_grads, total_norm)`, where `total_norm` is the norm *before* clipping. Don't modify the input arrays.
--- starter
import numpy as np

def clip_grad_norm(grads, max_norm):
    return grads, 0.0
--- solution
import numpy as np

def clip_grad_norm(grads, max_norm):
    total = float(np.sqrt(sum(np.sum(np.asarray(g, dtype=float) ** 2) for g in grads)))
    if total <= max_norm:
        return [np.array(g, dtype=float) for g in grads], total
    scale = max_norm / (total + 1e-6)
    return [np.asarray(g, dtype=float) * scale for g in grads], total
--- tests
import numpy as np
g = [np.array([3.0, 0.0]), np.array([[0.0, 4.0]])]
clipped, total = clip_grad_norm(g, 1.0)
assert abs(total - 5.0) < 1e-12, "The global norm of (3, 0) and (0, 4) is 5"
new_norm = np.sqrt(sum(np.sum(c ** 2) for c in clipped))
assert abs(new_norm - 1.0) < 1e-5, "After clipping, the global norm should be max_norm"
assert np.allclose(clipped[0] / clipped[0].max(), [1, 0]) and clipped[1].shape == (1, 2), "Every array is scaled by the same factor; shapes are kept"
assert g[0][0] == 3.0, "Don't modify the input arrays"
same, t2 = clip_grad_norm([np.array([0.3, 0.4])], 1.0)
assert abs(t2 - 0.5) < 1e-12 and np.allclose(same[0], [0.3, 0.4]), "Gradients below the limit are unchanged"
--- hint
Total norm = sqrt of the sum of squares over every element of every array. If it's above `max_norm`, multiply each array by `max_norm / (total + 1e-6)`.
:::

:::quiz
Q: A 100-class classifier with small random initial weights starts with a cross-entropy of about what value? (natural log)
= ln(100)
E: Near-uniform predictions give −ln(1/100) = ln 100 ≈ 4.6.

Q: Your model can't reach near-zero loss on a single batch of 20 examples. What does that tell you?
+ There is very likely a bug in the model, loss, labels or training code
- You need more data
- The model is too small for the full dataset
E: Any reasonable network should memorise 20 examples. Failing to is a red flag.

Q: Training loss is smooth but validation loss jumps around from epoch to epoch, and evaluating the same checkpoint twice gives different numbers. What's the likely cause?
+ The model is still in training mode when evaluated
- The learning rate is too low, so the weights keep moving between evaluations
- The data isn't shuffled
E: Dropout and batch-norm batch statistics make evaluation random; call model.eval().

Q: Why clip by the global gradient norm rather than clipping each value separately?
+ Scaling all gradients by one factor keeps the update's direction unchanged
- It's faster
- Per-value clipping is impossible in PyTorch
E: Global-norm clipping shrinks the step without distorting which way it points.
:::
