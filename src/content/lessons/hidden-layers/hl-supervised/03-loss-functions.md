---
id: loss-functions
title: Loss Functions
summary: MSE, MAE, Huber, cross-entropy, hinge and focal loss, what each assumes, how it treats outliers, and how to compute it without numerical blow-ups.
minutes: 18
xp: 70
tags: loss functions, cross-entropy, numerical stability
---

The loss function is how you tell a model what you want. Two models with the same architecture and data, trained with different losses, can behave very differently, and a wrong choice can quietly optimise for the wrong thing.

## Regression losses

| Loss | Formula (per example) | Behaviour |
|---|---|---|
| **MSE** | $(y - \hat y)^2$ | Punishes large errors heavily; predicts the conditional **mean** |
| **MAE** | $\lvert y - \hat y\rvert$ | Robust to outliers; predicts the conditional **median** |
| **Huber** | quadratic for $\lvert e\rvert \le \delta$, linear beyond | MSE near zero, MAE in the tails |

That middle column is worth remembering: the loss decides which statistic you estimate. If your target has a few huge values (house prices, insurance claims), MSE lets them dominate training; MAE or Huber won't. For skewed positive targets, another common fix is to train on $\log y$.

The Huber loss with threshold $\delta$:

$$\ell_\delta(e) = \begin{cases} \tfrac12 e^2 & |e| \le \delta \\ \delta\big(|e| - \tfrac12\delta\big) & |e| > \delta \end{cases}$$

## Classification losses

- **Cross-entropy (log loss)**: $-\log \hat p_{\text{true}}$. The default for probabilistic classifiers and language models. It rewards calibrated probabilities, not just correct decisions.
- **Hinge loss**: $\max(0, 1 - y\,z)$ with $y \in \{-1, +1\}$. Used by SVMs. Zero once an example is on the correct side with a margin, so it ignores easy examples.
- **Focal loss**: cross-entropy multiplied by $(1 - \hat p_{\text{true}})^\gamma$, which down-weights easy examples so training focuses on hard ones. Popular in object detection with heavy class imbalance.

:::widget entropy
:::

## Numerically stable cross-entropy

Computing $\log(\text{softmax}(z))$ naively overflows: $e^{1000}$ is infinite in floating point. The fix uses the **log-sum-exp trick**. Since softmax is unchanged by subtracting a constant, subtract the largest logit $m$:

$$\log \hat p_k = z_k - m - \log\sum_j e^{z_j - m}.$$

Every exponent is now at most 0, so nothing overflows. This is why frameworks provide a combined `cross_entropy(logits, labels)` instead of asking you to apply softmax and then log: always pass **raw logits** to them.

:::callout interview Interview insight
"Implement a numerically stable softmax and cross-entropy" is a classic ML coding question. Mention the max-subtraction trick before you're asked, and test your code with logits like 1000 and −1000.
:::

## Matching the loss to the goal

The loss you train on is a convenient stand-in for what you care about. Accuracy, F1 and revenue aren't differentiable, so we optimise cross-entropy and then evaluate the real metric. Keep the gap in mind:

- If false negatives cost more than false positives, weight the classes in the loss, or move the decision threshold afterwards.
- If you need good probabilities (pricing, risk), cross-entropy plus a calibration check beats hinge loss.
- If you care about ranking (search, recommendations), ranking losses exist; you'll meet them in ML System Design.

:::exercise
id: loss-stable-ce
title: Stable softmax cross-entropy and Huber loss
--- prompt
Write `softmax_cross_entropy(logits, labels)`: `logits` has shape `(n, K)` and `labels` holds integer class ids of shape `(n,)`. Return the mean of $-\log \text{softmax}(z_i)_{y_i}$, computed with the log-sum-exp trick so huge logits don't overflow. Then write `huber(y, y_hat, delta=1.0)` returning the mean Huber loss.
--- starter
import numpy as np

def softmax_cross_entropy(logits, labels):
    z = np.asarray(logits, dtype=float)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(z)), labels])))

def huber(y, y_hat, delta=1.0):
    return 0.0
--- solution
import numpy as np

def softmax_cross_entropy(logits, labels):
    z = np.asarray(logits, dtype=float)
    labels = np.asarray(labels)
    m = z.max(axis=1, keepdims=True)
    log_probs = z - m - np.log(np.exp(z - m).sum(axis=1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(len(z)), labels]))

def huber(y, y_hat, delta=1.0):
    e = np.abs(np.asarray(y, dtype=float) - np.asarray(y_hat, dtype=float))
    return float(np.mean(np.where(e <= delta, 0.5 * e ** 2, delta * (e - 0.5 * delta))))
--- tests
import numpy as np
import warnings
warnings.simplefilter("ignore")
z = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.0]])
ref = -np.mean([np.log(np.exp(2.0) / np.exp(z[0]).sum()), np.log(np.exp(2.5) / np.exp(z[1]).sum())])
assert abs(softmax_cross_entropy(z, [0, 1]) - ref) < 1e-12, "Match the direct formula on small logits"
big = np.array([[1000.0, 0.0], [0.0, -1000.0]])
v = softmax_cross_entropy(big, [0, 0])
assert np.isfinite(v), "Huge logits must not overflow: use the max-subtraction trick"
assert abs(v) < 1e-9, "Both examples are confidently correct, so the loss is ~0"
assert abs(softmax_cross_entropy(np.zeros((4, 10)), [0, 1, 2, 3]) - np.log(10)) < 1e-12, "Uniform logits over 10 classes give ln 10"
assert abs(huber([0, 0], [0.5, 3.0]) - (0.125 + 2.5) / 2) < 1e-12, "Huber: ½e² inside δ, δ(|e| − ½δ) outside"
assert abs(softmax_cross_entropy([[0, 0], [0, 0], [np.log(3), 0]], [0, 1, 1]) - 4 * np.log(2) / 3) < 1e-12, "Average over the batch: (ln 2 + ln 2 + ln 4) / 3"
assert abs(huber([5, 1, 2], [2, 2, 2], delta=2.0) - (4 + 0.5 + 0) / 3) < 1e-12, "With delta = 2, errors of 3, 1 and 0 cost 2 × (3 - 1) = 4, 0.5 and 0"
--- hint
Subtract `z.max(axis=1, keepdims=True)` before exponentiating, and compute log-probabilities directly instead of taking the log of a softmax.
:::

:::quiz
Q: Which loss makes a regression model predict the conditional median?
- Mean squared error
+ Mean absolute error
- Cross-entropy
E: Minimising absolute error is minimised by the median; squared error by the mean.

Q: Your target has rare, enormous values (insurance claims). Which choices reduce their grip on training? (Select all that apply.)
+ Huber loss
+ Training on log of the target
+ Mean absolute error
- Squaring the target before training
E: Huber and MAE grow only linearly in the tails, and the log compresses the scale.

Q: Uniform logits over 4 classes. What is the cross-entropy loss (natural log)?
= ln(4)
E: Each class gets probability 1/4, so the loss is −ln(1/4) = ln 4 ≈ 1.386.

Q: Why should you pass raw logits, not softmax outputs, to a framework's cross_entropy function?
+ The combined function uses the log-sum-exp trick, which is numerically stable
- Softmax outputs are always wrong
- Logits are smaller numbers, so training is faster
E: Taking log(softmax(z)) separately can underflow to log 0 or overflow; the fused version avoids both.
:::
