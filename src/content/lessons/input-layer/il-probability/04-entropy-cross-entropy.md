---
id: entropy-cross-entropy
title: Entropy, Cross-Entropy and KL Divergence
summary: Measuring uncertainty and surprise in bits, why cross-entropy is the loss of choice, and the divergence that shows up in VAEs, RLHF and distillation.
minutes: 18
xp: 70
tags: information theory, entropy, cross-entropy, kl divergence
---

Information theory gives machine learning its favourite loss function and some of its most useful ideas. All of it starts with one question: *how surprised should I be?*

## Surprise and entropy

An outcome with probability $p$ carries $-\log_2 p$ bits of **surprise**: a fair coin flip is 1 bit, a one-in-a-million event about 20 bits. **Entropy** is the average surprise of a distribution:

$$H(p) = -\sum_x p(x)\log p(x).$$

Entropy is highest for a uniform distribution (maximum uncertainty) and zero when one outcome is certain. A fair coin has 1 bit of entropy; a coin that lands heads 99% of the time has only about 0.08 bits. In bits, entropy is about how many yes/no questions per outcome the best strategy needs, on average, when it can ask about many outcomes at once.

## Cross-entropy

Now suppose the true distribution is $p$ but you believe $q$. Your average surprise is the **cross-entropy**:

$$H(p, q) = -\sum_x p(x)\log q(x).$$

For classification, the true distribution is one-hot: all its mass sits on the correct class $y$. Cross-entropy then collapses to

$$H(p, q) = -\log q(y),$$

the negative log-probability your model gave the right answer. That's the classification loss you met in the last lesson, now with a second meaning: you're minimising your model's surprise at the truth.

## KL divergence

The **Kullback–Leibler divergence** measures the extra surprise from using $q$ instead of $p$:

$$D_{\mathrm{KL}}(p \,\|\, q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = H(p, q) - H(p).$$

It's zero only when $q = p$, and always non-negative. Since $H(p)$ doesn't depend on your model, **minimising cross-entropy is the same as minimising KL divergence** to the true distribution. KL also turns up in:

- **VAEs**, which keep the latent distribution close to a prior;
- **RLHF and RL for LLMs**, which penalise drifting too far from the original model;
- **knowledge distillation**, where a small model matches a big model's output distribution.

One warning: KL is not symmetric. $D_{\mathrm{KL}}(p\|q) \neq D_{\mathrm{KL}}(q\|p)$ in general, and the direction changes behaviour.

:::widget entropy
:::

## Perplexity

Language models report **perplexity**: the exponential of the average cross-entropy per token,

$$\text{PPL} = \exp\left(-\frac{1}{N}\sum_{t=1}^{N}\log q(w_t \mid w_{<t})\right).$$

A perplexity of 20 means the model is, on average, as uncertain as if it were choosing uniformly among 20 tokens. Lower is better.

:::callout warning Bits or nats?
With $\log_2$ the unit is bits; with the natural log (what deep-learning libraries use) it's nats. One nat is about 1.44 bits. Mixing them up is a common source of confusing numbers.
:::

:::exercise
id: info-cross-entropy
title: Entropy, cross-entropy and KL
--- prompt
Write three functions over probability vectors (NumPy arrays that sum to 1), using natural logs: `entropy(p)`, `cross_entropy(p, q)` and `kl(p, q)`. Treat $0 \log 0$ as 0, so only sum over entries where `p > 0`.
--- starter
import numpy as np

def entropy(p):
    return 0.0

def cross_entropy(p, q):
    return 0.0

def kl(p, q):
    return 0.0
--- solution
import numpy as np

def entropy(p):
    p = np.asarray(p, dtype=float)
    nz = p > 0
    return float(-np.sum(p[nz] * np.log(p[nz])))

def cross_entropy(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    nz = p > 0
    return float(-np.sum(p[nz] * np.log(q[nz])))

def kl(p, q):
    return cross_entropy(p, q) - entropy(p)
--- tests
import numpy as np
assert abs(entropy([0.5, 0.5]) - np.log(2)) < 1e-12, "A fair coin has entropy ln 2 nats"
assert abs(entropy([1.0, 0.0])) < 1e-12, "A certain outcome has zero entropy (0 log 0 counts as 0)"
assert abs(cross_entropy([0, 1, 0], [0.2, 0.7, 0.1]) + np.log(0.7)) < 1e-12, "With a one-hot p, cross-entropy is −log q(true class)"
p, q = np.array([0.6, 0.3, 0.1]), np.array([0.3, 0.3, 0.4])
assert kl(p, q) > 0, "KL is positive when q differs from p"
assert abs(kl(p, p)) < 1e-12, "KL(p, p) = 0"
assert abs(kl(p, q) - kl(q, p)) > 1e-3, "KL is not symmetric"
assert abs(cross_entropy([1.0, 0.0], [1.0, 0.0])) < 1e-12, "An outcome with p = 0 contributes nothing, even if q is 0 there too"
--- hint
Mask with `nz = p > 0`, then `-np.sum(p[nz] * np.log(...))`. KL is cross-entropy minus entropy.
:::

:::quiz
Q: What is the entropy, in bits, of a fair four-sided die?
= 2
E: Four equally likely outcomes: log₂ 4 = 2 bits.

Q: A language model's average cross-entropy is ln 50 nats per token. What is its perplexity?
= 50
E: Perplexity = exp(cross-entropy) = 50.

Q: Why does minimising cross-entropy also minimise the KL divergence to the true distribution?
+ Because H(p, q) = H(p) + KL(p‖q), and H(p) does not depend on the model
- Because KL divergence is always zero
- Because cross-entropy and KL are the same number
E: The entropy of the data is a constant, so the two objectives differ by a constant.

Q: Which statements about KL divergence are true? (Select all that apply.)
+ It is never negative
+ It equals zero only when the two distributions are equal
- It is symmetric in its two arguments
+ It appears in VAEs, RLHF and distillation
E: KL(p‖q) and KL(q‖p) are generally different.
:::
