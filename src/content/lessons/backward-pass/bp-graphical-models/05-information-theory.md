---
id: information-theory
title: Information Theory for Machine Learning
summary: The mathematics of surprise, codes and shared information. Entropy and the source coding theorem, Huffman and arithmetic coding, cross-entropy as code length and why language modelling is compression, mutual information and the data processing inequality, the family of divergences, and rate–distortion, minimum description length and Fisher information.
minutes: 30
xp: 140
tags: information theory, entropy, cross-entropy, mutual information, compression, kl divergence
added: 0.5.0
---

Shannon founded information theory in 1948 to answer engineering questions: how far can a message be compressed, and how fast can it be sent over a noisy channel? Its answers turned out to be central to machine learning. The standard classification loss is a code length, the main regulariser of variational models is a divergence, and the best predictors are the best compressors.

## Entropy

The **entropy** of a discrete distribution is its average surprise:

$$H(X) = -\sum_x p(x)\log p(x)$$

measured in **bits** with base-2 logarithms or **nats** with natural ones. It's 0 for a certain outcome and largest, $\log K$, for a uniform distribution over $K$ outcomes. A fair coin has 1 bit; a coin that lands heads 90% of the time has about 0.47.

Entropy adds up along a **chain rule**, $H(X, Y) = H(X) + H(Y \mid X)$, where the **conditional entropy** $H(Y \mid X)$ is the average entropy of $Y$ once $X$ is known. Conditioning never increases entropy on average. For continuous variables, **differential entropy** $-\int p \log p$ behaves differently: it can be negative and changes under a change of variables. Among distributions with a given variance, the Gaussian has the largest, $\tfrac12\log(2\pi e\sigma^2)$, which is one reason Gaussian noise is the "least informative" assumption.

## Codes and compression

A **prefix code** assigns each symbol a binary codeword, none of which begins another, so a stream can be decoded unambiguously. The **Kraft inequality** says codeword lengths $\ell_x$ are achievable exactly when $\sum_x 2^{-\ell_x} \le 1$. From it follows Shannon's **source coding theorem**: the expected length of any prefix code is at least the entropy, and lengths $\lceil -\log_2 p(x) \rceil$ come within 1 bit of it:

$$H(X) \le \mathbb{E}[\ell] < H(X) + 1$$

**Huffman coding** finds the optimal prefix code by repeatedly merging the two least likely symbols. **Arithmetic coding** does better still for long messages. It encodes a whole sequence in about $-\log_2 p(\text{sequence})$ bits, within a couple of bits of the ideal, so the per-symbol overhead vanishes.

Code with the wrong distribution, $q$ instead of the true $p$, and the average length becomes the **cross-entropy**:

$$H(p, q) = -\sum_x p(x)\log q(x) = H(p) + \mathrm{KL}(p \,\|\, q)$$

The **KL divergence is exactly the overhead**, in bits per symbol, of using a code built for the wrong distribution.

## Cross-entropy, perplexity and compression

Training a classifier or language model with cross-entropy loss minimises the code length of the training data under the model, which is the same as maximum likelihood and the same as minimising $\mathrm{KL}(p_{\text{data}} \,\|\, q_{\text{model}})$. **Perplexity**, $2^{H}$ with $H$ in bits per token, is the effective number of equally likely choices the model is weighing at each step. Because tokenisers differ, comparisons across models use **bits per byte** or bits per character instead.

The link runs both ways: **a good predictor is a good compressor**. Pair a language model with arithmetic coding and its cross-entropy *is* the compressed size. Delétang and others (2024) used a 70-billion-parameter language model trained mainly on text to compress ImageNet image patches to 43.4% of their raw size and LibriSpeech audio to 16.4%, beating PNG (58.5%) and FLAC (30.3%), compressors designed for those formats.

## Mutual information

The **mutual information** between $X$ and $Y$ is the reduction in uncertainty about one from learning the other:

$$\begin{aligned} I(X; Y) &= H(X) - H(X \mid Y) \\ &= \mathrm{KL}\big(p(x, y) \,\|\, p(x)p(y)\big) \end{aligned}$$

It's symmetric, never negative, and zero exactly when $X$ and $Y$ are independent. Unlike correlation, it detects any kind of dependence.

The **data processing inequality** says that if $X \to Y \to Z$ is a Markov chain, then $I(X; Z) \le I(X; Y)$. No processing of $Y$, however clever, creates new information about $X$. A network's deeper layers can't know more about the input than its earlier ones; they can only discard and reorganise.

Contrastive learning optimises mutual information indirectly. The **InfoNCE** loss (van den Oord and others, 2018) scores how well a model picks the matching pair out of $N$ candidates, and $\log N$ minus the loss is a lower bound on the mutual information between two views of the same data. That bound can never exceed $\log N$, one reason contrastive methods use large batches. The **information bottleneck** view says good representations keep information about the label while discarding the rest of the input. It's appealing, but its specific claims about training dynamics have been disputed (Saxe and others, 2018).

## Divergences between distributions

Different jobs need different ways of comparing distributions:
- **KL** is asymmetric. Minimising $\mathrm{KL}(p \,\|\, q)$ over $q$, as maximum likelihood does, is **mass-covering**: $q$ must put probability wherever $p$ does. Minimising $\mathrm{KL}(q \,\|\, p)$, as variational inference does, is **mode-seeking**: $q$ can ignore parts of $p$ but mustn't put mass where $p$ has little.
- **Jensen–Shannon** divergence is symmetric and bounded by $\log 2$. The original GAN objective minimises it.
- **Total variation** is half the $L_1$ distance between the distributions. **Pinsker's inequality** bounds it by KL: $\mathrm{TV} \le \sqrt{\mathrm{KL}/2}$ in nats.
- **Wasserstein** distances measure the cost of moving one distribution's mass onto the other. They stay informative when the supports don't overlap, where KL is infinite and Jensen–Shannon is stuck at $\log 2$.
- All but Wasserstein belong to the **f-divergence** family, $\mathbb{E}_q[f(p/q)]$ for a convex $f$.

## Rate, description length and Fisher information

**Rate–distortion theory** asks how many bits per symbol you need to describe $X$ if a reconstruction $\hat X$ may have average distortion up to $D$. The answer is the smallest mutual information $I(X; \hat X)$ compatible with that distortion. For a Gaussian source with squared error, it's $\tfrac12\log_2(\sigma^2/D)$ bits. A β-VAE's objective trades the same two quantities: the KL term is a rate and the reconstruction term a distortion (Alemi and others, 2018).

The **minimum description length** principle says the best model minimises the bits needed to describe the model plus the bits needed to describe the data given the model. It's Occam's razor with units, and the $\mathrm{KL}(Q \,\|\, P)$ in PAC-Bayes bounds can be read as exactly such a description length.

**Fisher information** measures how sharply the likelihood pins down a parameter: $I(\theta) = \mathbb{E}\big[(\partial_\theta \log p(x \mid \theta))^2\big]$. The **Cramér–Rao bound** says no unbiased estimator from $n$ samples can have variance below $1/(n\,I(\theta))$. It's the same Fisher matrix that natural-gradient methods use as a metric.

:::exercise
id: information
title: Entropy, codes and mutual information
--- prompt
Use base-2 logarithms unless told otherwise, and treat $0 \log 0$ as 0. Implement:

- `entropy(p, base=2)`, `cross_entropy(p, q, base=2)` and `kl(p, q, base=2)` for discrete distributions given as arrays.
- `mutual_information(joint, base=2)` for a 2-D array of joint probabilities $p(x, y)$.
- `huffman_lengths(p)` returns the codeword length of each symbol in an optimal Huffman code. Use `heapq`: start with one group per symbol, repeatedly pop the two least likely groups, add 1 to the length of every symbol in both, and push their union back with the summed probability. Break ties with a counter so groups are never compared directly.
- `bits_per_char(text, prob)` returns the average of $-\log_2 \mathrm{prob}(\text{prev}, \text{char})$ over the characters of `text`, where `prev` is the previous character, or `None` for the first one.
--- starter
import heapq
import itertools
import math
import numpy as np

def entropy(p, base=2):
    return float(len(p))

def cross_entropy(p, q, base=2):
    return entropy(p, base)

def kl(p, q, base=2):
    return 0.0

def mutual_information(joint, base=2):
    return 0.0

def huffman_lengths(p):
    return [math.ceil(-math.log2(x)) for x in p]

def bits_per_char(text, prob):
    return 0.0
--- solution
import heapq
import itertools
import math
import numpy as np

def _log(x, base):
    return math.log(x) / math.log(base)

def entropy(p, base=2):
    return -sum(x * _log(x, base) for x in p if x > 0)

def cross_entropy(p, q, base=2):
    return -sum(a * _log(b, base) for a, b in zip(p, q) if a > 0)

def kl(p, q, base=2):
    return sum(a * _log(a / b, base) for a, b in zip(p, q) if a > 0)

def mutual_information(joint, base=2):
    P = np.asarray(joint, float)
    px, py = P.sum(axis=1), P.sum(axis=0)
    total = 0.0
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            if P[i, j] > 0:
                total += P[i, j] * _log(P[i, j] / (px[i] * py[j]), base)
    return total

def huffman_lengths(p):
    lengths = [0] * len(p)
    counter = itertools.count()
    heap = [(x, next(counter), [i]) for i, x in enumerate(p)]
    heapq.heapify(heap)
    while len(heap) > 1:
        pa, _, a = heapq.heappop(heap)
        pb, _, b = heapq.heappop(heap)
        for i in a + b:
            lengths[i] += 1
        heapq.heappush(heap, (pa + pb, next(counter), a + b))
    return lengths

def bits_per_char(text, prob):
    total, prev = 0.0, None
    for ch in text:
        total -= math.log2(prob(prev, ch))
        prev = ch
    return total / len(text)
--- tests
import math
import numpy as np
from collections import Counter
assert abs(entropy([0.5, 0.5]) - 1) < 1e-12 and entropy([1.0, 0.0]) == 0 and abs(entropy([1 / 8] * 8) - 3) < 1e-12, "1 bit, 0 bits, 3 bits"
assert abs(entropy([0.9, 0.1]) - 0.4690) < 1e-4 and abs(entropy([0.5, 0.5], base=math.e) - math.log(2)) < 1e-12, "A 90/10 coin carries 0.47 bits; a fair one ln 2 nats"
p, q = [0.5, 0.3, 0.2], [0.2, 0.5, 0.3]
assert abs(cross_entropy(p, q) - entropy(p) - kl(p, q)) < 1e-12, "Cross-entropy = entropy + KL: KL is the cost of the wrong code"
assert abs(kl([0.5, 0.5], [0.9, 0.1]) - 0.7370) < 1e-4 and kl(p, q) != kl(q, p), "KL is asymmetric"
assert abs(mutual_information([[0.25, 0.25], [0.25, 0.25]])) < 1e-12 and abs(mutual_information([[0.5, 0], [0, 0.5]]) - 1) < 1e-12, "Independent: 0 bits; a perfect copy: 1 bit"
def bsc(px, f):
    return np.array([[px[x] * (1 - f if y == x else f) for y in range(2)] for x in range(2)])
xy = bsc([0.5, 0.5], 0.1)
assert abs(mutual_information(xy) - (1 - entropy([0.9, 0.1]))) < 1e-12, "A channel flipping 10% of bits carries 1 − H(0.1) ≈ 0.53 bits"
yz = np.array([[0.8, 0.2], [0.2, 0.8]])
xz = xy @ yz
assert mutual_information(xz) < mutual_information(xy), "Data processing: adding more noise after Y can only lose information about X"
assert huffman_lengths([0.5, 0.25, 0.125, 0.125]) == [1, 2, 3, 3], "Dyadic probabilities get lengths −log₂ p exactly"
rng = np.random.default_rng(0)
for _ in range(20):
    probs = rng.dirichlet(np.ones(7))
    L = huffman_lengths(list(probs))
    avg = float(np.dot(probs, L))
    assert entropy(probs) <= avg + 1e-12 < entropy(probs) + 1, "Source coding theorem: H ≤ E[ℓ] < H + 1"
    assert abs(sum(2.0 ** -l for l in L) - 1) < 1e-12, "A Huffman code is complete: the Kraft sum is exactly 1"
text = ("the model predicts the next character and the better it predicts the fewer bits it needs to encode the text "
        "because every surprise costs bits and every confident correct guess is nearly free ") * 3
alphabet = sorted(set(text))
uniform = lambda prev, ch: 1 / len(alphabet)
uni_counts = Counter(text)
unigram = lambda prev, ch: (uni_counts[ch] + 1) / (len(text) + len(alphabet))
pairs = Counter(zip(text, text[1:]))
bigram = lambda prev, ch: unigram(prev, ch) if prev is None else (pairs[(prev, ch)] + 1) / (uni_counts[prev] + len(alphabet))
u, g1, g2 = bits_per_char(text, uniform), bits_per_char(text, unigram), bits_per_char(text, bigram)
assert abs(u - math.log2(len(alphabet))) < 1e-12, "A uniform model needs log₂ of the alphabet size per character"
assert g2 < g1 < u, f"Better predictions, shorter codes: uniform {u:.2f}, unigram {g1:.2f}, bigram {g2:.2f} bits per character"
J = np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.1]])
assert abs(mutual_information(J) - (entropy(J.sum(axis=1)) + entropy(J.sum(axis=0)) - entropy(J.ravel()))) < 1e-12, "I(X; Y) = H(X) + H(Y) − H(X, Y), for any table: here X has 2 values and Y has 3"
--- hint
Mutual information is the KL divergence between the joint and the product of its marginals: sum P[i, j] · log(P[i, j] / (px[i] · py[j])) over the non-zero entries. In Huffman coding, each merge adds one bit to every symbol inside the two merged groups.
:::

:::quiz
Q: A source emits four symbols with probabilities 1/2, 1/4, 1/8 and 1/8. What is its entropy in bits?
= 1.75
E: 0.5·1 + 0.25·2 + 0.125·3 + 0.125·3 = 1.75. A Huffman code achieves it exactly here.

Q: You compress data from p using a code designed for q. How many extra bits per symbol do you pay on average?
+ KL(p ‖ q)
- KL(q ‖ p)
- H(q)
E: The cross-entropy H(p, q) equals H(p) + KL(p ‖ q).

Q: A language model has a cross-entropy of 3 bits per token. What is its perplexity?
= 8
E: 2³ = 8: on average, the model is as uncertain as a uniform choice among eight tokens.

Q: X → Y → Z is a Markov chain. What does the data processing inequality guarantee?
+ I(X; Z) ≤ I(X; Y)
- I(X; Z) ≥ I(X; Y)
- I(Y; Z) = 0
E: Processing Y can't create new information about X.

Q: Why must contrastive learning with InfoNCE use many negatives to measure large mutual information?
+ The InfoNCE bound can never exceed log N, where N is the number of candidates per example
- More negatives make the loss convex
- Mutual information is undefined for small batches
E: With N candidates the bound saturates at log N, however dependent the two views really are.
:::
