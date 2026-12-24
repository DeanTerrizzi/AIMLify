---
id: scaling-laws
title: Scaling Laws
summary: Why loss falls predictably with model size, data and compute. Power laws, the Chinchilla compute-optimal recipe and its caveats, over-training for cheaper inference, data limits, emergence and test-time compute.
minutes: 24
xp: 120
tags: scaling laws, chinchilla, compute, llm
---

Training a frontier model costs tens or hundreds of millions of dollars, so nobody guesses its size. They run a series of small experiments, fit a **scaling law**, and extrapolate. The surprising empirical fact behind modern AI is that language-model loss improves **smoothly and predictably** as models, data and compute grow, over many orders of magnitude.

## Power laws

Kaplan et al. (2020) found that test loss follows power laws in the number of parameters $N$, the number of training tokens $D$ and the compute $C$, as long as the other two aren't the bottleneck:

$$L(N) \approx \Big(\frac{N_c}{N}\Big)^{\alpha_N}.$$

On a log–log plot that's a straight line. Architectural details such as depth versus width mattered far less than scale itself. That predictability is what justified ever-larger training runs.

## The Chinchilla correction

For a fixed compute budget $C \approx 6ND$, how should you split it between a bigger model and more tokens? Hoffmann et al. (2022) trained over 400 models and found that $N$ and $D$ should grow in **roughly equal proportion**, about **20 tokens per parameter**, far more data than earlier models had used. Their 70B-parameter Chinchilla, trained on 1.4 trillion tokens, beat the 280B-parameter Gopher, which used the same compute but far fewer tokens.

They also fitted a parametric form:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}.$$

$E$ is the irreducible loss (the entropy of natural text itself); the other terms are the penalties for a finite model and finite data. Minimising it subject to $6ND = C$ gives $N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)}$ and $D_{\text{opt}} \propto C^{\alpha/(\alpha+\beta)}$.

:::widget scaling-laws
{"logC": 22}
:::

:::callout warning The constants are debated
The lab uses the paper's published parametric fit, which implies **more** than 20 tokens per parameter (around 60 at $10^{22}$ FLOPs, rising with budget). A 2024 replication (Besiroglu et al.) found that fit was imprecise and that a corrected fit agrees with the roughly 20-to-1 ratio from the paper's other two methods. The lesson for research: treat fitted constants as estimates with error bars, and check them against other evidence.
:::

## Optimal for training is not optimal for use

Chinchilla optimises loss for a fixed **training** budget. But a popular model is used billions of times, and a smaller model is cheaper for every one of those calls. So modern models are deliberately **over-trained**: Llama 3's 8B model saw over 15 trillion tokens, nearly 2,000 tokens per parameter. The loss is slightly worse than a compute-optimal model of the same training cost would reach, but the total cost of training plus serving is much lower.

## Running out of data

High-quality text is finite. Muennighoff et al. (2023) found that repeating data for up to about four epochs is nearly as good as fresh data, but returns then fall off quickly. Hence the interest in data quality and filtering, synthetic data, multilingual and code data, and other modalities.

## Emergence

Some abilities, such as multi-step arithmetic, seem to appear abruptly once models pass a certain size. Schaeffer et al. (2023) argued that many such jumps are artefacts of all-or-nothing metrics like exact match: measured with continuous metrics, improvement is often smooth. Both views have support, and predicting *specific* capabilities is much harder than predicting loss.

## Scaling in practice

- **Fit on small runs, extrapolate to big ones**: model size, token count and even the expected final loss are chosen this way.
- **Hyperparameters shift with scale**: the best learning rate usually falls as models grow. Parameterisations such as μP (maximal update parameterisation) let hyperparameters tuned on a small model transfer to a large one.
- **Test-time compute** is a second axis: reasoning models improve as they spend more inference compute on longer chains of thought or more samples (see the Reasoning & Test-Time Compute module).

:::exercise
id: scaling-compute-optimal
title: Find the compute-optimal model
--- prompt
Write `chinchilla_loss(N, D)` using $L = 1.69 + 406.4/N^{0.34} + 410.7/D^{0.28}$, and `compute_optimal(C)` returning the `(N, D)` that minimises the loss subject to $6ND = C$. Search over model sizes on a fine logarithmic grid from $10^6$ to $10^{13}$ parameters (or use the closed form from the lesson).
--- starter
import numpy as np

def chinchilla_loss(N, D):
    return 1.69 + 406.4 / N ** 0.34 + 410.7 / D ** 0.28

def compute_optimal(C):
    N = 1e9
    return N, C / (6 * N)
--- solution
import numpy as np

def chinchilla_loss(N, D):
    return 1.69 + 406.4 / N ** 0.34 + 410.7 / D ** 0.28

def compute_optimal(C):
    Ns = np.logspace(6, 13, 200001)
    Ds = C / (6 * Ns)
    i = int(np.argmin(chinchilla_loss(Ns, Ds)))
    return float(Ns[i]), float(Ds[i])
--- tests
import numpy as np
C = 1e22
N, D = compute_optimal(C)
assert abs(6 * N * D / C - 1) < 1e-6, "The answer must use exactly the compute budget: 6ND = C"
L = chinchilla_loss(N, D)
for f in (3, 1 / 3):
    assert chinchilla_loss(N * f, D / f) > L, "A model 3x bigger or smaller (same compute) should have a higher loss"
N20, _ = compute_optimal(1e20)
N24, _ = compute_optimal(1e24)
expo = np.log(N24 / N20) / np.log(1e4)
assert abs(expo - 0.28 / 0.62) < 0.01, "The optimal size should grow like C to the power beta/(alpha + beta), about 0.45"
--- hint
Evaluate the loss on a grid of N values with D = C / (6N) and take the argmin. Closed form: set the derivative of the loss with respect to N to zero after substituting D = C/(6N).
:::

:::quiz
Q: Under the Chinchilla rule of thumb, roughly how many training tokens suit a 10-billion-parameter model?
= 200e9 ~ 10%
E: About 20 tokens per parameter: 200 billion tokens.

Q: Why do modern labs train small models on far more tokens than compute-optimal?
+ Smaller models are cheaper to serve once trained
- Compute-optimal training is impossible, because no cluster is large enough for it
- More tokens always reduce loss to zero
E: Over-training trades a little extra training compute for much cheaper inference.

Q: In L(N, D) = E + A/N^α + B/D^β, what does E represent?
+ The loss that no model can remove
- The size of each token's embedding
- The number of epochs that are needed
E: Even a perfect model can't predict genuinely unpredictable text.

Q: What did Schaeffer et al. argue about many "emergent" abilities?
+ Sudden jumps often come from all-or-nothing metrics
- They are impossible to measure, because no benchmark existed before they appeared
- They only occur in small models
E: Exact-match scores turn steady improvements into apparent leaps.
:::
