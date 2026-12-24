---
id: low-rank-distillation
title: Low-Rank Factorisation and Distillation
summary: Two ways to shrink a model without deleting single weights. Replacing big matrices with products of thin ones, with the theory that says how good the best approximation can be and a data-aware version that does better on real inputs; and training a small model to imitate a large one, from why soft targets work to matching features, the teacher–student gap, and distilling language models.
minutes: 28
xp: 120
tags: low-rank, svd, distillation, compression, efficiency
added: 0.5.0
---

Pruning deletes weights. This lesson covers two other ways to make a model smaller. The first keeps every layer but replaces each large matrix with the product of two thin ones. The second throws the large model away entirely and trains a small one to imitate it. In practice they are combined, with each other and with pruning and quantisation, and the best small models today are rarely trained any other way.

## Low-rank factorisation

A weight matrix $W$ of shape $m \times n$ costs $mn$ parameters, and $mn$ multiply–adds per input. If its rank is $k$, it can be written exactly as a product:

$$W = AB$$

with $A$ of shape $m \times k$ and $B$ of shape $k \times n$. The two factors together hold $k(m + n)$ numbers, and applying them to a vector takes $k(m + n)$ multiply–adds: first $B$, then $A$, as two thin linear layers with nothing between them. That is a saving only when the rank is small enough:

$$k(m + n) < mn \iff k < \frac{mn}{m + n}$$

For a square matrix the break-even rank is $n/2$. A $4096 \times 4096$ layer at rank 512 keeps a quarter of its parameters.

### The best approximation, and how good it can be

Trained weights are never exactly low-rank, so the question becomes how well a rank-$k$ matrix can approximate them. Take the singular value decomposition $W = U \Sigma V^\top$, with singular values $\sigma_1 \ge \sigma_2 \ge \dots$, and keep only the largest $k$. The **Eckart–Young–Mirsky theorem** says that this truncated SVD, $W_k$, is the best rank-$k$ approximation there is, both in the Frobenius norm and in the spectral norm. The errors are set by the singular values you drop:

$$\lVert W - W_k \rVert_F^2 = \sum_{i > k} \sigma_i^2$$

and $\lVert W - W_k \rVert_2 = \sigma_{k+1}$. The share of the squared Frobenius norm that the approximation keeps is often called its **energy**:

$$E(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_i \sigma_i^2}$$

To pick a rank, choose the smallest $k$ with enough energy, layer by layer. To build the two layers, split the singular values evenly between them, which keeps their scales balanced:

$$A = U_k \Sigma_k^{1/2}, \quad B = \Sigma_k^{1/2} V_k^\top$$

The LoRA lab shows this machinery on a fine-tuning update: the singular values, the energy a rank-$r$ approximation captures, and the parameters it costs. The same picture applies to any weight matrix.

:::widget lora
:::

### What works in practice

How well this works depends on how fast the singular values fall, and for many trained weights they fall slowly. The weight matrices of large transformers are usually close to full rank. Truncating them hard hurts accuracy, and you need fine-tuning afterwards to recover. Weight *updates* are a different matter: the change fine-tuning makes is often close to low-rank, which is why LoRA works so well.

Some parts of a model factorise well:
- **Embeddings.** ALBERT replaced its vocabulary-by-hidden embedding matrix with a small embedding size followed by a projection, cutting most of the embedding parameters with little loss.
- **Convolutions.** A $k \times k$ convolution can often be split into a $k \times 1$ and a $1 \times k$ one, or into a depthwise and a pointwise step (the TinyML lesson covers this). Tensor decompositions such as CP and Tucker factorise the whole four-dimensional kernel.
- **Training memory.** GaLore keeps the weights full-rank but projects each gradient onto a low-rank subspace before the optimiser sees it. That cuts the memory for optimiser state, which is often larger than the model itself.

### Matching the outputs, not the weights

Truncated SVD minimises the error in the weights. What matters, though, is the error in the layer's *outputs* on the inputs it actually sees. Real activations are far from uniform: a few directions carry most of the variance, and some directions hardly occur at all. Plain SVD spends rank on directions of $W$ that real inputs never excite.

Write the calibration inputs as the rows of $X$, so the layer's outputs are the rows of $XW^\top$. Factor the input covariance with a Cholesky decomposition, $X^\top X = LL^\top$. Then for any approximation $\hat W$:

$$\lVert (W - \hat W) X^\top \rVert_F = \lVert (W - \hat W) L \rVert_F$$

So the best rank-$k$ approximation *in output error* comes from truncating $WL$ instead of $W$, then undoing the change of variables:

$$\hat W = (WL)_k\, L^{-1}$$

Eckart–Young applies to $WL$, so this is exactly optimal, not a heuristic. Methods for compressing LLMs such as ASVD and SVD-LLM build on this idea of fitting the activations. The same principle, minimising the error on real inputs, appeared in SparseGPT in the previous lesson and returns in quantisation in the next.

## Knowledge distillation

Factorisation keeps the architecture and squeezes it. Distillation lets you pick any small architecture you like, and then trains it to behave like the large model, the **teacher**. The synthetic data lesson introduced the basic recipe: soften the teacher's and the student's output distributions with a temperature $T$, and minimise $T^2$ times the KL divergence from teacher to student, usually alongside the ordinary loss on true labels. This section covers why that works, and how distillation is used to compress models.

### Why soft targets teach more

A hard label says which class is right. The teacher's distribution also says how wrong each wrong answer is: this image is mostly a cat, slightly a lynx, and not at all a truck. That similarity structure is information the labels don't contain, and Hinton called it "dark knowledge". Soft targets also vary less from example to example than hard labels, so the student's gradients are less noisy, and it can learn from fewer examples and at higher learning rates.

The gradient shows exactly what the student is asked to do. Let $p = \mathrm{softmax}(v / T)$ be the teacher's softened distribution, with logits $v$, and $q = \mathrm{softmax}(z / T)$ the student's. For the loss $T^2\,\mathrm{KL}(p \,\|\, q)$, the gradient with respect to the student's logits is:

$$\frac{\partial \mathcal{L}}{\partial z_i} = T\,(q_i - p_i)$$

The student is simply pushed towards the teacher's probabilities. Now let the temperature grow, with logits centred to zero mean over the $N$ classes. Each probability tends to $(1 + z_i / T)/N$, and the gradient tends to:

$$T\,(q_i - p_i) \approx \frac{z_i - v_i}{N}$$

which is the gradient of a squared error between the logits. At high temperature, distillation becomes **logit matching**, which Ba and Caruana had used directly in 2014. The derivation also explains the $T^2$: without it, the gradient would shrink like $1/T^2$, and changing the temperature would silently change the effective learning rate.

### What else to match

The outputs are only the last layer. A student can also be trained to match:
- **Intermediate features.** FitNets train the student's middle layers to predict the teacher's, through a small learned projection when their widths differ.
- **Attention.** Attention transfer matches where the two networks attend. MiniLM matches the distributions in the teacher's last self-attention layer, and the relations between its values.
- **Relations between examples.** Relational distillation matches the distances and angles between the representations of different inputs, not the representations themselves.

DistilBERT combined several of these. It took every other layer of BERT as its starting point, then trained on soft targets, masked language modelling and a loss that aligned its hidden states with BERT's. The result was 40% smaller and 60% faster, while keeping about 97% of BERT's score on a standard language-understanding benchmark.

### Practical lessons

**The transfer set needs no labels.** The student imitates the teacher on whatever inputs you give it, so unlabelled data works, and more varied inputs help. One careful study found that distillation works best when it is **patient and consistent** (Beyer and colleagues, 2022). *Consistent* means the teacher and student see exactly the same augmented view of each image, so the student matches the teacher's function rather than a moving target. *Patient* means training for far longer than usual: distillation keeps improving long after ordinary training would have stopped.

**A bigger teacher isn't always better.** When the gap in size is large, the student can't represent what the teacher does, and the extra knowledge is wasted. Distilling first into a medium-sized "teacher assistant", and from it into the small model, can help (Mirzadeh and colleagues, 2020).

**Students can beat their teachers.** Distil a network into a student of the *same* size, and the student often ends up more accurate than the teacher (Furlanello and colleagues, 2018). The soft targets act as a regulariser as well as a source of knowledge.

### Distilling language models

**Token by token.** Matching the teacher's full next-token distribution at every position is the richest signal, but it needs the same vocabulary for teacher and student, and full distributions over a large vocabulary are expensive to store. A common compromise is to keep only the teacher's top few dozen probabilities at each position and renormalise.

**Which direction of KL.** For distributions $p$ and $q$:

$$\mathrm{KL}(p \,\|\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)}$$

The usual **forward** KL, from teacher to student, punishes the student heavily wherever the teacher puts probability and the student doesn't. So it spreads its probability over everything the teacher might say: it is *mode-covering*. A small student that can't represent all of it ends up putting probability on mixtures that are neither answer. The **reverse** KL, from student to teacher, punishes the student wherever it puts probability and the teacher doesn't. So it concentrates on what it can represent well, and ignores the rest: it is *mode-seeking*. MiniLLM argued that reverse KL suits generation better, because a confident answer that matches one mode beats a blurry average of several.

**Whole sequences.** Sequence-level distillation simply trains the student on the teacher's generated outputs, which needs no access to the teacher's probabilities. On-policy distillation lets the student generate and has the teacher score each token, so the student learns from its own mistakes. The synthetic data lesson covers both.

**Distillation is now the default way to make small models.** Gemma 2's smaller models were pre-trained on a larger model's next-token distributions, not on the raw next token, and the report credits this with clear gains at the same size. NVIDIA's Minitron models were pruned from a larger model and then distilled from it, using a small fraction of the original training tokens. DeepSeek-R1's smaller reasoning models were fine-tuned on reasoning traces generated by the large one.

## Choosing a method

| Method | What it saves | What it needs | Speed-up depends on hardware? |
|---|---|---|---|
| Unstructured pruning | storage | a mask; some retraining | yes |
| Structured pruning | storage, memory, compute | retraining or distillation | no |
| Low-rank factorisation | storage, memory, compute (at low enough rank) | an SVD; usually fine-tuning | no |
| Distillation | everything: you choose the student | a teacher, data and a full training run | no |
| Quantisation | storage, memory traffic, often compute | calibration data, or training | yes |

The methods stack. A typical pipeline today prunes a large model to the shape you want, distils it to recover, then quantises the result. The next lesson goes deep on that last step.

:::exercise
id: low-rank-kd
title: Factorise, whiten and distil
--- prompt
Implement these in NumPy.

- `factorize(W, k)`: return `(A, B)`, the best rank-`k` approximation of `W` as `A @ B`, with `A` of shape `m × k` and `B` of shape `k × n`. Split the singular values evenly, so that column `j` of `A` and row `j` of `B` have the same norm.
- `rank_for_energy(W, target)`: the smallest rank whose truncated SVD keeps at least `target` of the energy (the share of the sum of squared singular values).
- `whitened_low_rank(W, X, k)`: the rank-`k` approximation `A @ B` that minimises the error in the layer's outputs on calibration inputs `X`, one input per row, so the outputs are `X @ W.T`. Use the Cholesky factor of `X.T @ X`.
- `kd_gradient(student_logits, teacher_logits, T)`: the gradient, with respect to the student's logits, of T² times the KL divergence from the teacher's softened distribution to the student's. Each row is one example.
- `best_student(teacher, candidates, direction)`: the index of the candidate distribution with the smallest KL divergence: from the teacher to the candidate when `direction` is `"forward"`, and from the candidate to the teacher when it is `"reverse"`.
--- starter
import numpy as np


def factorize(W, k):
    return W[:, :k], np.eye(k, W.shape[1])


def rank_for_energy(W, target):
    return min(W.shape)


def whitened_low_rank(W, X, k):
    return factorize(W, k)


def kd_gradient(student_logits, teacher_logits, T):
    return student_logits - teacher_logits


def best_student(teacher, candidates, direction):
    return 0
--- solution
import numpy as np


def factorize(W, k):
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    root = np.sqrt(s[:k])
    return U[:, :k] * root, root[:, None] * Vt[:k]


def rank_for_energy(W, target):
    s = np.linalg.svd(W, compute_uv=False)
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(energy, target - 1e-12) + 1)


def whitened_low_rank(W, X, k):
    L = np.linalg.cholesky(X.T @ X)
    A, B = factorize(W @ L, k)
    return A, np.linalg.solve(L.T, B.T).T


def softmax(z, T):
    z = np.asarray(z, dtype=float) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def kd_gradient(student_logits, teacher_logits, T):
    return T * (softmax(student_logits, T) - softmax(teacher_logits, T))


def kl(p, q):
    return float(np.sum(p * np.log(p / q)))


def best_student(teacher, candidates, direction):
    if direction == "forward":
        scores = [kl(teacher, q) for q in candidates]
    else:
        scores = [kl(q, teacher) for q in candidates]
    return int(np.argmin(scores))
--- tests
import numpy as np

rng = np.random.default_rng(1)

W = rng.normal(size=(20, 12))
A, B = factorize(W, 4)
assert np.shape(A) == (20, 4) and np.shape(B) == (4, 12), f"Shapes should be (20, 4) and (4, 12). Got {np.shape(A)}, {np.shape(B)}"
s = np.linalg.svd(W, compute_uv=False)
err = np.linalg.norm(W - A @ B)
assert abs(err - np.sqrt(np.sum(s[4:] ** 2))) < 1e-9, f"The best rank-4 error is the root of the dropped squared singular values. Got {err:.4f}"
assert np.allclose(np.linalg.norm(A, axis=0), np.linalg.norm(B, axis=1)), "Split each singular value evenly between A and B"

Q1 = np.linalg.qr(rng.normal(size=(8, 5)))[0]
Q2 = np.linalg.qr(rng.normal(size=(6, 5)))[0]
K = Q1 @ np.diag([4.0, 2.0, 1.0, 1.0, 0.5]) @ Q2.T
assert rank_for_energy(K, 0.7) == 1, "The first singular value alone keeps 16/22.25 ≈ 72% of the energy"
assert rank_for_energy(K, 0.9) == 3, f"Two values keep 89.9%, just short of 90%. Got {rank_for_energy(K, 0.9)}"
assert rank_for_energy(K, 0.99) == 5

n_in = 10
basis = np.linalg.qr(rng.normal(size=(n_in, n_in)))[0]
scales = np.array([10, 8, 6, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
X = (rng.normal(size=(500, n_in)) * scales) @ basis.T
W = rng.normal(size=(16, n_in))
A, B = whitened_low_rank(W, X, 3)
A, B = np.asarray(A), np.asarray(B)
assert A.shape == (16, 3) and B.shape == (3, 10)
white = np.linalg.norm(X @ (W - A @ B).T)
P, R = factorize(W, 3)
plain = np.linalg.norm(X @ (W - P @ R).T)
assert white < 0.1 * plain, f"The inputs live mostly in three directions, so a whitened rank-3 fit should be far better on the outputs. Output error {white:.1f} against {plain:.1f} for plain SVD"
for _ in range(30):
    nudged = (A + 1e-3 * rng.normal(size=A.shape)) @ (B + 1e-3 * rng.normal(size=B.shape))
    assert np.linalg.norm(X @ (W - nudged).T) >= white - 1e-9, "No nearby rank-3 matrix should have a lower output error"

z = np.array([[2.0, -1.0, 0.5, -1.5]])
v = np.array([[1.0, 0.0, -0.5, -0.5]])
g = np.asarray(kd_gradient(z, v, 2.0), dtype=float)


def kd_loss(zz, T=2.0):
    def soft(a):
        a = a / T
        e = np.exp(a - a.max())
        return e / e.sum()
    p, q = soft(v[0]), soft(zz)
    return T * T * np.sum(p * np.log(p / q))


h = 1e-6
numeric = np.array([(kd_loss(z[0] + h * e) - kd_loss(z[0] - h * e)) / (2 * h) for e in np.eye(4)])
assert np.allclose(g[0], numeric, atol=1e-6), f"Check against finite differences: expected {numeric.round(4)}, got {g[0].round(4)}"
assert np.allclose(kd_gradient(v, v, 3.0), 0), "When the student matches the teacher the gradient is zero"
z0, v0 = z - z.mean(), v - v.mean()
assert np.allclose(kd_gradient(z0, v0, 1e4), (z0 - v0) / 4, atol=1e-4), "At high temperature the gradient approaches (z − v) / N: logit matching"

teacher = np.array([0.45, 0.05, 0.0001, 0.05, 0.45])
teacher = teacher / teacher.sum()
broad = np.full(5, 0.2)
one_mode = np.array([0.9, 0.05, 0.03, 0.01, 0.01])
assert best_student(teacher, [broad, one_mode], "forward") == 0, "Forward KL covers both of the teacher's modes, so it prefers the broad student"
assert best_student(teacher, [broad, one_mode], "reverse") == 1, "Reverse KL is mode-seeking, so it prefers the student that commits to one mode"
two = np.asarray(kd_gradient([[2.0, 0.0, 0.0], [0.0, 0.0, 4.0]], [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]], 2.0))
assert np.allclose(two, [[0.485567, -0.242784, -0.242784], [-0.210869, -0.93922, 1.150089]], atol=1e-6), f"Each row is its own example, with its own softmax. Got {two.round(4)}"
draws = np.random.default_rng(7)
for _ in range(20):
    t, options = draws.dirichlet(np.ones(4)), draws.dirichlet(np.ones(4), size=6)
    forward = [sum(t[i] * np.log(t[i] / c[i]) for i in range(4)) for c in options]
    reverse = [sum(c[i] * np.log(c[i] / t[i]) for i in range(4)) for c in options]
    assert best_student(t, list(options), "forward") == int(np.argmin(forward)), "Forward: the candidate with the smallest Σ teacher × log(teacher / candidate)"
    assert best_student(t, list(options), "reverse") == int(np.argmin(reverse)), "Reverse: the candidate with the smallest Σ candidate × log(candidate / teacher)"
--- hint
`np.linalg.svd(W, full_matrices=False)` returns `U`, the singular values and `Vt`. Scale the first `k` columns of `U` and rows of `Vt` by the square roots of the singular values. For the whitened version, factorise `W @ L`, where `L = np.linalg.cholesky(X.T @ X)`, then multiply `B` by the inverse of `L` on the right (solve with `L.T` rather than inverting). The distillation gradient is `T * (q − p)` with both distributions softened by `T`.
:::

:::quiz
Q: A $4096 \times 4096$ layer is factorised at rank 512. What percentage of the original parameters does it keep?
= 25 ~ 0.5
E: 512 × (4096 + 4096) = 4.2 million, against 16.8 million: a quarter.

Q: Below what rank does factorising a $1024 \times 4096$ matrix save parameters? Give the nearest whole number.
= 819 ~ 1
E: The break-even rank is mn / (m + n) = 4,194,304 / 5,120 ≈ 819.

Q: A matrix has singular values 5, 3, 2 and 1. What share of the energy does its best rank-2 approximation keep, as a percentage?
= 87.2 ~ 0.3
E: (25 + 9) / (25 + 9 + 4 + 1) = 34 / 39 ≈ 87.2%.

Q: Why does whitening with the input covariance give a better low-rank layer than plain SVD?
+ It spends the rank on the directions that real inputs use
- It makes the singular values decay faster in every case, so that fewer of them are needed
- It removes the need for calibration data
- It produces a sparse matrix as well as a low-rank one
E: Plain SVD treats every input direction as equally important. Real activations aren't uniform, so the output error is what to minimise.

Q: Why is the distillation loss multiplied by $T^2$?
+ Otherwise raising T would shrink the gradient
- It converts the KL divergence into a cross-entropy
- It makes the soft targets sum to one for every temperature
- It is needed only when T is below 1
E: With the factor, the gradient is T(q − p), and q − p shrinks like 1/T at high temperature, so the two cancel. Without it, the gradient would shrink like 1/T², and raising T would quietly lower the learning rate.

Q: A teacher's next-token distribution has two clear modes, and the student is too small to represent both. Which objective tends to make it commit to one?
- Forward KL, from teacher to student
+ Reverse KL, from student to teacher
- Either: they always have the same minimum
- Neither: only cross-entropy on hard labels can
E: Reverse KL punishes the student for putting probability where the teacher puts little, so it is mode-seeking. Forward KL is mode-covering and spreads probability over both modes.

Q: Distilling into a very small student from your largest model gives worse results than from a medium-sized one. What is a standard fix?
+ Distil into a medium-sized model, and then from it
- Raise the temperature, step by step, until the problem disappears
- Train the student on hard labels only, without any teacher
- Use a larger learning rate for the student's first epochs
E: The model in between is called a teacher assistant. A large capacity gap means the student can't follow the teacher. A teacher of intermediate size bridges it.
:::
