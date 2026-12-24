---
id: pruning-sparsity
title: Pruning and Sparsity
summary: Removing most of a trained network's weights while keeping its accuracy. Which weights to remove, from magnitude to second-order and activation-aware scores; unstructured, 2:4 and structured sparsity; pruning schedules; the lottery ticket hypothesis; pruning large language models; and when sparsity really saves time and memory.
minutes: 28
xp: 120
tags: pruning, sparsity, compression, efficiency, lottery-ticket
added: 0.5.0
---

Trained networks are full of weights they barely use. Remove the right half, often far more, and accuracy hardly moves, especially if the network gets to retrain a little afterwards. Pruning is one of the oldest ideas in model compression: fewer weights to store, fewer bytes to move through memory, and sometimes less arithmetic. The catch is the word "sometimes". Whether a pruned model actually runs faster depends on which weights you remove and on the hardware that runs it. This lesson covers both halves: choosing what to remove, and making the removal pay off.

Two words first. **Sparsity** is the share of weights that are zero; **density** is the share kept. A model at 90% sparsity keeps one weight in ten.

## Why networks can lose most of their weights

Large networks are easier to *train* than small ones: with many more parameters than they strictly need, there are many good solutions and gradient descent finds one easily. Once trained, though, a much smaller set of weights does most of the work. Many of the rest are small, and a weight multiplies one input, so a small weight changes its neuron's input only a little. Remove it and the output barely moves. Remove many and the errors add up, but retraining lets the surviving weights shift to make up the difference.

Han and colleagues showed how far this goes in 2015: by repeatedly pruning the smallest weights and retraining, they cut the parameters of AlexNet by 9× and of VGG-16 by 13× with no loss of accuracy.

## Scoring weights

Every pruning method needs three things: a **score** for each weight (or group of weights), a rule for **how many** to remove and from where, and a plan for **retraining** afterwards. Start with the score.

**Magnitude.** Score each weight by its absolute value, $|w|$, and remove the smallest. It is cheap and needs no data, and careful comparisons at scale have found it hard to beat with fancier criteria (Gale and colleagues, 2019). It is the baseline every other method has to justify itself against.

**Second order.** Magnitude ignores how sensitive the loss is to each weight. A better score estimates how much the loss rises when the weight is removed. Expand the loss to second order around the trained weights. At a minimum the gradient is close to zero, so for a small change $\delta w$ the loss rises by about:

$$\delta L \approx \tfrac{1}{2}\, \delta w^\top H\, \delta w$$

where $H$ is the Hessian, the matrix of second derivatives. Setting only weight $i$ to zero means $\delta w = -w_i e_i$, and keeping just the diagonal of the Hessian gives the score of Optimal Brain Damage (LeCun, Denker and Solla, 1989):

$$s_i = \tfrac{1}{2} H_{ii}\, w_i^2$$

A small weight in a direction where the loss curves sharply can matter more than a large weight in a flat direction.

**Optimal Brain Surgeon** (Hassibi and Stork, 1993) goes further. When weight $i$ goes, it lets all the other weights move to compensate. Minimise $\tfrac{1}{2}\delta w^\top H \delta w$ subject to $e_i^\top \delta w = -w_i$, with a Lagrange multiplier $\lambda$. Setting the gradient to zero gives $H\delta w = -\lambda e_i$, so $\delta w = -\lambda H^{-1} e_i$. The constraint then fixes $\lambda = w_i / [H^{-1}]_{ii}$. The best compensating update is:

$$\delta w = -\frac{w_i}{[H^{-1}]_{ii}}\, H^{-1} e_i$$

and the loss it costs is:

$$\delta L_i = \frac{w_i^2}{2\,[H^{-1}]_{ii}}$$

So you remove the weight with the smallest $\delta L_i$, apply the update, and repeat. The cost is the inverse Hessian: for a network with $n$ weights it is an $n \times n$ matrix, hopeless for millions of weights. That kept these methods on small networks for decades. They came back when applied one layer at a time, where the Hessian is small, as you'll see below for large language models.

**First order.** During training the gradient isn't zero, and the first-order term dominates: removing weight $i$ changes the loss by about $-g_i w_i$. Its size $|g_i w_i|$, averaged over a few batches, is a cheap sensitivity score. It is often used to rank whole neurons and channels (summing over their weights), and SNIP (Lee and colleagues, 2019) uses it to prune at initialisation.

**Activation-aware.** In a layer that computes $y = Wx$, removing $W_{ij}$ changes output $i$ by $W_{ij} x_j$. What matters is the weight *times the size of its input*. Large language models make this distinction important: a few input features carry activations far larger than the rest, so a small weight on one of them does a lot of work, while magnitude pruning would happily remove it. Wanda (Sun and colleagues, 2023) scores each weight by its magnitude times the norm of its input feature over a small calibration set $X$, and compares scores within each output row:

$$S_{ij} = |W_{ij}| \cdot \lVert X_j \rVert_2$$

No retraining and no Hessian, yet at 50% sparsity it prunes LLMs about as well as much more expensive methods.

## Which shapes of zeros

The second choice is the **granularity**: which groups of weights are removed together.

| Granularity | What is removed | Accuracy at a given sparsity | Speed-up on a GPU |
|---|---|---|---|
| Unstructured | any single weight | best | little or none, except at extreme sparsity |
| Semi-structured (2:4) | 2 of every 4 consecutive weights | close to unstructured at 50% | up to 2× on the matrix multiply, with hardware support |
| Structured | whole neurons, channels, heads or layers | worst | real on any hardware: the matrices are smaller |

**Unstructured** pruning can choose any weight, so it loses the least accuracy for a given number removed. But it leaves zeros scattered at random through the matrix, and a dense kernel multiplies them anyway.

**2:4 sparsity** is the compromise NVIDIA built into its tensor cores, starting with the Ampere generation. In every group of four consecutive weights along the input dimension, at most two are non-zero. The matrix is stored compressed: the two values, plus a 2-bit index for each, saying where in its group it sat. The tensor core uses the indices to pick out the matching two activations and skips the rest, doing half the multiplications. The usual recipe is to train densely, prune each group of four to its two largest weights, and then retrain with the mask fixed. That recovers the dense accuracy for a wide range of vision and language models (Mishra and colleagues, 2021). The same idea generalises to N:M patterns, such as 4:8.

**Structured** pruning removes a whole neuron, a convolution channel, an attention head or even a layer. Removing a hidden neuron deletes a row of the matrix before it and a column of the matrix after it, and what remains is an ordinary, smaller dense network. Every device runs it faster, with no special support. The price is accuracy: a neuron goes as a whole, important weights and all, so structured pruning usually needs more retraining. Groups are scored by the norm of their weights (Li and colleagues, 2017), by the batch-norm scale factor of each channel (network slimming, Liu and colleagues, 2017), or by summed first-order scores. Many attention heads turn out to be removable after training with little effect (Michel and colleagues, 2019).

The lab below prunes a small network all three ways. Watch the accuracy curve, the weights that go, and the stat that matters for deployment: the real speed-up.

:::widget pruning
:::

## How many, and from where

A single **global** threshold, the same cut-off for every layer, lets the network decide how sparse each layer becomes, and it usually beats removing the same share from every layer. Large, redundant layers give up most of their weights while small, sensitive ones keep theirs. But at high sparsity a global threshold can empty a layer completely, cutting the network in two. This is called **layer collapse**. The usual safeguards are to leave the first and last layers dense (they are small and sensitive anyway), to cap the sparsity of any one layer, or to set per-layer rates from a sensitivity scan: prune one layer at a time and watch the validation accuracy.

The lab shows a milder version of collapse: as magnitude pruning goes past about 90%, neurons lose all their inputs or all their outputs and drop out of the network entirely.

## When to prune

**One-shot.** Train, prune once, fine-tune briefly. This is simple and works well at moderate sparsity.

**Iterative.** Prune a little, retrain, repeat. This reaches much higher sparsity for the same accuracy, at the cost of several rounds of training.

**Gradual, during training.** Zhu and Gupta (2017) raise the target sparsity smoothly from $s_i$ to $s_f$ while the model trains, pruning by magnitude every $\Delta t$ steps for $n$ steps, starting at step $t_0$:

$$s_t = s_f + (s_i - s_f)\left(1 - \frac{t - t_0}{n\,\Delta t}\right)^3$$

The cubic prunes quickly at first, while redundant weights are plentiful, and slowly at the end, giving the network time to adapt to each cut.

**Sparse from the start.** Dynamic sparse training keeps a fixed budget of weights for the whole run. Every so often it drops the smallest weights and grows the same number of new connections: at random in SET (Mocanu and colleagues, 2018), or where the gradient of the missing weights is largest in RigL (Evci and colleagues, 2020). In principle training then costs only as much as the sparse model, though hardware support again limits how much of that turns into wall-clock time.

**At initialisation.** Methods such as SNIP, GraSP and SynFlow prune before training starts, which would make training cheap. Careful tests found that their masks did no better when shuffled at random within each layer (Frankle and colleagues, 2021). So what these methods really choose is how sparse each layer should be, not which weights to keep.

A fair comparison needs care. When you compare a pruned and fine-tuned model with the dense one, give the dense model the same extra training; otherwise part of the "recovery" is simply more training. Turn on fine-tuning in the lab with the spiral task: the curve can rise *above* the dense line at low sparsity for exactly that reason.

## The lottery ticket hypothesis

If a pruned network can match the dense one, why not train the small network from the start and skip the big one? When people tried, re-initialising a pruned architecture and training it from scratch usually did worse. Frankle and Carbin (2019) found out why, at least for small networks.

They trained a network, pruned the smallest weights, and then **reset the surviving weights to their original initial values** before retraining. Repeating this a few times found subnetworks with 10–20% of the weights that trained to the same accuracy as the full network, often in fewer steps. Give the same subnetwork fresh random initial values and it does much worse. So the initial values matter, not just the wiring. Their picture is that the dense network holds many lottery tickets, and training finds the ones that won.

For larger networks, rewinding all the way to the start stops working. Rewinding instead to the weights from early in training, a few percent of the way in, works again (Frankle and colleagues, 2020). That turns out to be roughly the point from which training is stable to the noise of SGD: two copies trained on from there with different data orders end up in the same basin of the loss, connected by a straight path along which the loss stays low.

The hypothesis is a finding about how networks train, not a shortcut. Finding a winning ticket costs several full training runs.

## Pruning large language models

Retraining a large language model after pruning is expensive, so LLM pruning is mostly one-shot, layer by layer, using a few hundred calibration examples. For each layer the goal is to keep its outputs on the calibration inputs $X$ as close as possible to the original's:

$$\min_{\hat W}\ \lVert WX - \hat W X \rVert_2^2$$

where $\hat W$ must follow the sparsity mask. Each row of $\hat W$ gives a separate quadratic problem, and every row shares the same Hessian, $H = 2XX^\top$. That Hessian is only as large as the layer's input width, so Optimal Brain Surgeon becomes affordable. **SparseGPT** (Frantar and Alistarh, 2023) works through the columns: it prunes, updates the remaining weights in each row to compensate, and moves on. It pruned models with 175 billion parameters to 50–60% sparsity in a few hours on a single GPU, with little loss in perplexity. **Wanda** gets most of the way with its score alone. For both methods, 2:4 costs more accuracy than 50% unstructured sparsity, because the pattern never lets two weights from the same group of four go, even when both are small.

**Structured** pruning of LLMs removes whole layers, attention heads or MLP width. Deeper layers are often surprisingly redundant: removing a large share of them costs little on many question-answering benchmarks, after a short fine-tune to heal the model (Gromov and colleagues, 2024). The strongest recipes pair structured pruning with distillation from the original model. NVIDIA's Minitron models were made by pruning a larger model's width and depth, then retraining on a small fraction of the original tokens with the large model as the teacher (Muralidharan and colleagues, 2024). The next lesson covers distillation.

There is also sparsity that changes with every input. In models with ReLU MLPs, such as OPT, most hidden units are zero for any given token. Deja Vu (Liu and colleagues, 2023) predicts which neurons and heads a token will need and skips the rest. That helps exactly where LLM inference is slowest, in memory-bound decoding, where every weight skipped is a weight not read.

## When sparsity saves time

Dense matrix multiplication on a GPU is about as optimised as software gets. A sparse kernel has to read indices as well as values, access memory irregularly, and balance uneven work across threads. So general unstructured sparse kernels on GPUs usually beat dense ones only at very high sparsity, often quoted as 90% or more; the exact crossover depends on the shapes and the library. On CPUs the picture is better, and some CPU inference engines get real speed-ups from unstructured sparsity, especially combined with quantisation.

Memory is a different story. Batch-1 decoding is memory-bound, so its time is the time to read the weights. Storing fewer bytes is a direct speed-up, as long as the kernel can decompress on the fly. But indices cost bytes too. For a matrix with $N$ entries, density $d$, and fp16 values:

| Format | Bytes | Saves memory when |
|---|---|---|
| Dense | $2N$ | — |
| Values with a 16-bit index each | $4dN$ | fewer than half are kept |
| Bitmask (1 bit per entry) plus values | $N/8 + 2dN$ | fewer than 94% are kept |
| 2:4 | $N + N/8$ | always: 56% of dense |

Structured pruning needs no special format at all. The smaller matrices are dense, so they save memory, bandwidth and arithmetic on any hardware. That is why pruning on GPUs, in practice, is mostly structured (usually followed by distillation) or 2:4, while unstructured sparsity mostly pays off in storage and on CPUs.

:::exercise
id: pruning-toolkit
title: A pruning toolkit
--- prompt
Implement the core of a pruning toolkit in NumPy. A mask has the same shape as its weights, with 1 (or `True`) for kept and 0 (or `False`) for removed.

- `magnitude_masks(weights, sparsity)`: global magnitude pruning over a list of weight matrices. Remove exactly `round(sparsity × total)` weights with the smallest absolute values, using one threshold across all the matrices, and return one mask per matrix.
- `n_m_mask(W, n, m)`: for a matrix of shape outputs × inputs, keep the `n` largest-magnitude weights in each group of `m` consecutive inputs in every row. You may assume the number of inputs is a multiple of `m`.
- `wanda_mask(W, X, sparsity)`: score each weight by `|W[i, j]|` times the norm of column `j` of the calibration inputs `X` (samples × inputs). In each output row, remove the `round(sparsity × inputs)` lowest-scoring weights.
- `obs_prune(w, H_inv)`: Optimal Brain Surgeon for one weight of the vector `w`, given the inverse Hessian. Choose the weight whose removal costs least, apply the compensating update to all the weights, and return `(i, new_w, cost)`, where `i` is the weight removed (so `new_w[i]` is zero) and `cost` is the predicted rise in the loss.
- `gradual_sparsity(t, s_i, s_f, t0, n, dt)`: the cubic schedule from the lesson. Return `s_i` before `t0` and `s_f` after `t0 + n × dt`.
--- starter
import numpy as np


def magnitude_masks(weights, sparsity):
    # A separate threshold per matrix is not the same as one global threshold.
    return [np.abs(W) >= np.quantile(np.abs(W), sparsity) for W in weights]


def n_m_mask(W, n=2, m=4):
    return np.ones_like(W, dtype=bool)


def wanda_mask(W, X, sparsity):
    return magnitude_masks([W], sparsity)[0]


def obs_prune(w, H_inv):
    i = int(np.argmin(np.abs(w)))
    new_w = w.copy()
    new_w[i] = 0.0
    return i, new_w, 0.0


def gradual_sparsity(t, s_i, s_f, t0, n, dt):
    return s_f
--- solution
import numpy as np


def magnitude_masks(weights, sparsity):
    flat = np.concatenate([np.abs(W).ravel() for W in weights])
    k = int(round(sparsity * flat.size))
    keep = np.ones(flat.size, dtype=bool)
    keep[np.argsort(flat, kind="stable")[:k]] = False
    masks, start = [], 0
    for W in weights:
        masks.append(keep[start:start + W.size].reshape(W.shape))
        start += W.size
    return masks


def n_m_mask(W, n=2, m=4):
    rows, cols = W.shape
    groups = np.abs(W).reshape(rows, cols // m, m)
    largest = np.argsort(groups, axis=-1)[..., m - n:]
    mask = np.zeros(groups.shape, dtype=bool)
    np.put_along_axis(mask, largest, True, axis=-1)
    return mask.reshape(rows, cols)


def wanda_mask(W, X, sparsity):
    score = np.abs(W) * np.linalg.norm(X, axis=0)
    k = int(round(sparsity * W.shape[1]))
    mask = np.ones(W.shape, dtype=bool)
    lowest = np.argsort(score, axis=1, kind="stable")[:, :k]
    np.put_along_axis(mask, lowest, False, axis=1)
    return mask


def obs_prune(w, H_inv):
    d = np.diag(H_inv)
    costs = w ** 2 / (2 * d)
    i = int(np.argmin(costs))
    new_w = w - (w[i] / d[i]) * H_inv[:, i]
    new_w[i] = 0.0
    return i, new_w, float(costs[i])


def gradual_sparsity(t, s_i, s_f, t0, n, dt):
    progress = min(max((t - t0) / (n * dt), 0.0), 1.0)
    return s_f + (s_i - s_f) * (1 - progress) ** 3
--- tests
import numpy as np

rng = np.random.default_rng(0)

A = rng.normal(0, 1.0, (8, 8))
A += np.sign(A) * 0.1  # every |a| is above 0.1
B = rng.normal(0, 0.01, (4, 4))
mA, mB = magnitude_masks([A, B], 0.2)
assert np.shape(mA) == A.shape and np.shape(mB) == B.shape, "Return one mask per matrix, with the same shape"
mA, mB = np.asarray(mA).astype(bool), np.asarray(mB).astype(bool)
removed = int((~mA).sum() + (~mB).sum())
assert removed == 16, f"Remove round(0.2 × 80) = 16 weights in total. Got {removed}"
assert not mB.any(), "With one global threshold, the 16 tiny weights in the second matrix go first"
(m1,) = magnitude_masks([A], 0.5)
m1 = np.asarray(m1).astype(bool)
assert (~m1).sum() == 32 and np.abs(A)[~m1].max() <= np.abs(A)[m1].min(), "Remove the smallest magnitudes"

W = np.array([[0.1, -0.5, 0.3, 0.05, 1.0, 2.0, -3.0, 0.5]])
got = np.asarray(n_m_mask(W, 2, 4)).astype(int)
assert got.tolist() == [[0, 1, 1, 0, 0, 1, 1, 0]], f"Keep the 2 largest magnitudes in each group of 4. Got {got.tolist()}"
M = rng.normal(size=(16, 32))
assert (np.asarray(n_m_mask(M, 2, 4)).astype(bool).reshape(16, 8, 4).sum(-1) == 2).all(), "Exactly 2 kept in every group of 4"
assert (np.asarray(n_m_mask(M, 1, 8)).astype(bool).reshape(16, 4, 8).sum(-1) == 1).all(), "Exactly 1 kept in every group of 8"

W = np.array([[1.0, 0.5, 0.2, 3.0], [0.3, 0.3, 0.3, 0.3]])
X = np.array([[0.1, 10.0, 1.0, 0.1], [0.1, 10.0, 1.0, 0.1]])
got = np.asarray(wanda_mask(W, X, 0.5)).astype(int)
assert got.tolist() == [[0, 1, 0, 1], [0, 1, 1, 0]], f"Input 1 is 100 times larger than inputs 0 and 3, so its weights matter more than their size suggests. Got {got.tolist()}"
big = np.asarray(wanda_mask(rng.normal(size=(6, 10)), rng.normal(size=(20, 10)), 0.3)).astype(bool)
assert (big.sum(axis=1) == 7).all(), "Remove round(0.3 × 10) = 3 weights from every row"

H = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]])
w = np.array([0.35, -0.4, 0.45])


def best_removal(j):
    # Remove weight j and let the others move to minimise the quadratic, by solving for them directly.
    rest = [k for k in range(len(w)) if k != j]
    delta = np.zeros_like(w)
    delta[j] = -w[j]
    delta[rest] = np.linalg.solve(H[np.ix_(rest, rest)], -H[rest, j] * delta[j])
    return 0.5 * delta @ H @ delta, delta


i, new_w, cost = obs_prune(w, np.linalg.inv(H))
new_w = np.asarray(new_w, dtype=float)
costs = [best_removal(j)[0] for j in range(3)]
assert i == 2, f"Removing weight 2 costs least once the others compensate, even though it is the largest. Got {i}"
assert abs(new_w[i]) < 1e-12, "The removed weight must end up at zero"
assert np.allclose(new_w - w, best_removal(i)[1]), "Apply the compensating update to every weight"
assert abs(cost - min(costs)) < 1e-9, f"The cost should be the rise in ½ δwᵀHδw, {min(costs):.4f}. Got {cost}"

assert gradual_sparsity(0, 0.0, 0.9, 100, 10, 50) == 0.0, "Nothing is pruned before t0"
assert abs(gradual_sparsity(1000, 0.0, 0.9, 100, 10, 50) - 0.9) < 1e-12, "After the last pruning step, hold s_f"
mid = gradual_sparsity(350, 0.0, 0.9, 100, 10, 50)
assert abs(mid - 0.9 * (1 - 0.5 ** 3)) < 1e-12, f"Halfway through the schedule you are 1 − (1/2)³ = 87.5% of the way to s_f. Got {mid}"
early = gradual_sparsity(150, 0.0, 0.9, 100, 10, 50) - gradual_sparsity(100, 0.0, 0.9, 100, 10, 50)
late = gradual_sparsity(600, 0.0, 0.9, 100, 10, 50) - gradual_sparsity(550, 0.0, 0.9, 100, 10, 50)
assert early > late > 0, "Prune quickly at first and slowly at the end"
(twelve,) = magnitude_masks([np.arange(1.0, 13.0).reshape(3, 4)], 0.3)
assert np.asarray(twelve).astype(int).tolist() == [[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]], "0.3 × 12 = 3.6 rounds to 4 weights"
got = np.asarray(wanda_mask(np.array([[-6.0, 1.0, 2.0, -0.5, 4.0, 5.0]]), np.ones((3, 6)), 0.3)).astype(int)
assert got.tolist() == [[1, 0, 1, 0, 1, 1]], f"Score by magnitude, so -6 is the most important weight here, and remove round(0.3 × 6) = 2. Got {got.tolist()}"
--- hint
For the global threshold, put every `|w|` into one flat array and sort it once with `np.argsort`. For N:M, reshape each row into groups of `m` and sort along the last axis; `np.put_along_axis` writes the kept positions back. For Optimal Brain Surgeon, removing weight `i` costs `w[i]² / (2 H_inv[i, i])`, and the update is `-(w[i] / H_inv[i, i])` times column `i` of `H_inv`.
:::

:::quiz
Q: You prune 80% of a model's weights by magnitude, unstructured, and the accuracy holds. On a GPU that runs dense kernels, how much faster is inference?
+ About the same: the zeros are still multiplied
- About 5× faster
- About 1.25× faster
- Exactly 2× faster, the tensor-core limit
E: A dense kernel doesn't know which weights are zero. For a speed-up you need sparse kernels and very high sparsity, a pattern the hardware supports such as 2:4, or structured pruning.

Q: Which pattern of zeros can the sparse tensor cores in NVIDIA's Ampere and later GPUs skip?
+ At most 2 non-zeros in every group of 4 consecutive weights
- Any 50% of the weights, as long as the positions of the zeros are listed in an index
- Only entire rows of zeros
- Square 4 × 4 blocks of zeros
E: The 2:4 pattern lets the hardware store two values and two 2-bit indices per group, and do half the multiplications.

Q: A 2:4-sparse matrix stores fp16 values plus a 2-bit index for each kept value. What percentage of the dense fp16 storage does it use?
= 56.25 ~ 0.5
E: Each group of four values (64 bits) becomes two values (32 bits) and two indices (4 bits): 36 of 64 bits.

Q: Optimal Brain Damage scores weight $i$ by $\tfrac{1}{2} H_{ii} w_i^2$. Weight a has $w = 0.1$ and $H_{ii} = 400$; weight b has $w = 1$ and $H_{ii} = 2$. Which should go first?
- a, because it is smaller
+ b, because removing it raises the loss less
- They cost the same
- Neither: Optimal Brain Damage only prunes neurons
E: Removing a costs ½ × 400 × 0.01 = 2; removing b costs ½ × 2 × 1 = 1. Magnitude picks a, but the curvature says b.

Q: In the lottery ticket experiments, what happens when a winning subnetwork is given fresh random initial values and trained?
+ It reaches lower accuracy than with its original initial values
- It matches the dense network's accuracy
- It trains faster than the original ticket
- It can't be trained at all
E: The mask alone isn't enough. The surviving weights' original starting values matter, which is why the method rewinds to them.

Q: Why does Wanda multiply each weight's magnitude by the norm of its input feature?
+ A weight's effect depends on the size of its input
- To give every weight unit length before they're compared
- Because the Hessian of a large language model is diagonal
- To make the score independent of the data
E: Some of an LLM's input features are much larger than others. A small weight on a huge input feature can matter more than a large weight on a tiny one. Magnitude alone can't see that.

Q: A sparse format stores each kept fp16 value with a 16-bit index. Above what percentage of weights kept does it use more memory than the dense fp16 matrix?
= 50 ~ 0.5
E: Each kept weight costs 4 bytes against 2 for every dense weight, so the format breaks even when half are kept.

Q: You remove 25% of the neurons from both hidden layers of an MLP whose hidden layers are equally wide. By about how much does the matrix between those two layers shrink?
- 25%
+ 44%
- 50%
- 75%
E: The matrix loses rows and columns: 0.75 × 0.75 = 0.5625 of its original size, so about 44% fewer multiply–adds.
:::
