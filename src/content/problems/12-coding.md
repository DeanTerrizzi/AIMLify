---
topic: coding
---

:::problem
id: code-stable-softmax
title: A Numerically Stable Softmax
difficulty: 1
tags: python, numpy, softmax, numerical stability
--- prompt
Implement `softmax(z, temperature=1.0)` for a 2-D NumPy array, applying the softmax to each row after dividing by the temperature. It must not overflow for logits as large as 1000.
--- starter
import numpy as np

def softmax(z, temperature=1.0):
    e = np.exp(np.asarray(z, dtype=float))
    return e / e.sum()
--- reference
import numpy as np

def softmax(z, temperature=1.0):
    z = np.asarray(z, dtype=float) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
--- tests
import numpy as np
p = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
assert p.shape == (2, 3) and np.allclose(p.sum(axis=1), 1), "Each row should sum to 1"
assert np.allclose(p[1], 1 / 3), "Equal logits give a uniform distribution"
big = softmax(np.array([[1000.0, 1001.0]]))
assert np.all(np.isfinite(big)) and np.allclose(big, [[1 / (1 + np.e), np.e / (1 + np.e)]]), "Subtract the row maximum so large logits don't overflow"
cold = softmax(np.array([[1.0, 2.0]]), temperature=0.1)
assert cold[0, 1] > 0.9999, "Low temperature should sharpen the distribution"
--- hint
Subtracting each row's maximum doesn't change the softmax but keeps every exponent at most 0. Use `axis=1, keepdims=True`.
--- solution
Divide by the temperature, subtract the row maximum (softmax is invariant to adding a constant to every logit), exponentiate and normalise each row. The shift guarantees no exponent exceeds $e^0$, so nothing overflows.
:::

:::problem
id: code-cross-entropy
title: Cross-Entropy from Logits
difficulty: 2
tags: python, numpy, loss functions
--- prompt
Implement `cross_entropy(logits, targets)`: the mean negative log-likelihood of integer class `targets` (shape `(N,)`) under the softmax of `logits` (shape `(N, K)`). Use the log-sum-exp trick so it works for huge logits.
--- starter
import numpy as np

def cross_entropy(logits, targets):
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(targets)), targets])))
--- reference
import numpy as np

def cross_entropy(logits, targets):
    z = np.asarray(logits, dtype=float)
    m = z.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(z - m).sum(axis=1))
    return float(np.mean(lse - z[np.arange(len(targets)), targets]))
--- tests
import numpy as np
assert abs(cross_entropy(np.zeros((4, 10)), np.array([0, 3, 5, 9])) - np.log(10)) < 1e-9, "Uniform logits over 10 classes give ln 10"
L = np.array([[2.0, 0.5, -1.0], [0.1, 0.2, 3.0]])
t = np.array([0, 2])
p = np.exp(L) / np.exp(L).sum(1, keepdims=True)
assert abs(cross_entropy(L, t) - np.mean(-np.log(p[[0, 1], t]))) < 1e-9, "Check against the direct formula"
huge = cross_entropy(np.array([[1000.0, 0.0], [0.0, 1000.0]]), np.array([1, 1]))
assert np.isfinite(huge) and abs(huge - 500.0) < 1e-6, "With log-sum-exp, a confident wrong answer costs 1000 nats and a right one 0"
three = cross_entropy(np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]]), np.array([0, 1, 1]))
assert abs(three - (2 * np.log(2) + np.log(1 + np.exp(10))) / 3) < 1e-9, "Average over the examples: ln 2, ln 2 and ln(1 + e^10)"
--- hint
$-\log p_y = \log\sum_k e^{z_k} - z_y$, and $\log\sum_k e^{z_k} = m + \log\sum_k e^{z_k - m}$ for $m = \max_k z_k$.
--- solution
Compute the log-sum-exp stably by factoring out the row maximum, then subtract the target logit. Never exponentiate raw logits and take a log afterwards: that overflows for large logits and produces $\log 0$ for confident mistakes.
:::

:::problem
id: code-macro-f1
title: Confusion Matrix and Macro-F1
difficulty: 2
tags: python, numpy, metrics
--- prompt
Implement `confusion_matrix(y_true, y_pred, n_classes)`, returning a matrix `C` where `C[i, j]` counts examples of true class `i` predicted as class `j`, and `macro_f1(y_true, y_pred, n_classes)`, the unweighted mean of the per-class F1 scores. A class with no true and no predicted examples has F1 0; avoid division-by-zero warnings.
--- starter
import numpy as np

def confusion_matrix(y_true, y_pred, n_classes):
    return np.zeros((n_classes, n_classes), dtype=int)

def macro_f1(y_true, y_pred, n_classes):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
--- reference
import numpy as np

def confusion_matrix(y_true, y_pred, n_classes):
    C = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(C, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return C

def macro_f1(y_true, y_pred, n_classes):
    C = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(C).astype(float)
    denom = C.sum(axis=0) + C.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom > 0)
    return float(f1.mean())
--- tests
import numpy as np
yt = [0, 0, 1, 1, 2, 2, 2]
yp = [0, 1, 1, 1, 2, 0, 2]
C = confusion_matrix(yt, yp, 3)
assert C.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 2]], "Rows are true classes, columns are predictions"
f = [2 * 1 / (2 + 1 + 1), 2 * 2 / (4 + 1), 2 * 2 / (4 + 1)]
assert abs(macro_f1(yt, yp, 3) - np.mean(f)) < 1e-12, "Average the per-class F1 scores equally"
assert abs(macro_f1([0, 0, 0, 1], [0, 0, 0, 0], 2) - (2 * 3 / (6 + 1)) / 2) < 1e-12, "A class that is never predicted scores F1 0, dragging macro-F1 down"
with np.errstate(all="raise"):
    assert abs(macro_f1([0, 0, 1], [0, 1, 1], 3) - 4 / 9) < 1e-12, "Class 2 never appears, so it scores 0 without dividing by zero: (2/3 + 2/3 + 0) / 3"
--- hint
Per class, $F_1 = \frac{2TP}{2TP + FP + FN}$, and $2TP + FP + FN$ equals the column sum plus the row sum of the confusion matrix. `np.add.at` counts pairs without a Python loop.
--- solution
Count with `np.add.at(C, (y_true, y_pred), 1)`. Each class's F1 is $2C_{ii}$ divided by its row sum plus column sum. Macro-F1 averages classes equally, so rare classes matter as much as common ones, unlike accuracy or micro-F1.
:::

:::problem
id: code-warmup-cosine
title: Warmup plus Cosine Decay
difficulty: 2
tags: python, learning rate schedules, training
--- prompt
Implement `lr_at(step, max_lr, warmup, total, min_lr=0.0)`: linear warmup from 0 at step 0 to `max_lr` at step `warmup`; then cosine decay from `max_lr` to `min_lr` at step `total`, using $\text{min} + \tfrac12(\text{max} - \text{min})(1 + \cos(\pi \cdot \text{progress}))$ with progress $= (\text{step} - \text{warmup})/(\text{total} - \text{warmup})$; and `min_lr` for any step after `total`.
--- starter
import math

def lr_at(step, max_lr, warmup, total, min_lr=0.0):
    return max_lr
--- reference
import math

def lr_at(step, max_lr, warmup, total, min_lr=0.0):
    if step < warmup:
        return max_lr * step / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
--- tests
import math
assert lr_at(0, 3e-4, 100, 1000) == 0.0, "Warmup starts at 0"
assert abs(lr_at(50, 3e-4, 100, 1000) - 1.5e-4) < 1e-15, "Halfway through warmup gives half the peak"
assert abs(lr_at(100, 3e-4, 100, 1000) - 3e-4) < 1e-15, "Warmup ends at the peak"
assert abs(lr_at(550, 3e-4, 100, 1000, 3e-5) - (3e-4 + 3e-5) / 2) < 1e-12, "Halfway through the decay is midway between max and min"
assert lr_at(1000, 3e-4, 100, 1000, 3e-5) == 3e-5 and lr_at(5000, 3e-4, 100, 1000, 3e-5) == 3e-5, "After the schedule, stay at min_lr"
vals = [lr_at(s, 1.0, 10, 100) for s in range(10, 101)]
assert all(a >= b for a, b in zip(vals, vals[1:])), "The rate should only fall after warmup"
--- hint
Handle three regions with `if` statements: warmup, decay and after the end.
--- solution
Warmup avoids huge, destabilising updates while Adam's statistics and the weights settle; cosine decay lowers the rate smoothly so training can settle into a good minimum. This warmup-then-cosine shape is the default schedule for most transformer training.
:::

:::problem
id: code-pad-mask
title: Pad a Batch and Build the Mask
difficulty: 1
tags: python, numpy, batching, nlp
--- prompt
Implement `pad_batch(seqs, pad_id=0)` for a list of token-id lists of different lengths. Return `(ids, mask)`: an integer array of shape `(batch, max_len)` with each sequence left-aligned and padded on the right with `pad_id`, and a 0/1 array of the same shape with 1 for real tokens.
--- starter
import numpy as np

def pad_batch(seqs, pad_id=0):
    return np.array(seqs), np.ones(len(seqs))
--- reference
import numpy as np

def pad_batch(seqs, pad_id=0):
    T = max((len(s) for s in seqs), default=0)
    ids = np.full((len(seqs), T), pad_id, dtype=int)
    mask = np.zeros((len(seqs), T), dtype=int)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        mask[i, :len(s)] = 1
    return ids, mask
--- tests
import numpy as np
ids, mask = pad_batch([[5, 6, 7], [8], [9, 10]], pad_id=0)
assert ids.tolist() == [[5, 6, 7], [8, 0, 0], [9, 10, 0]], "Pad each sequence on the right to the longest length"
assert mask.tolist() == [[1, 1, 1], [1, 0, 0], [1, 1, 0]], "The mask marks real tokens with 1"
ids2, mask2 = pad_batch([[1, 2], [3, 4]], pad_id=-1)
assert ids2.tolist() == [[1, 2], [3, 4]] and mask2.sum() == 4, "Equal lengths need no padding"
ids3, _ = pad_batch([[0, 0], [7]], pad_id=99)
assert ids3.tolist() == [[0, 0], [7, 99]], "Use the given pad id, and don't confuse real token 0 with padding"
ids4, mask4 = pad_batch([[], [1, 2]], pad_id=7)
assert ids4.tolist() == [[7, 7], [1, 2]] and mask4.tolist() == [[0, 0], [1, 1]], "An empty sequence becomes a row of padding"
--- hint
Create arrays filled with `pad_id` and zeros, then copy each sequence into its row.
--- solution
Allocate `(batch, max_len)` arrays, fill with the pad id, and copy each sequence in; the mask records which positions are real. The model uses the mask to stop attention to padding and to exclude padded positions from the loss.
:::

:::problem
id: code-ema
title: Exponential Moving Average of Weights
difficulty: 1
tags: python, numpy, training
--- prompt
Implement `ema_update(ema, params, decay)`, where `ema` and `params` are dicts mapping names to NumPy arrays. Return a **new** dict with `decay * ema[k] + (1 - decay) * params[k]` for every key, without modifying the inputs.
--- starter
def ema_update(ema, params, decay):
    return ema
--- reference
def ema_update(ema, params, decay):
    return {k: decay * ema[k] + (1 - decay) * params[k] for k in ema}
--- tests
import numpy as np
ema = {"w": np.array([1.0, 1.0]), "b": np.array([0.0])}
params = {"w": np.array([3.0, -1.0]), "b": np.array([2.0])}
new = ema_update(ema, params, 0.9)
assert np.allclose(new["w"], [1.2, 0.8]) and np.allclose(new["b"], [0.2]), "Blend 90% of the average with 10% of the new weights"
assert np.allclose(ema["w"], [1.0, 1.0]), "Don't modify the input dict in place"
assert np.allclose(ema_update(ema, params, 0.0)["w"], params["w"]), "Decay 0 copies the current weights"
e = {"w": np.zeros(1)}
for _ in range(100):
    e = ema_update(e, {"w": np.ones(1)}, 0.95)
assert abs(e["w"][0] - (1 - 0.95 ** 100)) < 1e-12, "Repeated updates approach the parameters geometrically"
--- hint
A dict comprehension over the keys does it in one line.
--- solution
An exponential moving average of the weights smooths out the noise of the last optimisation steps; evaluating with the EMA weights often gives slightly better, more stable models, and it's standard in diffusion and many vision models.
:::

:::problem
id: code-early-stopping
title: Early Stopping
difficulty: 1
tags: python, training, regularisation
--- prompt
Implement a class `EarlyStopping(patience, min_delta=0.0)` with a method `step(val_loss)` that returns `True` when training should stop. A loss counts as an improvement if it is lower than the best so far by more than `min_delta`; stop once `patience` consecutive epochs pass without improvement. Keep the best loss in an attribute `best`.
--- starter
class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience = patience
        self.best = float("inf")

    def step(self, val_loss):
        return False
--- reference
class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad = 0

    def step(self, val_loss):
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.bad = 0
        else:
            self.bad += 1
        return self.bad >= self.patience
--- tests
es = EarlyStopping(patience=2)
assert [es.step(x) for x in [1.0, 0.8, 0.85, 0.9]] == [False, False, False, True], "Stop after 2 epochs without improvement"
assert es.best == 0.8, "Track the best validation loss"
es2 = EarlyStopping(patience=2, min_delta=0.05)
assert [es2.step(x) for x in [1.0, 0.98, 0.97]] == [False, False, True], "Improvements smaller than min_delta don't count"
es3 = EarlyStopping(patience=1)
assert [es3.step(x) for x in [1.0, 0.9, 0.8, 0.8]] == [False, False, False, True], "Any repeat without improvement exhausts patience 1"
es4 = EarlyStopping(patience=2)
assert [es4.step(x) for x in [1.0, 1.1, 0.9, 1.0, 0.8, 0.9, 1.0]] == [False] * 6 + [True], "Every improvement starts the count again: only the last two epochs are bad ones in a row"
--- hint
Keep a counter of epochs without improvement; reset it when the loss beats `best - min_delta`.
--- solution
Early stopping halts when validation loss stops improving and (in practice) restores the checkpoint with the best validation loss. It's a cheap regulariser and saves compute, but the validation set used for it is no longer an unbiased estimate of final performance.
:::

:::problem
id: code-topk-accuracy
title: Top-k Accuracy
difficulty: 1
tags: python, numpy, metrics
--- prompt
Implement `topk_accuracy(logits, targets, k)`: the fraction of rows whose target class is among the `k` highest logits.
--- starter
import numpy as np

def topk_accuracy(logits, targets, k):
    return float(np.mean(np.argmax(logits, axis=1) == targets))
--- reference
import numpy as np

def topk_accuracy(logits, targets, k):
    logits = np.asarray(logits)
    top = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean(np.any(top == np.asarray(targets)[:, None], axis=1)))
--- tests
import numpy as np
L = np.array([[0.1, 0.5, 0.4], [0.7, 0.2, 0.1], [0.3, 0.3, 0.4], [0.2, 0.5, 0.3]])
t = np.array([2, 0, 0, 0])
assert topk_accuracy(L, t, 1) == 0.25, "Top-1: only row 2 is right"
assert topk_accuracy(L, t, 2) == 0.75, "Top-2: rows 1, 2 and 3 have the target in their top two"
assert topk_accuracy(L, t, 3) == 1.0, "Top-k with k equal to the number of classes is always 1"
--- hint
`np.argsort(-logits, axis=1)[:, :k]` gives each row's top-k classes; compare with the targets broadcast as a column.
--- solution
Top-5 accuracy became standard with ImageNet's 1,000 classes, where several labels can be reasonable. For large k, `np.argpartition` avoids a full sort.
:::

:::problem
id: code-bag-of-words
title: A Bag-of-Words Vectoriser
difficulty: 2
tags: python, nlp, features
--- prompt
Implement `build_vocab(docs, min_count=1)`, returning a dict from word to column index for every lowercase word (split on whitespace) appearing at least `min_count` times across all documents, with indices assigned in **alphabetical** order; and `vectorize(docs, vocab)`, returning a NumPy count matrix of shape `(len(docs), len(vocab))` that ignores out-of-vocabulary words.
--- starter
import numpy as np

def build_vocab(docs, min_count=1):
    return {}

def vectorize(docs, vocab):
    return np.zeros((len(docs), len(vocab)))
--- reference
import numpy as np
from collections import Counter

def build_vocab(docs, min_count=1):
    counts = Counter(w for d in docs for w in d.lower().split())
    words = sorted(w for w, c in counts.items() if c >= min_count)
    return {w: i for i, w in enumerate(words)}

def vectorize(docs, vocab):
    X = np.zeros((len(docs), len(vocab)), dtype=int)
    for i, d in enumerate(docs):
        for w in d.lower().split():
            j = vocab.get(w)
            if j is not None:
                X[i, j] += 1
    return X
--- tests
import numpy as np
docs = ["The cat sat", "the cat ran", "A dog ran"]
v = build_vocab(docs)
assert v == {"a": 0, "cat": 1, "dog": 2, "ran": 3, "sat": 4, "the": 5}, "Lowercase and index words alphabetically"
X = vectorize(docs, v)
assert X.tolist() == [[0, 1, 0, 0, 1, 1], [0, 1, 0, 1, 0, 1], [1, 0, 1, 1, 0, 0]], "Count each word per document"
v2 = build_vocab(docs, min_count=2)
assert v2 == {"cat": 0, "ran": 1, "the": 2}, "min_count drops rare words"
assert vectorize(["cat cat zebra"], v2).tolist() == [[2, 0, 0]], "Ignore words outside the vocabulary"
--- hint
`collections.Counter` counts words across all documents; `sorted` gives a deterministic order.
--- solution
Bag-of-words discards order but remains a strong baseline for text classification when combined with TF-IDF weighting and a linear model. Fixing the vocabulary on training data only and ignoring unseen words at test time avoids leakage.
:::

:::problem
id: code-stratified-split
title: A Stratified Train/Test Split
difficulty: 2
tags: python, numpy, validation
--- prompt
Implement `stratified_split(labels, test_frac, seed=0)`, returning `(train_idx, test_idx)` as sorted NumPy arrays. For each class, shuffle that class's indices with `np.random.default_rng(seed)` and put `round(test_frac * n_class)` of them in the test set, so class proportions are preserved.
--- starter
import numpy as np

def stratified_split(labels, test_frac, seed=0):
    n = len(labels)
    cut = int(n * (1 - test_frac))
    return np.arange(cut), np.arange(cut, n)
--- reference
import numpy as np

def stratified_split(labels, test_frac, seed=0):
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    test = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        test.extend(idx[:round(test_frac * len(idx))].tolist())
    test = np.array(sorted(test), dtype=int)
    train = np.setdiff1d(np.arange(len(labels)), test)
    return train, test
--- tests
import numpy as np
y = np.array([0] * 90 + [1] * 10)
tr, te = stratified_split(y, 0.2, seed=1)
assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == 100, "Train and test must be disjoint and cover everything"
assert (y[te] == 1).sum() == 2 and (y[te] == 0).sum() == 18, "Each class keeps its proportion in the test set"
assert list(tr) == sorted(tr) and list(te) == sorted(te), "Return sorted indices"
tr2, te2 = stratified_split(y, 0.2, seed=1)
assert np.array_equal(te, te2), "The same seed gives the same split"
assert not np.array_equal(stratified_split(y, 0.2, seed=2)[1], te), "Shuffle before splitting: another seed should pick other examples"
y3 = np.array([2, 0, 1, 0, 0] * 20)
_, te3 = stratified_split(y3, 0.1)
assert np.bincount(y3[te3]).tolist() == [6, 2, 2], "10% of each class: 6 of 60, 2 of 20 and 2 of 20"
--- hint
Loop over `np.unique(labels)`, shuffle each class's indices, take the first `round(test_frac * n)` for the test set, and use `np.setdiff1d` for the rest.
--- solution
With imbalanced classes, a purely random split can leave the test set with very few (or no) minority examples, making metrics noisy. Stratifying keeps proportions stable; for grouped data (several rows per user), split by group instead to avoid leakage.
:::

:::problem
id: code-beam-search
title: Beam Search Beats Greedy
difficulty: 3
tags: python, decoding, search
--- prompt
Implement `beam_search(step_fn, beam_width, max_len, eos="<eos>")`. `step_fn(seq)` takes a tuple of tokens and returns a dict mapping each possible next token to its log-probability. Start from the empty tuple; at each step, extend every unfinished beam with every token, keep the `beam_width` highest-scoring sequences (score = sum of log-probabilities), and set aside sequences that end with `eos` as finished. Stop after `max_len` steps or when no unfinished beams remain, and return `(best_sequence, best_score)` over finished sequences (or over the remaining beams if none finished).
--- starter
def beam_search(step_fn, beam_width, max_len, eos="<eos>"):
    seq, score = (), 0.0
    for _ in range(max_len):
        probs = step_fn(seq)
        tok = max(probs, key=probs.get)
        seq, score = seq + (tok,), score + probs[tok]
        if tok == eos:
            break
    return seq, score
--- reference
def beam_search(step_fn, beam_width, max_len, eos="<eos>"):
    beams = [((), 0.0)]
    finished = []
    for _ in range(max_len):
        candidates = []
        for seq, score in beams:
            for tok, lp in step_fn(seq).items():
                candidates.append((seq + (tok,), score + lp))
        candidates.sort(key=lambda c: c[1], reverse=True)
        beams = []
        for seq, score in candidates[:beam_width]:
            (finished if seq[-1] == eos else beams).append((seq, score))
        if not beams:
            break
    pool = finished or beams
    return max(pool, key=lambda c: c[1])
--- tests
import math
table = {
    (): {"a": math.log(0.6), "b": math.log(0.4)},
    ("a",): {"x": math.log(0.5), "y": math.log(0.5)},
    ("b",): {"z": math.log(1.0)},
}
def step_fn(seq):
    return table.get(seq, {"<eos>": 0.0})
seq1, s1 = beam_search(step_fn, 1, 5)
assert seq1[:2] == ("a", "x") and abs(math.exp(s1) - 0.3) < 1e-9, "Width 1 is greedy: it commits to 'a' (0.6) and ends with probability 0.3"
seq2, s2 = beam_search(step_fn, 2, 5)
assert seq2 == ("b", "z", "<eos>") and abs(math.exp(s2) - 0.4) < 1e-9, "Width 2 keeps 'b' alive and finds the more likely sequence (0.4)"
ends = {(): {"a": math.log(0.4), "b": math.log(0.6)}, ("a",): {"<eos>": 0.0}, ("b",): {"<eos>": math.log(0.5), "x": math.log(0.5)}}
seq3, s3 = beam_search(lambda seq: ends[seq], 2, 5)
assert seq3 == ("a", "<eos>") and abs(math.exp(s3) - 0.4) < 1e-9, "With several finished sequences, return the one with the highest score"
seq4, s4 = beam_search(step_fn, 2, 1)
assert seq4 == ("a",) and abs(math.exp(s4) - 0.6) < 1e-9, "If nothing has finished after max_len steps, return the best unfinished beam"
--- hint
Represent each beam as `(tuple_of_tokens, total_log_prob)`. Each step: expand all beams, sort the candidates by score, keep the top `beam_width`, and move any that end in `eos` to a finished list.
--- solution
Greedy decoding commits to the locally best token and can miss sequences that start with a less likely token but continue with likely ones. Beam search keeps several hypotheses alive. Real implementations add length normalisation, since summed log-probabilities favour short outputs, and beam search suits translation better than open-ended chat.
:::
