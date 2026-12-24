---
id: sparse-autoencoders
title: Superposition and Sparse Autoencoders
summary: How networks pack more features than they have dimensions, and how to unpack them. The toy model of superposition; sparse autoencoders and how to train them; shrinkage, dead latents, feature splitting and absorption; TopK and JumpReLU fixes; evaluating an SAE; what SAEs have found in production models; transcoders and crosscoders; and the honest limits.
minutes: 30
xp: 130
tags: interpretability, sparse autoencoders, superposition, dictionary learning, mechanistic interpretability
added: 0.5.0
---

The mechanistic interpretability lesson introduced sparse autoencoders (SAEs) in a paragraph. They became the field's main tool between 2023 and 2025, and their story shows how interpretability research works: a clear theory, a method built on it, impressive results at scale, then a careful accounting of what the method misses. This lesson builds an SAE from the ground up.

## The toy model of superposition

Elhage and others (2022) studied the simplest setting where the problem appears. Squeeze $n$ features into $m < n$ dimensions with a matrix $W$, then try to read them back out:

$$\hat x = \operatorname{ReLU}(W^{\top} W x + b)$$

Each feature has an importance and a probability of being active. The results depend on how sparse the features are:
- **Dense features.** When features are often active together, the model behaves like PCA. It stores the $m$ most important features in orthogonal directions and drops the rest.
- **Sparse features.** When features are rarely active together, the model stores *more* features than dimensions, in directions that aren't orthogonal. Five features in two dimensions sit at the corners of a pentagon. When one feature is active, the others' directions pick up a little of it, called **interference**. The negative bias and the ReLU filter out that small leakage, because it's rarely accompanied by a real signal.

The switch between the two regimes is sharp, like a phase change. In high dimensions there's far more room for this, because the number of *nearly* orthogonal directions grows exponentially with the dimension. A model with a residual stream of a few thousand dimensions could represent millions of sparse features. That's the **superposition hypothesis**, and it explains polysemantic neurons: each neuron is one axis, and many features project onto it.

## Dictionary learning with an SAE

If activations are sparse combinations of feature directions, then recovering the features is **dictionary learning**: find a large set of directions $d_i$ such that every activation is a combination of only a few of them. An SAE learns both the directions and how to find the right few for each input. Its encoder computes non-negative latent activations:

$$f(a) = \operatorname{ReLU}\big(W_{\text{enc}}(a - b_{\text{dec}}) + b_{\text{enc}}\big)$$

and its decoder rebuilds the activation from them. The columns $d_i$ of $W_{\text{dec}}$ are the learned feature directions:

$$\hat a = W_{\text{dec}}\, f(a) + b_{\text{dec}}$$

Training minimises reconstruction error plus a sparsity penalty:

$$\mathcal L = \lVert a - \hat a\rVert^2 + \lambda \sum_i f_i(a)\, \lVert d_i \rVert$$

The penalty includes each direction's length. Otherwise the SAE could make its latents tiny and its directions huge, dodging the penalty without becoming sparse. An alternative is to rescale every direction to unit length after each step, as the lab and the exercise do.

SAEs are trained on activations from one site in a model, usually the residual stream at a middle layer. They're far wider than the model: 16 to 256 times the residual width is common. Anthropic's largest SAE on Claude 3 Sonnet had 34 million latents.

:::widget sae
:::

The lab shows the essentials in two dimensions. With a medium L1 penalty, the latent directions swing round to line up with the hidden features. Without any sparsity, reconstruction is perfect but the directions are arbitrary, because any two directions can rebuild a 2-D point. Sparsity is what makes the latents line up with features.

## Problems, and the fixes

**Shrinkage.** The L1 penalty charges for every unit of activation, so the SAE underestimates how strongly features are present. It trades reconstruction for a smaller penalty. In the lab, a strong penalty rebuilds single-feature inputs at about two-thirds of their true size. Two fixes are now standard:
- **TopK SAEs** (Gao and others at OpenAI, 2024) keep only the $k$ largest latents for each input and drop the L1 penalty. Sparsity is set directly, and there's no shrinkage.
- **JumpReLU SAEs** (Rajamanoharan and others at Google DeepMind, 2024) give each latent a learned threshold: below it the latent outputs zero, and above it the full value. The penalty counts active latents instead of their sizes. Gemma Scope, a set of open SAEs covering every layer of the two smaller Gemma 2 models, uses them.

**Dead latents.** Some latents stop firing early and never recover, which wastes capacity. In large SAEs a big share of latents can die. Fixes include restarting dead latents on inputs the SAE reconstructs badly (Anthropic's "resampling"), an extra loss that trains dead latents to predict what the live ones miss, and initialising the encoder as the transpose of the decoder.

**Feature splitting.** Train SAEs of increasing width on the same activations, and a feature in a small SAE often splits into several narrower ones in a bigger SAE. For example, a feature for mathematics might split into separate features for algebra and geometry. There's no single "true" set of features, only dictionaries at different resolutions.

**Absorption.** Sometimes a general feature fails to fire where it should, because a more specific latent has absorbed its job. Chanin and others (2024) found a latent for "starts with S" that didn't fire on "short", because a "short" latent reconstructed it more cheaply. Sparsity rewards absorption, and it makes features unreliable as classifiers.

**Dark matter.** Part of every activation isn't reconstructed, and the missing part may contain things that matter for behaviour.

## Evaluating an SAE

There are four questions to ask of a trained SAE:
- **How sparse is it?** Measure the average number of active latents per token, called **L0**. Typical values are 20 to 100, out of millions of latents.
- **Does it preserve behaviour?** Variance explained is a start. The more telling test splices the reconstruction back into the model in place of the real activation and measures how much the language-modelling loss rises. Those losses are often reported as the "fraction of loss recovered" relative to deleting the activation altogether.
- **Are the latents interpretable?** Interpretations are checked automatically. Building on Bills and others (2023), a language model reads each latent's top-activating examples, writes an explanation, and then predicts the latent's activations on new text from that explanation. The explanation's score is how well the predictions match.
- **Are the latents useful?** Do they help with real tasks such as probing, steering, unlearning or auditing? This is where the evidence is mixed. In 2025, Google DeepMind's interpretability team reported that probes built on SAE latents did worse than simple linear probes at detecting harmful intent in new situations, and shifted effort elsewhere. In Anthropic's auditing game the same year, teams that searched SAE features found a hidden objective that had been deliberately trained into a model.

Each of these numbers trades off against the others. More latents and a higher L0 improve reconstruction, but the latents become harder to interpret and track the model's own features less closely.

## What SAEs have found

- **Towards Monosemanticity** (Bricken and others, 2023) trained SAEs on a one-layer transformer and found crisp features for DNA sequences, Base64 text, Arabic script and HTTP requests. Each was spread across many neurons, but its latent fired on one concept.
- **Scaling Monosemanticity** (Templeton and others, 2024) applied SAEs to Claude 3 Sonnet. Many features were multilingual and multimodal: the same Golden Gate Bridge feature fired for the bridge's name in several languages and for photographs of it. Others were abstract, such as features for bugs in code, for sycophantic praise and for secrecy. Turning features up or down changed behaviour predictably.
- **Scaling laws for SAEs** (Gao and others, 2024): reconstruction improves predictably with the number of latents and training tokens. OpenAI trained a 16-million-latent SAE on GPT-4's activations.

## Beyond SAEs

Two variations change what is reconstructed:
- **Transcoders** reconstruct a layer's *output* from its *input*, replacing an MLP with a sparse, interpretable approximation of it. Features in a transcoder connect directly to features in the next one, which makes circuits easier to trace. Cross-layer transcoders underlie Anthropic's attribution graphs, from the activation patching lesson.
- **Crosscoders** learn one dictionary across several layers, or across two models. Applied to a base model and its chat version, a crosscoder shows which features fine-tuning added or changed, a technique called **model diffing**.

SAEs are a lens, not ground truth. The features they find depend on the width, the sparsity setting and even the random seed, and some of what the model computes falls outside them. They remain the clearest window into superposition, and the field's active questions are about their limits: which features are real, how to measure faithfulness, and when a cheaper tool does the job better.

:::exercise
id: sae-train
title: Train a sparse autoencoder on superposed features
--- prompt
Implement a sparse autoencoder in NumPy and train it on toy activations. The parameters are a dict with `W_enc` (m × d), `b_enc` (length m), `W_dec` (d × m, one unit-length column per latent) and `b_dec` (length d). The inputs `a` are the rows of an n × d array.

- `encode(a, params, k=None)` returns the latents $\text{ReLU}((a - b_\text{dec}) W_\text{enc}^\top + b_\text{enc})$, one row per input. If `k` is given, keep only the `k` largest values in each row and set the rest to 0.
- `decode(f, params)` returns the reconstructions $f W_\text{dec}^\top + b_\text{dec}$.
- `sae_loss(a, params, l1, k=None)` returns the mean over inputs of the squared reconstruction error (summed over dimensions), plus `l1` times the mean over inputs of the sum of the latents.
- `sae_grads(a, params, l1, k=None)` returns a dict with the gradient of `sae_loss` with respect to each parameter. Remember that `b_dec` appears twice: it's subtracted before encoding and added after decoding.
- `feature_recovery(params, features, a)` returns, for each true feature (a row of unit length), the largest cosine similarity between it and the decoder direction of any latent that fires on at least one row of `a`.
- `explained_variance(a, a_hat)` returns $1 - \sum \lVert a - \hat a\rVert^2 / \sum \lVert a - \bar a\rVert^2$.
- `l0(f)` returns the average number of non-zero latents per row.

`train_sae` is written for you. It runs Adam on your gradients and rescales each decoder column to unit length after every step, which is why the L1 term doesn't need the decoder norms.
--- starter
import numpy as np

def encode(a, params, k=None):
    return np.zeros((len(a), params['W_enc'].shape[0]))

def decode(f, params):
    return np.zeros((len(f), params['W_dec'].shape[0]))

def sae_loss(a, params, l1, k=None):
    return 0.0

def sae_grads(a, params, l1, k=None):
    return {name: np.zeros_like(value) for name, value in params.items()}

def feature_recovery(params, features, a):
    return np.zeros(len(features))

def explained_variance(a, a_hat):
    return 0.0

def l0(f):
    return 0.0

def train_sae(a, m, l1=0.2, k=None, steps=1500, lr=0.02, seed=0):
    rng = np.random.default_rng(seed)
    d = a.shape[1]
    W_dec = rng.normal(size=(d, m))
    W_dec /= np.linalg.norm(W_dec, axis=0, keepdims=True)
    params = {'W_enc': W_dec.T.copy(), 'b_enc': np.zeros(m), 'W_dec': W_dec, 'b_dec': np.zeros(d)}
    first = {name: np.zeros_like(v) for name, v in params.items()}
    second = {name: np.zeros_like(v) for name, v in params.items()}
    for t in range(1, steps + 1):
        grads = sae_grads(a, params, l1, k)
        for name in params:
            first[name] = 0.9 * first[name] + 0.1 * grads[name]
            second[name] = 0.999 * second[name] + 0.001 * grads[name] ** 2
            step = (first[name] / (1 - 0.9 ** t)) / (np.sqrt(second[name] / (1 - 0.999 ** t)) + 1e-8)
            params[name] = params[name] - lr * step
        params['W_dec'] = params['W_dec'] / np.linalg.norm(params['W_dec'], axis=0, keepdims=True)
    return params
--- solution
import numpy as np

def encode(a, params, k=None):
    pre = (np.asarray(a, dtype=float) - params['b_dec']) @ params['W_enc'].T + params['b_enc']
    f = np.maximum(pre, 0.0)
    if k is not None and k < f.shape[1]:
        drop = np.argsort(-f, axis=1)[:, k:]
        np.put_along_axis(f, drop, 0.0, axis=1)
    return f

def decode(f, params):
    return f @ params['W_dec'].T + params['b_dec']

def sae_loss(a, params, l1, k=None):
    f = encode(a, params, k)
    err = decode(f, params) - a
    return float(np.mean(np.sum(err ** 2, axis=1)) + l1 * np.mean(np.sum(f, axis=1)))

def sae_grads(a, params, l1, k=None):
    a = np.asarray(a, dtype=float)
    n = len(a)
    f = encode(a, params, k)
    d_hat = 2 * (decode(f, params) - a) / n
    d_pre = (d_hat @ params['W_dec'] + l1 / n) * (f > 0)
    return {
        'W_enc': d_pre.T @ (a - params['b_dec']),
        'b_enc': d_pre.sum(axis=0),
        'W_dec': d_hat.T @ f,
        'b_dec': d_hat.sum(axis=0) - (d_pre @ params['W_enc']).sum(axis=0),
    }

def feature_recovery(params, features, a):
    live = encode(a, params).max(axis=0) > 0
    return (np.asarray(features, dtype=float) @ params['W_dec'][:, live]).max(axis=1)

def explained_variance(a, a_hat):
    a = np.asarray(a, dtype=float)
    return float(1 - np.sum((a - a_hat) ** 2) / np.sum((a - a.mean(axis=0)) ** 2))

def l0(f):
    return float(np.mean(np.sum(np.asarray(f) > 0, axis=1)))

def train_sae(a, m, l1=0.2, k=None, steps=1500, lr=0.02, seed=0):
    rng = np.random.default_rng(seed)
    d = a.shape[1]
    W_dec = rng.normal(size=(d, m))
    W_dec /= np.linalg.norm(W_dec, axis=0, keepdims=True)
    params = {'W_enc': W_dec.T.copy(), 'b_enc': np.zeros(m), 'W_dec': W_dec, 'b_dec': np.zeros(d)}
    first = {name: np.zeros_like(v) for name, v in params.items()}
    second = {name: np.zeros_like(v) for name, v in params.items()}
    for t in range(1, steps + 1):
        grads = sae_grads(a, params, l1, k)
        for name in params:
            first[name] = 0.9 * first[name] + 0.1 * grads[name]
            second[name] = 0.999 * second[name] + 0.001 * grads[name] ** 2
            step = (first[name] / (1 - 0.9 ** t)) / (np.sqrt(second[name] / (1 - 0.999 ** t)) + 1e-8)
            params[name] = params[name] - lr * step
        params['W_dec'] = params['W_dec'] / np.linalg.norm(params['W_dec'], axis=0, keepdims=True)
    return params
--- tests
import numpy as np
eye = {'W_enc': np.eye(2), 'b_enc': np.zeros(2), 'W_dec': np.eye(2), 'b_dec': np.zeros(2)}
assert np.allclose(encode(np.array([[1.0, -2.0]]), eye), [[1.0, 0.0]]), "The ReLU keeps positive latents only"
assert np.allclose(decode(np.array([[1.0, 0.0]]), eye), [[1.0, 0.0]]), "decode multiplies by W_dec and adds b_dec"
assert abs(sae_loss(np.array([[1.0, -2.0]]), eye, 0.5) - 4.5) < 1e-12, "Squared error 4 plus 0.5 × the latent sum of 1"
rng = np.random.default_rng(7)
rand = {'W_enc': rng.normal(size=(6, 2)), 'b_enc': rng.normal(size=6) * 0.1, 'W_dec': rng.normal(size=(2, 6)), 'b_dec': rng.normal(size=2) * 0.1}
top = encode(rng.normal(size=(20, 2)), rand, k=2)
assert np.all(np.sum(top > 0, axis=1) <= 2), "With k = 2, at most two latents may be active per input"

def toy(K, n, p, rng):
    angles = np.pi / 2 + 2 * np.pi * np.arange(K) / K
    features = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    on = rng.random((n, K)) < p
    return (on * rng.uniform(0.4, 1.0, size=(n, K))) @ features, features

a, features = toy(5, 50, 0.3, np.random.default_rng(1))
for k in (None, 2):
    grads = sae_grads(a, rand, 0.2, k)
    for name in rand:
        numeric = np.zeros_like(rand[name])
        for idx in np.ndindex(rand[name].shape):
            keep = rand[name][idx]
            rand[name][idx] = keep + 1e-6
            up = sae_loss(a, rand, 0.2, k)
            rand[name][idx] = keep - 1e-6
            down = sae_loss(a, rand, 0.2, k)
            rand[name][idx] = keep
            numeric[idx] = (up - down) / 2e-6
        assert np.allclose(grads[name], numeric, atol=1e-5), f"The gradient for {name} doesn't match finite differences"

def shrinkage(a, params, k=None):
    nonzero = np.linalg.norm(a, axis=1) > 0
    rebuilt = decode(encode(a, params, k), params)
    return np.linalg.norm(rebuilt[nonzero], axis=1).sum() / np.linalg.norm(a[nonzero], axis=1).sum()

a, features = toy(5, 400, 0.05, np.random.default_rng(100))
medium = train_sae(a, 8, l1=0.2)
found = feature_recovery(medium, features, a)
assert np.all(found > 0.95), f"With a medium L1 penalty, every feature should have a latent within 18°: best cosines {np.round(found, 2)}"
assert explained_variance(a, decode(encode(a, medium), medium)) > 0.9 and shrinkage(a, medium) < 0.9, "The L1 penalty keeps reconstruction good but shrinks it"
dense = train_sae(a, 8, l1=0.0)
assert explained_variance(a, decode(encode(a, dense), dense)) > 0.99, "Without a penalty, reconstruction is near perfect…"
assert np.sum(feature_recovery(dense, features, a) > 0.95) < 5, "…but the latents don't line up with the features"
strong = train_sae(a, 8, l1=0.4)
assert shrinkage(a, strong) < shrinkage(a, medium) - 0.08, "A stronger penalty shrinks reconstructions more"
topk = train_sae(a, 16, l1=0.0, k=1)
f = encode(a, topk, k=1)
nonzero = np.linalg.norm(a, axis=1) > 0
assert abs(l0(f[nonzero]) - 1) < 1e-9 and abs(shrinkage(a, topk, k=1) - 1) < 0.05, "Top-1 uses exactly one latent per input, with no shrinkage"
assert np.all(feature_recovery(topk, features, a) > 0.95), "With spare latents, Top-1 finds every feature too"
assert abs(explained_variance([[0.0], [4.0]], np.array([[0.0], [2.0]])) - 0.5) < 1e-12, "The squared error is 4 and the total variation around the mean is 4 + 4 = 8"
--- hint
In `sae_grads`, start from the error: `d_hat = 2 * (a_hat - a) / n`. The gradient reaching the latents is `d_hat @ W_dec + l1 / n`, and only active latents pass it on (multiply by `f > 0`, which also handles top-k). `b_dec` collects `d_hat` from the decoder and minus the encoder's input gradient, `(d_pre @ W_enc)`, summed over rows.
:::

:::quiz
Q: In the toy model of superposition, what makes a network store more features than it has dimensions?
+ The features being sparse, so they rarely interfere with each other
- Having more training data than parameters
- Using a softmax output
E: When features rarely appear together, the small interference from non-orthogonal directions costs little, and the ReLU filters it out.

Q: Why does the L1 penalty make an SAE underestimate how strongly features are present?
+ Smaller latents always cost less
- It sets latents below a threshold to zero
- It makes the decoder directions longer
E: The penalty charges for every unit of activation, so shrinking a latent pays even when it hurts the reconstruction. TopK and JumpReLU SAEs avoid this by controlling how many latents fire, not how large they are.

Q: Without any sparsity penalty, why don't an SAE's latents line up with the true features?
+ Many sets of directions reconstruct the data equally well
- The SAE can't learn without a penalty, because its loss is always exactly zero
- The decoder becomes zero
E: In the lab, two directions can rebuild every 2-D point, so the latents settle wherever training leaves them. Only sparsity singles out the features.

Q: A latent for "starts with S" doesn't fire on "short", because a latent for "short" handles it. What is this called?
+ Feature absorption
- Feature splitting
- Shrinkage
E: Sparsity rewards absorption, which makes latents unreliable as classifiers for their apparent concept.

Q: Which evaluation best checks that an SAE preserves what the model computes?
+ The model's loss with its reconstructions spliced in
- The number of its latents that fire on a typical token
- A reading of the top-activating examples of each latent
E: Variance explained can look good while the missing part still matters for the model's behaviour.
:::
