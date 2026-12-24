---
id: activation-patching
title: Activation Patching and Circuits
summary: The main causal tool of interpretability, done properly. Clean and corrupted runs, metrics and normalised effects; denoising versus noising; choosing corruptions and ablations; total and direct effects with path patching; attribution patching with gradients and where it fails; automated circuit discovery; and the traps of self-repair and illusions.
minutes: 28
xp: 130
tags: interpretability, activation patching, circuits, causal intervention, mechanistic interpretability
added: 0.5.0
---

The mechanistic interpretability lesson listed activation patching as one tool among several. It deserves a lesson of its own, because it's how most claims about circuits are actually tested. A probe shows that information can be *read* from a layer, but not that the model *uses* it. Patching tests use directly: change one internal activation, hold everything else fixed, and see whether the behaviour changes. It's a controlled experiment run inside the network.

## A patching experiment

Take a task the model does reliably, such as identifying the indirect object:
- **Clean prompt:** "When Mary and John went to the store, John gave a drink to", which the model completes with " Mary".
- **Corrupted prompt:** the same sentence with the names in the second clause swapped, "…, Mary gave a drink to", which it completes with " John".

The two prompts differ minimally, and the correct answer flips. Choose a **metric** $m$, usually the **logit difference**: the logit of " Mary" minus the logit of " John". Logits are a linear readout of the residual stream, so contributions from different components add up. Probabilities saturate near 0 and 1, which hides changes.

Run both prompts and cache every activation. Then rerun the corrupted prompt, replacing one component's activation (a head's output at one position, say) with its value from the clean run, and measure the metric. The **normalised effect** says how much of the gap that one patch closes:

$$\text{effect} = \frac{m(\text{patched}) - m(\text{corrupt})}{m(\text{clean}) - m(\text{corrupt})}$$

Zero means the patch did nothing, and one means it fully restored clean behaviour. Values below zero or above one happen too, and are worth investigating. Sweeping the patch over every layer and position gives a map of where the decisive information lives.

## Denoising and noising answer different questions

Patching clean activations into the corrupted run is called **denoising**. It asks whether a component is *sufficient* to restore the behaviour. The reverse, **noising**, patches corrupted activations into the clean run. It asks whether a component is *necessary*, measuring how much performance is lost.

The two can disagree. Suppose two heads each carry the answer, and either one alone is enough, a logical OR. Noising either head does nothing, because the other one covers for it, so neither looks necessary. Denoising either head restores everything, so each looks sufficient. If instead both were needed, a logical AND, the results would be the opposite. The exercise builds an OR circuit and shows both views. Report which kind of patching you did, and for important claims, do both.

## Choosing the corruption

How you "break" the input matters as much as what you patch:
- **Gaussian noise** added to the input embeddings was used in causal tracing (Meng and others, 2022, who located factual recall in middle-layer MLPs). It's easy, but the noisy activations may be unlike anything the model saw in training, and the results can mislead.
- **Counterfactual prompts** change only the information under study, like swapping the names above. Zhang and Nanda (2024) compared methods and recommended such minimal pairs over noise, along with the logit difference as the metric.

Patching's cousin, **ablation**, removes a component's contribution to see what breaks:
- **Zero ablation** sets the activation to zero, a value the model may never produce, so the network can fail for reasons unrelated to the component's job.
- **Mean ablation** replaces it with its average over a reference dataset, removing the input-specific information while keeping typical values.
- **Resample ablation** uses the activation from a randomly chosen different input, the basis of Redwood Research's *causal scrubbing* method for testing hypotheses.

## Total and direct effects: path patching

Patching a component changes everything downstream of it, which is its **total effect**. A component with a large total effect may do little itself, and act mainly by changing what later components do. **Path patching** separates these routes. It patches a component's output only along chosen paths. For example, it can send the clean output only into a particular later head's input, or only into the final logits, leaving every other route corrupted. The effect along the direct path to the logits is the **direct effect**.

Wang and others (2022) used path patching to map the indirect-object circuit in GPT-2 small, about 26 heads in several classes:
- **Duplicate-token and induction heads** notice that "John" appears twice.
- **S-inhibition heads** pass on the message "don't predict John".
- **Name-mover heads** copy the remaining name, "Mary", to the output.

They also found **backup name movers**, heads that take over when the main name movers are ablated. They proposed three tests for any circuit explanation. *Faithfulness*: the circuit alone reproduces the behaviour. *Completeness*: nothing important is missing. *Minimality*: nothing in it is unnecessary.

## Attribution patching: patching with gradients

Patching one component at a time costs one forward pass per component and position, which is too many for a large model. **Attribution patching** approximates every patch at once with a first-order Taylor expansion around the corrupted run:

$$\Delta m \approx (a_{\text{clean}} - a_{\text{corrupt}})^{\top}\, \nabla_a m$$

One forward pass on each prompt and one backward pass give an estimate for every component simultaneously.

The approximation fails where the network is far from linear between the two runs. The usual culprit is a ReLU, or an attention pattern, that's switched off in the corrupted run. Its gradient is zero there, so attribution sees no effect flowing through it, even though patching would switch it back on. In the exercise, attribution patching misses most of one layer's effect for exactly this reason. Use it to shortlist candidates cheaply, then confirm them with real patching. Improved versions such as AtP* (Kramár and others, 2024) fix the most common failures.

## Automating circuit discovery

Finding circuits by hand took months. Several methods automate it:
- **ACDC** (Conmy and others, 2023) starts from the full computational graph and repeatedly removes edges whose removal barely changes the output. Gradient-based edge attribution does the same job much faster.
- **Sparse feature circuits** (Marks and others, 2024) build circuits from sparse-autoencoder features (next lesson) instead of whole heads and neurons, which are polysemantic.
- **Attribution graphs** (Anthropic, 2025) replace a model's MLPs with interpretable "transcoders" and trace how features influence each other on a single prompt. They showed a model answering "the capital of the state containing Dallas" by internally representing Texas and then Austin, and planning a rhyming word before writing the line that ends with it.

## Traps

- **Self-repair.** Ablate one component and others may change their behaviour to compensate, so its measured effect understates its normal role. McGrath and others (2023) called this the "Hydra effect"; backup name movers are an example.
- **Subspace illusions.** Patching a learned direction can change behaviour through a pathway the model doesn't normally use, so the direction looks meaningful when it isn't (Makelov and others, 2023).
- **Cherry-picking.** Sweeping thousands of components on a few prompts guarantees some striking patterns by chance. Test on held-out prompts, report effects across many examples, and check that the explanation predicts something new.

The formal backbone of these methods is **causal abstraction** (Geiger and others): an explanation is a simple high-level algorithm, and it's correct if patching the matching parts of the network changes the output exactly as patching the algorithm's variables would.

:::exercise
id: patching
title: Patching a tiny residual network
--- prompt
A tiny residual network has a stream vector `r` that starts as the input `x`. Each layer is a pair `(W_in, W_out)`: it reads $h = \text{ReLU}(W_\text{in} r)$, outputs $W_\text{out} h$, and adds that output to the stream. The logits are `U @ r` at the end. Implement:

- `run(x, layers, patch=None)` returns `(r, outs, streams)`: the final stream, each layer's output, and the stream just before each layer. `patch` maps a layer index to a replacement output, which is used in place of that layer's own.
- `logit_diff(r, U, correct, wrong)` returns the correct answer's logit minus the wrong one's.
- `patching_effects(clean_x, corrupt_x, layers, U, correct, wrong)` denoises: for each layer, rerun the corrupted input with that layer's clean output patched in, and return the normalised effects as an array.
- `noising_effects(clean_x, corrupt_x, layers, U, correct, wrong)` does the reverse: rerun the clean input with each layer's corrupted output patched in, and return the fraction of the gap lost, $(m_\text{clean} - m_\text{patched}) / (m_\text{clean} - m_\text{corrupt})$.
- `direct_effects(clean_x, corrupt_x, layers, U, correct, wrong)` measures each layer's effect through the logits alone: the change in its output, dotted with `U[correct] - U[wrong]`, then normalised.
- `attribution_effects(clean_x, corrupt_x, layers, U, correct, wrong)` estimates each layer's patching effect with gradients from the corrupted run, then normalises. Work backwards from the last layer, with `grad` starting as `U[correct] - U[wrong]`, the gradient of the metric with respect to the final stream. A layer's estimate is the change in its output dotted with `grad`. Then pass `grad` back through the layer: add `W_in.T @ (active * (W_out.T @ grad))`, where `active` marks the hidden units that were positive in the corrupted run.

The tests build two toy networks. In the first, layer 0 detects which name appeared and layer 2 passes the signal to the answer, but only through a ReLU that is off in the corrupted run. In the second, two layers each provide enough evidence on their own: an OR circuit.
--- starter
import numpy as np

def run(x, layers, patch=None):
    return np.asarray(x, dtype=float), [], []

def logit_diff(r, U, correct, wrong):
    return 0.0

def patching_effects(clean_x, corrupt_x, layers, U, correct, wrong):
    return np.zeros(len(layers))

def noising_effects(clean_x, corrupt_x, layers, U, correct, wrong):
    return np.zeros(len(layers))

def direct_effects(clean_x, corrupt_x, layers, U, correct, wrong):
    return np.zeros(len(layers))

def attribution_effects(clean_x, corrupt_x, layers, U, correct, wrong):
    return np.zeros(len(layers))
--- solution
import numpy as np

def run(x, layers, patch=None):
    patch = patch or {}
    r = np.asarray(x, dtype=float).copy()
    outs, streams = [], []
    for k, (W_in, W_out) in enumerate(layers):
        streams.append(r.copy())
        out = patch[k] if k in patch else W_out @ np.maximum(W_in @ r, 0.0)
        out = np.asarray(out, dtype=float)
        outs.append(out)
        r = r + out
    return r, outs, streams

def logit_diff(r, U, correct, wrong):
    logits = np.asarray(U, dtype=float) @ r
    return float(logits[correct] - logits[wrong])

def _ends(clean_x, corrupt_x, layers, U, correct, wrong):
    clean = run(clean_x, layers)
    corrupt = run(corrupt_x, layers)
    return clean, corrupt, logit_diff(clean[0], U, correct, wrong), logit_diff(corrupt[0], U, correct, wrong)

def patching_effects(clean_x, corrupt_x, layers, U, correct, wrong):
    clean, _, hi, lo = _ends(clean_x, corrupt_x, layers, U, correct, wrong)
    effects = []
    for k in range(len(layers)):
        patched = run(corrupt_x, layers, {k: clean[1][k]})[0]
        effects.append((logit_diff(patched, U, correct, wrong) - lo) / (hi - lo))
    return np.array(effects)

def noising_effects(clean_x, corrupt_x, layers, U, correct, wrong):
    _, corrupt, hi, lo = _ends(clean_x, corrupt_x, layers, U, correct, wrong)
    effects = []
    for k in range(len(layers)):
        patched = run(clean_x, layers, {k: corrupt[1][k]})[0]
        effects.append((hi - logit_diff(patched, U, correct, wrong)) / (hi - lo))
    return np.array(effects)

def direct_effects(clean_x, corrupt_x, layers, U, correct, wrong):
    clean, corrupt, hi, lo = _ends(clean_x, corrupt_x, layers, U, correct, wrong)
    U = np.asarray(U, dtype=float)
    readout = U[correct] - U[wrong]
    return np.array([(c - d) @ readout / (hi - lo) for c, d in zip(clean[1], corrupt[1])])

def attribution_effects(clean_x, corrupt_x, layers, U, correct, wrong):
    clean, corrupt, hi, lo = _ends(clean_x, corrupt_x, layers, U, correct, wrong)
    U = np.asarray(U, dtype=float)
    grad = U[correct] - U[wrong]
    effects = np.zeros(len(layers))
    for k in range(len(layers) - 1, -1, -1):
        effects[k] = (clean[1][k] - corrupt[1][k]) @ grad / (hi - lo)
        W_in, W_out = layers[k]
        active = (W_in @ corrupt[2][k] > 0).astype(float)
        grad = grad + W_in.T @ (active * (W_out.T @ grad))
    return effects
--- tests
import numpy as np
detector = (np.array([[1.0, 0, 0, 0], [-1.0, 0, 0, 0]]), np.array([[0, 0], [0, 0], [1.5, -1.5], [0, 0]]))
bystander = (np.array([[0, 1.0, 0, 0]]), np.array([[0], [0.5], [0], [0]]))
mover = (np.array([[0, 0, 1.0, 0]]), np.array([[0], [0], [0], [2.0]]))
layers = [detector, bystander, mover]
U = np.array([[0, 0, 0.2, 1.0], [0, 0, -0.2, -1.0]])
clean, corrupt = np.array([1.0, 0.5, 0, 0]), np.array([-1.0, 0.5, 0, 0])
r, outs, streams = run(clean, layers)
assert np.allclose(r, [1, 0.75, 1.5, 3]) and np.allclose(outs[0], [0, 0, 1.5, 0]) and np.allclose(streams[2], [1, 0.75, 1.5, 0]), "Each layer adds W_out @ relu(W_in @ r) to the stream"
assert np.allclose(run(corrupt, layers, {2: outs[2]})[0], [-1, 0.75, -1.5, 3]), "A patched layer's output replaces its own"
assert abs(logit_diff(r, U, 0, 1) - 6.6) < 1e-9 and abs(logit_diff(run(corrupt, layers)[0], U, 0, 1) + 0.6) < 1e-9, "The clean logit difference is 6.6 and the corrupted one -0.6"
assert np.allclose(patching_effects(clean, corrupt, layers, U, 0, 1), [1.0, 0.0, 5 / 6]), "Restoring the detector restores everything; the bystander does nothing"
assert np.allclose(direct_effects(clean, corrupt, layers, U, 0, 1), [1 / 6, 0.0, 5 / 6]), "Most of the detector's effect flows through the mover, not directly to the logits"
assert np.allclose(attribution_effects(clean, corrupt, layers, U, 0, 1), [1 / 6, 0.0, 5 / 6]), "Attribution patching sees only the direct path: the mover's ReLU is off in the corrupted run, so its gradient is zero"
either = (np.array([[1.0, 0, 0, 0]]), np.array([[0], [0], [1.0], [0]]))
clamp = (np.array([[0, 0, 1.0, 0], [0, -1.0, 1.0, 0]]), np.array([[0, 0], [0, 0], [0, 0], [1.0, -1.0]]))
or_layers, or_U = [either, either, clamp], np.array([[0, 0, 0, 1.0], [0, 0, 0, -1.0]])
yes, no = np.array([1.0, 1.0, 0, 0]), np.array([0.0, 1.0, 0, 0])
assert np.allclose(patching_effects(yes, no, or_layers, or_U, 0, 1), [1, 1, 1]), "Denoising: either source alone is sufficient"
assert np.allclose(noising_effects(yes, no, or_layers, or_U, 0, 1), [0, 0, 1]), "Noising: neither source is necessary, because the other covers for it"
rng = np.random.default_rng(0)
random_layers = [(rng.normal(size=(8, 6)) / np.sqrt(6), rng.normal(size=(6, 8)) / np.sqrt(8)) for _ in range(4)]
RU = rng.normal(size=(3, 6))
x = rng.normal(size=6)
nearby = x + 1e-4 * rng.normal(size=6)
assert np.allclose(attribution_effects(x, nearby, random_layers, RU, 0, 2), patching_effects(x, nearby, random_layers, RU, 0, 2), atol=1e-3), "For a tiny change, the gradient estimate should match real patching"
assert np.allclose(noising_effects(clean, corrupt, layers, U, 0, 1), [1.0, 0.0, 5 / 6]), "In the first network, corrupting the detector alone loses everything, and corrupting the mover loses 5/6"
--- hint
Write a helper that runs both inputs and returns their logit differences, since four functions need them. In `attribution_effects`, compute layer `k`'s estimate with the gradient *after* the later layers have been passed through, then pass the gradient back through layer `k` using the stream recorded before it in the corrupted run.
:::

:::quiz
Q: Why is the logit difference usually preferred to the probability of the right answer as a patching metric?
+ It's linear in the residual stream, so contributions add up
- It's always positive, so that the effects of two components can never cancel out
- It doesn't need a corrupted prompt
E: Probabilities squash large changes into small ones near 0 and 1, hiding effects.

Q: Two heads each carry the answer, and either alone is enough. What does noising one of them show?
+ Almost no effect
- A full loss of performance
- Exactly half the effect
E: The other head covers for it. Noising tests necessity, and in an OR circuit neither part is necessary. Denoising either one would restore everything.

Q: Why is zero ablation often a poor way to remove a component?
+ Zero may be a value the model never produces
- It's too slow to compute, as every other activation has to be recalculated
- It changes the model's weights
E: The network can then break for unrelated reasons. Mean or resample ablation keeps activations in their normal range while removing input-specific information.

Q: When does attribution patching badly underestimate an effect?
+ When the effect goes through a unit that's off
- When the model is very large, with many layers to cross
- When clean and corrupted prompts differ by one token
E: It's a linear approximation around the corrupted run, where a switched-off unit has zero gradient, so it can't see the unit switching back on.

Q: Removing a head barely changes the output, yet patching shows it carries the answer. What's a likely explanation?
+ Other components compensate for it
- The head is a probe, which reads the answer without passing it on
- The metric is broken
E: This is called self-repair. Backup heads and the "Hydra effect" mean ablation can understate a component's normal role.
:::
