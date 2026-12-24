---
id: model-merging
title: Model Merging
summary: Combine fine-tuned models by doing arithmetic on their weights, with no extra training. Why it works, weight averaging and model soups, task vectors, resolving interference with trimming and sign election, and the limits.
minutes: 20
xp: 80
tags: fine-tuning, model merging, task arithmetic, ties, model soups
added: 0.5.0
---

Suppose you've fine-tuned one copy of a model for coding and another for medical questions. Can you get one model that does both, without training again? Surprisingly often, yes: by **merging their weights**. Merging has become a popular, cheap way to combine skills, and a powerful tool for experimentation.

## Why averaging weights can work at all

Averaging the weights of two *unrelated* networks produces garbage: their neurons are arranged differently, so the averages mix unrelated features. But models **fine-tuned from the same pretrained base** stay close to it, in a region of weight space where the loss is low along straight lines between them. This is called *linear mode connectivity*. Averages and small combinations of such models stay in that low-loss region.

So the first rule of merging: **only merge models that share a base**, and the closer their fine-tuning, the safer the merge.

## Averaging and model soups

Fine-tune the same base several times with different hyperparameters, then **average the weights**. The resulting *model soup* is often more accurate and more robust to distribution shift than the best single model, at no extra inference cost, unlike an ensemble, which runs every model. A *greedy soup* adds models one at a time, best first, keeping each only if validation accuracy improves.

## Task arithmetic

Define a **task vector** as what fine-tuning changed:

$$\tau = \theta_{\text{fine-tuned}} - \theta_{\text{base}}.$$

Task vectors can be combined with simple arithmetic:

- **Add skills**: $\theta = \theta_{\text{base}} + \lambda(\tau_{\text{code}} + \tau_{\text{medical}})$, with a scaling factor $\lambda$ (often 0.3–1) chosen on validation data.
- **Remove behaviour**: subtracting a task vector trained on, say, toxic text makes the model *less* toxic. This is called task negation.
- **Analogies**: combine vectors as in word embeddings: "this task vector, but for another language".

## Interference, and how to resolve it

When you add several task vectors, they collide. Many entries in each are small, noisy changes that don't matter for the task, and where two tasks changed the same weight in **opposite directions**, adding them cancels both. **TIES merging** handles this in three steps:

1. **Trim**: in each task vector, keep only the largest-magnitude fraction of entries (say the top 20%) and zero the rest.
2. **Elect a sign**: for each weight, sum the trimmed values across tasks; the sign of the sum is the elected direction.
3. **Disjoint merge**: average only the values that agree with the elected sign, ignoring the zeros and the dissenters.

Add the result, scaled by $\lambda$, to the base. Another trick, **DARE**, randomly drops most entries of each task vector and rescales the survivors, which also reduces interference.

For merging exactly two models, **spherical interpolation** moves along an arc between the two weight vectors instead of a straight line, preserving their norms.

## Limits and practice

- Merged models can lose some performance on each individual task. There's no free lunch: measure on every task you care about.
- Merging works best for **related tasks** fine-tuned with **small, careful updates**, such as LoRA or modest learning rates.
- Merging LoRA adapters is cheap: merge the low-rank updates, or the full products $BA$.
- Merging is search: try several methods and scaling factors, and choose with a validation set. Automated searches over merge recipes are now common.

:::exercise
id: ft-task-arithmetic-ties
title: Task arithmetic and TIES merging
--- prompt
Weights are flat NumPy arrays. Write:

- `task_arithmetic(base, models, lam)`: base + lam × the sum of the task vectors (model − base).
- `ties_merge(base, models, keep, lam)`:
  1. compute each task vector;
  2. **trim**: in each, keep the `keep` fraction of entries with the largest absolute values (that is, `int(round(keep * n))` entries; break ties however you like) and zero the rest;
  3. **elect**: the sign of the sum of the trimmed vectors, per entry;
  4. **merge**: per entry, the mean of the trimmed values whose sign matches the elected sign (ignoring zeros); 0 if there are none;
  5. return base + lam × the merged vector.
--- starter
import numpy as np

def task_arithmetic(base, models, lam):
    return np.mean(models, axis=0)


def ties_merge(base, models, keep, lam):
    return task_arithmetic(base, models, lam)
--- solution
import numpy as np

def task_arithmetic(base, models, lam):
    taus = [m - base for m in models]
    return base + lam * np.sum(taus, axis=0)


def ties_merge(base, models, keep, lam):
    trimmed = []
    for m in models:
        tau = m - base
        k = int(round(keep * tau.size))
        t = np.zeros_like(tau)
        if k > 0:
            idx = np.argsort(np.abs(tau))[-k:]
            t[idx] = tau[idx]
        trimmed.append(t)
    T = np.array(trimmed)
    sign = np.sign(T.sum(axis=0))
    agree = (np.sign(T) == sign) & (T != 0)
    counts = agree.sum(axis=0)
    merged = np.where(counts > 0, (T * agree).sum(axis=0) / np.maximum(counts, 1), 0.0)
    return base + lam * merged
--- tests
import numpy as np
base = np.zeros(6)
m1 = np.array([1.0, 0.1, -2.0, 0.0, 0.5, 3.0])
m2 = np.array([1.0, -0.1, 2.5, 0.0, -0.4, 3.0])
assert np.allclose(task_arithmetic(base, [m1, m2], 0.5), 0.5 * (m1 + m2)), "Add the scaled sum of task vectors to the base"
b = np.ones(3)
assert np.allclose(task_arithmetic(b, [b + 1, b - 1], 1.0), b), "Opposite task vectors cancel in plain task arithmetic"
merged = ties_merge(base, [m1, m2], keep=0.5, lam=1.0)
assert np.allclose(merged, [1.0, 0.0, 2.5, 0.0, 0.0, 3.0]), f"Got {merged}: trim small entries, elect a sign per entry, average only the agreeing values"
base2 = np.full(4, 10.0)
merged2 = ties_merge(base2, [base2 + np.array([2.0, -1.0, 0.0, 4.0]), base2 + np.array([2.0, 1.0, 0.0, -1.0])], keep=1.0, lam=0.5)
assert np.allclose(merged2, base2 + 0.5 * np.array([2.0, 0.0, 0.0, 4.0])), f"Got {merged2}: with ties in sign the elected sign is 0, so nothing is added there"
assert np.allclose(ties_merge(base, [m1], keep=0.3, lam=1.0), [0.0, 0.0, -2.0, 0.0, 0.0, 3.0]), "0.3 × 6 = 1.8 rounds to 2 entries: the two largest in absolute value"
--- hint
To trim, use `np.argsort(np.abs(tau))[-k:]` to find the k largest entries. Stack the trimmed vectors into an array T, take `np.sign(T.sum(axis=0))`, build a mask of entries that are non-zero and share that sign, and average with `(T * mask).sum(axis=0) / count`, guarding against a count of zero.
:::

:::quiz
Q: Why can you average two models fine-tuned from the same base, but not two models trained separately from scratch?
+ Models with a shared base stay close to each other
- Separately trained models have different numbers of parameters
- Averaging only works for small models, which have few local minima
- You can average any two models
E: Shared initialisation keeps the weights aligned, so their averages remain meaningful. Models trained separately arrange their neurons differently.

Q: What is a task vector?
+ The change that fine-tuning made to the weights
- A vector of task labels, one for each of the examples
- An embedding of the task's description, made by the model
- The gradient at the end of training on the new task
E: τ = θ_fine-tuned − θ_base captures what fine-tuning changed.

Q: For one weight, the trimmed task vectors from three models are +0.8, +0.5 and −0.9. What value does TIES merging give it, before scaling?
= 0.65 ~ 1%
E: The sum (+0.4) elects a positive sign; the agreeing values +0.8 and +0.5 average to 0.65; −0.9 is ignored.

Q: What's the main advantage of a model soup over an ensemble of the same models?
+ It costs no more to run than a single model
- It is always more accurate
- It needs no validation data
- It works across different base models
E: A soup is one set of weights; an ensemble runs every member at inference time.
:::
