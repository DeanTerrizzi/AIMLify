---
id: feature-attribution
title: Explaining Predictions with Feature Attribution
summary: Which inputs drove this prediction? Permutation importance, Shapley values and SHAP, LIME, gradient methods and integrated gradients, plus the sanity checks and pitfalls that separate real explanations from pretty pictures.
minutes: 24
xp: 100
tags: interpretability, shap, shapley values, integrated gradients, explainability
---

A loan is declined, a scan is flagged, a transaction is blocked: someone will ask **why**. Feature attribution methods assign each input a share of the credit for a prediction. They're used to debug models, satisfy regulations such as reason codes for credit decisions, and build trust, and they're easy to misuse.

## Global and local

- **Global** explanations describe the model overall: which features matter most on average.
- **Local** explanations describe one prediction: why *this* applicant got *this* score.

**Permutation importance** is the simplest global method: shuffle one feature's column in the validation set and measure how much the metric drops. It works with any model, but with correlated features it understates importance (the model can lean on the correlated twin) and the shuffled rows can be unrealistic combinations.

## Shapley values

Cooperative game theory asks how to split a team's payout fairly among players. Shapley (1953) proved that exactly one rule satisfies a natural set of axioms: average each player's **marginal contribution** over every order in which the team could be assembled. For a model, the players are features, and the payout is the prediction:

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!}\,\big[v(S \cup \{i\}) - v(S)\big],$$

where $v(S)$ is the model's output when only the features in $S$ are "present". The axioms that make Shapley values attractive:

- **Efficiency**: the attributions add up to the prediction minus the baseline prediction.
- **Symmetry**: features that contribute identically get equal credit.
- **Dummy**: a feature that never changes the output gets zero.
- **Additivity**: attributions for a sum of models are the sums of attributions.

The catch is in defining "absent". A common choice replaces missing features with values from a **baseline** or background dataset, and the explanation changes with that choice. Exact computation takes $2^{|F|}$ model evaluations, so **SHAP** (Lundberg and Lee, 2017) approximates it with sampling (KernelSHAP) and computes it exactly and quickly for tree ensembles (TreeSHAP), which is why SHAP plots are everywhere in tabular ML.

## LIME

**LIME** perturbs the input around the instance, queries the model, and fits a simple, weighted linear model to those local samples. The linear model's coefficients are the explanation. It's flexible, but results can change with the sampling and the kernel width, so check stability by re-running it.

## Gradients for deep networks

- **Saliency maps**: the gradient of the output with respect to the input pixels or tokens. Cheap, but noisy and prone to saturation (a feature can matter a lot while its local gradient is zero).
- **Integrated gradients** (Sundararajan et al., 2017) average the gradients along a straight path from a baseline to the input and multiply by the input's difference from the baseline. They satisfy **completeness**, the same sum-to-the-difference property as Shapley values.
- **SmoothGrad** averages saliency maps over noisy copies of the input to reduce noise.

## Sanity checks and pitfalls

- Adebayo et al. (2018) found some popular saliency methods produced nearly the same maps after the model's weights were **randomised**, so they were acting like edge detectors rather than explaining the model. Always test that an explanation changes when the model does.
- **Attribution isn't causation**: it describes the model's behaviour, not the real world. A high SHAP value for "zip code" says the model uses it, not that zip codes cause defaults.
- **Correlated features** split credit unpredictably between them.
- **Attention weights** are tempting but contested as explanations of what drove a prediction.
- Explanations can be **gamed**: models can be built to look fair under a given explanation method while behaving unfairly.

The most valuable use is often debugging. Zech et al. (2018) found chest X-ray models picking up hospital-specific signals rather than disease, and attribution maps are a common way such shortcuts get noticed.

:::exercise
id: interp-shapley
title: Exact Shapley values
--- prompt
Write `shapley_values(f, x, baseline)` that computes exact Shapley values for a model `f` (a function from a NumPy vector to a number) at input `x`. A coalition `S` is evaluated as `f(z)`, where `z` takes the values of `x` for features in `S` and of `baseline` for the rest. Enumerate all coalitions with `itertools.combinations` and apply the weighted formula from the lesson.
--- starter
import numpy as np
from itertools import combinations
from math import factorial

def shapley_values(f, x, baseline):
    return np.zeros(len(x))
--- solution
import numpy as np
from itertools import combinations
from math import factorial

def shapley_values(f, x, baseline):
    x = np.asarray(x, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    n = len(x)
    def v(S):
        z = baseline.copy()
        idx = list(S)
        z[idx] = x[idx]
        return f(z)
    phi = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for size in range(n):
            w = factorial(size) * factorial(n - size - 1) / factorial(n)
            for S in combinations(others, size):
                phi[i] += w * (v(S + (i,)) - v(S))
    return phi
--- tests
import numpy as np
w = np.array([2.0, -1.0, 0.5])
lin = lambda z: float(w @ z + 3.0)
x, base = np.array([1.0, 2.0, 4.0]), np.array([0.0, 1.0, 0.0])
assert np.allclose(shapley_values(lin, x, base), w * (x - base)), "For a linear model, each attribution is w_i × (x_i − baseline_i)"
inter = lambda z: float(z[0] * z[1])
assert np.allclose(shapley_values(inter, [1.0, 1.0], [0.0, 0.0]), [0.5, 0.5]), "A pure interaction is split equally between its two features"
g = lambda z: float(z[0] * z[1] + max(z[2], 0.0) + np.sin(z[0]))
x4, b4 = np.array([1.5, -2.0, 0.7, 9.0]), np.zeros(4)
phi = shapley_values(g, x4, b4)
assert np.isclose(phi.sum(), g(x4) - g(b4)), "Efficiency: attributions sum to f(x) − f(baseline)"
assert np.isclose(phi[3], 0.0), "Dummy: a feature the model ignores gets zero"
--- hint
Loop over each feature i and every coalition S of the other features (`combinations(others, size)` for each size). The weight is `size! (n − size − 1)! / n!`, and the marginal contribution is `v(S + (i,)) − v(S)`.
:::

:::quiz
Q: Which Shapley axiom guarantees that attributions add up to the prediction minus the baseline prediction?
+ Efficiency
- Symmetry
- Dummy
E: The credit is fully distributed among the features.

Q: Why does permutation importance understate a feature's importance when it has a highly correlated twin?
+ The model can fall back on the twin when one copy is shuffled, so performance barely drops
- Shuffling never changes predictions
- It only works for linear models
E: Correlated features share, and hide, each other's importance.

Q: What did Adebayo et al.'s sanity checks reveal?
+ Some saliency methods produced similar maps even after the model's weights were randomised
- All saliency methods are perfectly faithful
- Shapley values are always wrong
E: An explanation that doesn't depend on the model can't be explaining it.

Q: How many coalitions must exact Shapley values evaluate for a model with 20 features?
= 2^20
E: Every subset of features: 2²⁰ ≈ 1 million, which is why SHAP uses approximations or tree-specific algorithms.
:::
