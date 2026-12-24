---
id: generalization-theory
title: Generalisation, PAC Learning and VC Dimension
summary: Why learning from finite data is possible at all. Concentration inequalities, the union bound, PAC guarantees, VC dimension and Rademacher complexity, and where the classical theory falls short for deep networks.
minutes: 24
xp: 100
tags: learning theory, pac, vc dimension, generalisation
---

Every model is trained on a finite sample and judged on data it hasn't seen. Why should performance on one predict performance on the other? Statistical learning theory answers this precisely, and its vocabulary (capacity, sample complexity, generalisation gap) is how researchers reason about every new architecture.

## The generalisation gap

Let $R(h)$ be a hypothesis's **true risk** (its expected loss on new data) and $\hat R(h)$ its **empirical risk** on $n$ training examples. Training minimises $\hat R$; we care about $R$. The **generalisation gap** is $R(h) - \hat R(h)$.

## One fixed hypothesis: concentration

For a *single* hypothesis chosen before seeing the data, $\hat R(h)$ is an average of $n$ independent bounded losses, so **Hoeffding's inequality** says it concentrates around $R(h)$:

$$P\big(|R(h) - \hat R(h)| > \varepsilon\big) \le 2e^{-2n\varepsilon^2}.$$

But we don't use a fixed hypothesis: we *choose* the one that looks best on the training data, and that choice is what makes overfitting possible.

## Finite hypothesis classes: the union bound

If the learner picks from a finite class $\mathcal H$, require the bound to hold for every hypothesis at once. By the union bound, with probability at least $1 - \delta$, for **all** $h \in \mathcal H$:

$$R(h) \le \hat R(h) + \sqrt{\frac{\ln|\mathcal H| + \ln(2/\delta)}{2n}}.$$

The gap shrinks like $1/\sqrt{n}$ and grows only with the **logarithm** of the class size. That's the core of **PAC learning** (probably approximately correct): with enough samples, the empirical winner is probably approximately as good as it looks.

## Infinite classes: VC dimension

A linear classifier has infinitely many settings, so $\ln|\mathcal H|$ is useless. The **VC dimension** measures capacity combinatorially instead: the largest number of points the class can **shatter**, meaning label in every possible way. Linear classifiers in $d$ dimensions have VC dimension $d + 1$ (in 2-D they can shatter any 3 points in general position, but no set of 4). Bounds of the form

$$R(h) \le \hat R(h) + O\!\left(\sqrt{\frac{d_{VC}\ln(n/d_{VC}) + \ln(1/\delta)}{n}}\right)$$

follow. **Rademacher complexity** refines this by measuring how well the class can fit random noise *on the actual data distribution*.

## The puzzle of deep learning

Modern networks have far more parameters than training examples, and Zhang et al. (2017) showed that standard architectures can **perfectly fit random labels**. By VC-style measures their capacity is enormous, and the bounds are vacuous (larger than 1). Yet the same networks generalise well on real labels. Capacity alone can't explain it; the explanation must involve the **data**, the **architecture's inductive biases** and the **optimisation algorithm**. Current lines of attack include margin and norm-based bounds, PAC-Bayes bounds on flat minima, compression arguments, and the implicit bias of gradient descent (lesson 3).

:::callout interview Interview insight
"Why can a network with millions of parameters generalise from thousands of examples?" Show you know the classical answer (capacity control), its failure (random-label experiments, vacuous bounds) and the modern directions (implicit regularisation, flat minima, norm-based measures). Ending with "it's not fully understood" is a strength, not a weakness.
:::

:::exercise
id: theory-finite-bound
title: Generalisation bound for a finite class
--- prompt
Write `gap_bound(n, H_size, delta)` returning $\sqrt{(\ln|\mathcal H| + \ln(2/\delta))/(2n)}$, and `samples_needed(H_size, delta, eps)` returning the smallest integer $n$ for which the bound is at most `eps`.
--- starter
from math import log, sqrt, ceil

def gap_bound(n, H_size, delta):
    return 0.0

def samples_needed(H_size, delta, eps):
    return 1
--- solution
from math import log, sqrt, ceil

def gap_bound(n, H_size, delta):
    return sqrt((log(H_size) + log(2 / delta)) / (2 * n))

def samples_needed(H_size, delta, eps):
    return ceil((log(H_size) + log(2 / delta)) / (2 * eps ** 2))
--- tests
from math import log, sqrt
assert abs(gap_bound(1000, 1e6, 0.05) - sqrt((log(1e6) + log(40)) / 2000)) < 1e-12, "Check the formula"
assert gap_bound(4000, 1e6, 0.05) < gap_bound(1000, 1e6, 0.05) / 1.9, "Four times the data roughly halves the gap"
n = samples_needed(1e6, 0.05, 0.05)
assert gap_bound(n, 1e6, 0.05) <= 0.05 < gap_bound(n - 1, 1e6, 0.05), "Return the smallest n that achieves the target"
assert samples_needed(1e12, 0.05, 0.05) < 2 * samples_needed(1e6, 0.05, 0.05), "Squaring the class size less than doubles the samples: capacity enters through log|H|"
--- hint
Solve sqrt(A / 2n) ≤ ε for n: n ≥ A / (2ε²), where A = ln|H| + ln(2/δ).
:::

:::quiz
Q: In the finite-class bound, how does the generalisation gap scale with the number of samples n?
+ Like 1/√n
- Like 1/n
- Like log n
E: Concentration of averages gives the familiar square-root rate.

Q: What is the VC dimension of linear classifiers (with a bias) in 2 dimensions?
= 3
E: In d dimensions it's d + 1. Three points in general position can be shattered; no set of four can.

Q: What did experiments fitting random labels show about deep networks?
+ They have enough capacity to memorise noise
- They can't fit random labels, however long they train
- They generalise well even when the labels are random
E: With random labels, test accuracy stays at chance, while the same network generalises well with real ones. So capacity alone can't explain why deep networks generalise, and neither can bounds based on it.

Q: Why does the bound include ln|H| rather than |H|?
+ The tail bound is exponential, so solving it takes a logarithm
- Larger classes always generalise better, so the bound must grow slowly as more are added
- It's an approximation that only holds for small classes
E: The union bound adds up the failure probabilities of all |H| hypotheses, so |H| · 2e^{−2nε²} ≤ δ gives n ≥ (ln|H| + ln(2/δ))/(2ε²).
:::
