---
id: math-notation
title: Reading Maths Notation
summary: Σ, Π, subscripts, hats, argmin, ℝⁿ and the Greek alphabet of machine learning. Learn to read a formula aloud and turn it into code.
minutes: 16
xp: 60
tags: maths from zero, notation, symbols
added: 0.5.0
---

Papers and textbooks compress big ideas into dense lines of symbols. The symbols are only shorthand: each one stands for a short phrase. Once you can read them aloud, formulas stop being walls and start being sentences.

## Sums and products

The capital Greek letter sigma, $\Sigma$, means "add up":

$$\sum_{i=1}^{4} i = 1 + 2 + 3 + 4 = 10.$$

Read it as "the sum, for $i$ from 1 to 4, of $i$". The letter $i$ is the **index**: it takes each value from the bottom number to the top one. Usually the thing being summed has the index as a subscript, as in $\sum_{i=1}^{n} x_i$, "add up all $n$ of the $x$ values".

Capital pi, $\Pi$, means "multiply together": $\prod_{i=1}^{3} i = 1 \times 2 \times 3 = 6$.

In Python, a sum is literally a loop (or one call to `sum`):

```python
total = 0
for i in range(1, 5):   # i = 1, 2, 3, 4
    total += i
print(total)            # 10
```

## Vectors, matrices and their shapes

- A **vector** is a list of numbers, usually written in bold lower case: $\mathbf{x} = (x_1, x_2, x_3)$. Its entries are $x_i$.
- A **matrix** is a grid of numbers, in bold upper case: $\mathbf{X}$. The entry in row $i$, column $j$ is $X_{ij}$. In ML, $\mathbf{X}$ is usually the data: one row per example, one column per feature.
- $\mathbb{R}$ is the set of all real numbers, and $\mathbb{R}^n$ is the set of lists of $n$ real numbers. So $\mathbf{x} \in \mathbb{R}^3$ reads "x is a list of three real numbers" ($\in$ means "is in").
- A superscript $\top$ means **transpose**: flip rows and columns. $\mathbf{X}^\top$ has the features as rows.
- $\lVert \mathbf{x} \rVert$ is the **length** (norm) of a vector.

## Hats, bars and stars

| Symbol | Read it as | Meaning |
|---|---|---|
| $\hat{y}$ | "y hat" | a prediction or estimate of $y$ |
| $\bar{x}$ | "x bar" | the average of the $x$ values |
| $\theta^*$ | "theta star" | the best (optimal) value of $\theta$ |
| $x^{(i)}$ | "x i" | the $i$-th training example (not a power!) |

## Finding the best: argmin and argmax

$\min_w L(w)$ is the *smallest value* of $L$. $\operatorname*{arg\,min}_w L(w)$ is the *value of $w$ that achieves it*. If $L(w) = (w - 3)^2$, then $\min_w L(w) = 0$ and $\operatorname*{arg\,min}_w L(w) = 3$. Training a model is literally

$$\hat{\theta} = \operatorname*{arg\,min}_{\theta} L(\theta):$$

"the parameters we keep are the ones that make the loss smallest".

## Probability symbols

- $P(A)$: the probability of event $A$.
- $P(A \mid B)$: the probability of $A$ *given* that $B$ happened. The bar reads "given".
- $\mathbb{E}[X]$: the **expected value** (long-run average) of $X$.
- $X \sim \mathcal{N}(0, 1)$: "$X$ is drawn from a normal distribution with mean 0 and variance 1". The tilde reads "is distributed as".

## The Greek alphabet of ML

| Letter | Usual meaning |
|---|---|
| $\theta$ (theta) | all of a model's parameters |
| $\eta$ (eta), $\alpha$ (alpha) | learning rate |
| $\lambda$ (lambda) | regularisation strength |
| $\mu$ (mu), $\sigma$ (sigma) | mean and standard deviation |
| $\sigma(\cdot)$ | the sigmoid function (context tells you which!) |
| $\epsilon$ (epsilon) | a small number, or noise |
| $\nabla$ (nabla) | the gradient: all the slopes at once |
| $\partial$ ("partial") | a slope with respect to one variable |

Other symbols you'll see: $\approx$ (approximately equal), $\propto$ (proportional to), $:=$ (is defined as), $\to$ (tends to, or maps to).

## Putting it together

Here is the formula for **mean squared error**, the loss of linear regression:

$$L(\mathbf{w}) = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - \mathbf{w}^\top \mathbf{x}_i\right)^2.$$

Read aloud: "the loss of the weights $\mathbf{w}$ is one over $n$ times the sum, over all $n$ examples, of the squared difference between the true value $y_i$ and the prediction $\mathbf{w}^\top \mathbf{x}_i$". In plain words: **the average squared error of the predictions.** And in code:

```python
import numpy as np

def mse(w, X, y):
    predictions = X @ w            # w-transpose-x for every row at once
    return np.mean((y - predictions) ** 2)
```

:::callout tip How to read any formula
1. Find the big operator ($\sum$, $\arg\min$, a fraction) and say what it does.
2. Name every symbol. Check the text around it for definitions.
3. Try it on tiny numbers: two examples, one feature.
4. Write it as a loop, then as vectorised code.
:::

:::quiz
Q: What is the sum of i for i = 1 to 4?
= 10
E: 1 + 2 + 3 + 4 = 10.

Q: What is the product of i for i = 1 to 3?
= 6
E: 1 × 2 × 3 = 6.

Q: For L(w) = (w − 3)², what is argmin over w of L(w)?
= 3
E: The loss is smallest (zero) when w = 3. argmin returns that value of w, not the minimum loss itself.

Q: What does θ̂ (theta hat) usually denote?
+ An estimate of θ, for example the parameters learned from data
- The largest possible θ
- θ squared
- The true but unknown θ
E: Hats mark estimates and predictions: ŷ is a predicted y, θ̂ the estimated parameters.

Q: What does x ∈ ℝ³ mean?
+ x is a list (vector) of three real numbers
- x is a number between 0 and 3
- x is a 3 × 3 matrix
- x is raised to the power 3
E: ℝ³ is the set of all lists of three real numbers, and ∈ means "is a member of".
:::
