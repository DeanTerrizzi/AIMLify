---
id: exponents-logs
title: Powers, Exponentials and Logarithms
summary: Growth that compounds, the number e, and the logarithm that undoes it. Logs turn products into sums, which is why every classification loss has one.
minutes: 16
xp: 60
tags: maths from zero, exponentials, logarithms
added: 0.5.0
---

Two functions appear in nearly every machine-learning formula: the **exponential**, which turns sums into products, and the **logarithm**, which turns products back into sums. This lesson builds both from scratch.

## Powers

$2^3$ means "multiply three 2s together": $2 \times 2 \times 2 = 8$. The small raised number is the **exponent**. A few rules follow from counting the multiplications:

| Rule | Example | Why |
|---|---|---|
| $a^m \cdot a^n = a^{m+n}$ | $2^2 \cdot 2^3 = 2^5 = 32$ | two 2s then three more 2s |
| $(a^m)^n = a^{mn}$ | $(2^2)^3 = 2^6 = 64$ | three groups of two 2s |
| $a^0 = 1$ | $5^0 = 1$ | the empty product |
| $a^{-n} = 1/a^n$ | $2^{-3} = 1/8$ | dividing undoes multiplying |
| $a^{1/2} = \sqrt{a}$ | $9^{1/2} = 3$ | two halves make a whole |

## Exponential growth

Put the variable in the exponent and you get an **exponential function**, such as $f(x) = 2^x$. It doesn't add a fixed amount at each step; it *multiplies* by a fixed amount. Start with 1 and double ten times: 1, 2, 4, 8, … , 1,024. Double ten more times and you pass a million. That's why exponential growth surprises people.

One base is special: $e \approx 2.718$. The function $e^x$ (also written $\exp(x)$) has a unique property: its slope at every point equals its own value. That makes the calculus around it beautifully simple, so it shows up everywhere:

- The **sigmoid** $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ squashes any number into a probability between 0 and 1. It's the heart of logistic regression.
- The **softmax** $\dfrac{e^{z_i}}{\sum_j e^{z_j}}$ turns a list of scores into probabilities that add up to 1. Every language model uses it to choose the next word.

Because $e^x$ is always positive, both produce valid probabilities, whatever numbers go in.

:::widget function-plot
{"family": "exp"}
:::

## Logarithms: the question "what power?"

The **logarithm** answers: what power do I raise the base to, to get this number?

$$\log_2 8 = 3 \quad \text{because} \quad 2^3 = 8.$$

Likewise $\log_{10} 1000 = 3$, and $\log_2 1 = 0$. The logarithm with base $e$ is the **natural log**, written $\ln$ (or just $\log$ in most ML papers). Since $\ln$ undoes $e^x$, we have $\ln(e^5) = 5$.

Logs only accept positive numbers, and they grow very slowly: $\log_{10}$ of a billion is only 9. That makes them perfect for data spanning many sizes, like incomes or word frequencies.

## The rule that makes logs famous

$$\log(ab) = \log a + \log b, \qquad \log(a^k) = k \log a.$$

**Logs turn multiplication into addition.** Here's why that matters so much in machine learning. The probability that a model assigns to a whole dataset is a *product* of the probabilities of each example:

$$P(\text{data}) = p_1 \times p_2 \times \cdots \times p_n.$$

Multiply a thousand numbers like 0.3 and the result is so tiny that a computer rounds it to zero (**underflow**). Take the log and the product becomes a sum, which computers handle easily:

$$\log P(\text{data}) = \log p_1 + \log p_2 + \cdots + \log p_n.$$

Maximising this **log-likelihood** is how most models are trained. Flip the sign and you get the **cross-entropy loss**, $-\log p$, the loss behind nearly every classifier: if the model gives the right answer probability 1, the loss is $-\log 1 = 0$; as that probability falls towards 0, the loss shoots up.

:::widget function-plot
{"family": "log"}
:::

:::callout tip Log scales
When a chart's axis jumps 1, 10, 100, 1,000 in equal steps, it's on a **log scale**. Loss curves, learning-rate searches (1e-5 to 1e-1) and scaling-law plots almost always use one, because they span many orders of magnitude.
:::

:::quiz
Q: What is log₂ 8?
= 3
E: 2³ = 8, so the power needed is 3.

Q: What is ln(e⁵)?
= 5
E: The natural log undoes e to the power of something.

Q: Which identity explains why we sum log-probabilities instead of multiplying probabilities?
+ log(ab) = log a + log b
- log(a + b) = log a × log b
- log(a / b) = log a × log b
- e^(a+b) = e^a + e^b
E: Logs turn products into sums, so the log of a product of probabilities is the sum of their logs.

Q: A classifier gives the correct class probability 1. What is its cross-entropy loss, −log(1)?
= 0
E: log 1 = 0, so a perfectly confident correct answer costs nothing.

Q: What is 2⁻³?
- −8
- −6
+ 1/8
- 8
E: A negative exponent means "divide": 2⁻³ = 1 / 2³ = 1/8.
:::
