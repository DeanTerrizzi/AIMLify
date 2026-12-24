---
id: numbers-functions
title: Numbers, Variables and Functions
summary: The very first step. What variables and functions are, how to read f(x), and why a machine-learning model is just a function with adjustable knobs.
minutes: 14
xp: 50
tags: maths from zero, functions, variables
added: 0.5.0
---

If school maths left you cold, good news: machine learning leans on a surprisingly small set of ideas, used again and again. This module rebuilds them from the ground up, one idea per lesson, with pictures you can play with. Nothing is assumed except arithmetic.

## Numbers, big and small

Machine learning deals in numbers of every size. A popular size for a language model you can run on your own computer is $7 \times 10^9$ (seven billion) parameters; a typical learning rate is $0.001$. Writing these out in full is tiring, so we use **scientific notation**:

| Written out | Scientific notation | In code |
|---|---|---|
| 7,000,000,000 | $7 \times 10^{9}$ | `7e9` |
| 0.001 | $1 \times 10^{-3}$ | `1e-3` |
| 0.00000002 | $2 \times 10^{-8}$ | `2e-8` |

The exponent counts how many places the decimal point moves: positive means a big number, negative means a small one. When you see `3e-4` in a training script, read it as "three times ten to the minus four", or 0.0003.

The order of operations is the one you met at school: brackets, then powers, then multiplication and division, then addition and subtraction. So $2 + 3 \times 4^2 = 2 + 3 \times 16 = 50$.

## Variables: names for numbers

A **variable** is a name that stands for a number we don't know yet, or one that changes. If a house costs 3,000 per square metre and has $x$ square metres, its price is $3000x$. Change $x$ and the price changes.

We often need many related variables, so we number them with small **subscripts**: $x_1, x_2, x_3$ might be a house's size, number of rooms and age. Read $x_2$ as "x two" or "x sub two".

## Functions: machines that turn inputs into outputs

A **function** is a rule that takes an input and gives back exactly one output. Think of a machine: put a number in, get a number out.

$$f(x) = 2x + 1$$

reads "f of x equals two x plus one". The name of the function is $f$, the input is $x$, and the rule is "double it and add one". To **evaluate** it, replace $x$ with a number:

| $x$ | $f(x) = 2x + 1$ |
|---|---|
| 0 | 1 |
| 1 | 3 |
| 4 | 9 |
| −2 | −3 |

Functions can take several inputs. A function that prices houses might look like

$$\text{price}(x_1, x_2) = 3000\,x_1 + 10000\,x_2 + 50000,$$

where $x_1$ is the size and $x_2$ is the number of rooms. Same idea: numbers in, one number out.

:::callout key A model is a function with knobs
Every machine-learning model is a function: features go in, a prediction comes out. What makes it a *model* is that some numbers in the rule aren't fixed by us. In $f(x) = wx + b$, the input is $x$, but $w$ and $b$ are **parameters**: knobs that learning turns until the outputs match the data. "Training a model" means "finding good values for its parameters".
:::

## See it: a line with two knobs

The function $f(x) = wx + b$ draws a straight line. Move the sliders: $w$ (the **weight**) tilts the line, and $b$ (the **bias**) slides it up and down. These are exactly the two parameters of the simplest model in this whole course, linear regression.

:::widget function-plot
{"family": "line"}
:::

## Functions inside functions

You can feed one function's output into another. If $g(x) = x + 1$ and $f(x) = x^2$, then

$$f(g(3)) = f(4) = 16.$$

This is called **composition**, and it is how deep learning works: a neural network is a long chain of simple functions, each feeding the next. Every "layer" is one machine in the chain.

## Inputs that aren't numbers

Real data includes words, pictures and categories, but models only understand numbers. So the first job in any ML project is to turn things into numbers: a photo becomes a grid of pixel brightnesses, a word becomes a list of numbers (an *embedding*), "red/green/blue" becomes three columns of 0s and 1s. Later lessons cover each of these. For now, remember: **everything becomes numbers, and a model is a function of those numbers.**

:::quiz
Q: If f(x) = 3x − 2, what is f(4)?
= 10
E: Replace x with 4: 3 × 4 − 2 = 12 − 2 = 10.

Q: In the model f(x) = wx + b, which symbols are the parameters that training adjusts?
+ w and b
- x only
- f and x
- None: the rule is fixed
E: x is the input (the data); w and b are the knobs that learning tunes.

Q: How much is 2.5e3?
= 2500
E: The 3 means "move the decimal point three places to the right": 2.5 × 10³ = 2,500.

Q: If g(x) = x + 1 and f(x) = x², what is f(g(2))?
= 9
E: First g(2) = 3, then f(3) = 9. Work from the inside out.

Q: A learning rate is written as 3e-4. Which number is that?
- 3,000
- 0.003
+ 0.0003
- 0.00003
E: A negative exponent makes the number small: 3 × 10⁻⁴ = 0.0003.
:::
