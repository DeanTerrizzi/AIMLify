---
id: graphs-slopes
title: Graphs, Slopes and Rates of Change
summary: Read a graph, measure how steep a line is, and see how the slope of a curve tells you which way is downhill. The idea every training algorithm is built on.
minutes: 15
xp: 55
tags: maths from zero, graphs, slope, rate of change
added: 0.5.0
---

A graph is a picture of a function. Once you can read one, a lot of machine learning becomes visual: loss curves, decision boundaries and learning-rate plots are all graphs. This lesson covers reading them and, most importantly, measuring **slope**.

## Points and axes

A graph has a horizontal **x-axis** (the input) and a vertical **y-axis** (the output). Each point is a pair $(x, y)$: go $x$ steps right (left if negative), then $y$ steps up (down if negative). To graph a function, compute $y = f(x)$ for many values of $x$ and join the points.

## The slope of a straight line

How steep is a line? Pick two points on it, $(x_1, y_1)$ and $(x_2, y_2)$, and divide how far it rises by how far it runs:

$$\text{slope} = \frac{\text{rise}}{\text{run}} = \frac{y_2 - y_1}{x_2 - x_1}.$$

For the line through $(1, 3)$ and $(3, 7)$: the rise is $7 - 3 = 4$, the run is $3 - 1 = 2$, so the slope is $4 / 2 = 2$. Every step to the right lifts the line by 2.

- **Positive slope:** the line goes up as you move right.
- **Negative slope:** it goes down.
- **Zero slope:** it's flat.

A straight line can always be written $y = mx + b$, where $m$ is the slope and $b$ is the **intercept**, the value of $y$ where the line crosses the y-axis (at $x = 0$).

:::callout example Slopes have units
If $x$ is a house's size in square metres and $y$ is its price, the slope is "price per square metre". A slope of 3,000 means each extra square metre adds 3,000 to the price. In machine learning, a model's weights are slopes like this, which is why they can be read as "how much the prediction changes when this feature grows by one".
:::

## Curves have a slope at every point

A curve isn't equally steep everywhere. The bowl $y = x^2$ is steep far from the middle and flat at the bottom. To talk about "the slope at a point", zoom in: look closely enough at any smooth curve and it looks like a straight line. The slope of that line, called the **tangent**, is the slope of the curve at that point.

You can approximate it with two nearby points. Between $x$ and $x + h$ for a small $h$, the **average rate of change** is

$$\frac{f(x + h) - f(x)}{h}.$$

As $h$ shrinks, this settles on the slope at $x$. For $y = x^2$ at $x = 3$, try $h = 0.1$: $\frac{3.1^2 - 3^2}{0.1} = \frac{9.61 - 9}{0.1} = 6.1$. With $h = 0.01$ you get $6.01$. The answer is heading to exactly 6. The next module's lesson on derivatives makes this precise; for now, the idea is what matters.

Explore it below. Turn on **secant** to see the line through two points, and bring the second point closer: the secant turns into the tangent.

:::widget function-plot
{"family": "parabola", "secant": true}
:::

## Why slope is the heart of training

Training a model means making its **loss**, a number measuring how wrong it is, as small as possible. Picture the loss as a curve over a single parameter $w$. At your current $w$:

- If the slope is **positive**, the loss rises to the right, so decrease $w$.
- If the slope is **negative**, the loss falls to the right, so increase $w$.
- If the slope is **zero**, you're at a flat spot, often the bottom.

So the rule is always "step against the slope", and a steeper slope means a bigger step. That rule is **gradient descent**, the algorithm that trains almost every model, from linear regression to large language models. You'll meet it properly in the calculus module.

:::quiz
Q: What is the slope of the line through (1, 3) and (3, 7)?
= 2
E: Rise 7 − 3 = 4, run 3 − 1 = 2, slope 4 / 2 = 2.

Q: For the line y = −0.5x + 4, what is y when x = 2?
= 3
E: −0.5 × 2 + 4 = −1 + 4 = 3.

Q: At the very bottom of a smooth valley-shaped curve, what is the slope?
+ Zero
- Positive
- Negative
- It can't be measured
E: The tangent at the lowest point is flat, so its slope is 0.

Q: The slope of the loss at your current parameter value is positive. To reduce the loss, you should…
+ decrease the parameter
- increase the parameter
- leave it, since a positive slope means you've finished
E: A positive slope means the loss rises to the right, so move left. Gradient descent always steps against the slope.

Q: Using h = 0.1, what is the average rate of change of f(x) = x² between x = 3 and x = 3.1?
= 6.1 ~ 0.01
E: (3.1² − 3²) / 0.1 = (9.61 − 9) / 0.1 = 6.1. With smaller h it approaches the true slope, 6.
:::
