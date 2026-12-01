---
id: convexity-optimization
title: Convexity, Local Minima and Saddle Points
summary: Why some losses are easy to minimise and others aren't, what Hessians tell you, and why deep networks train anyway.
minutes: 16
xp: 60
tags: optimisation, convexity, saddle points
---

Gradient descent finds a point where the slope is zero. Whether that point is the *best* one depends on the shape of the loss. This lesson gives you the vocabulary to reason about loss landscapes and to answer a classic interview question: *why does gradient descent work on neural networks at all?*

## Convex functions

A function is **convex** if the straight line between any two points on its graph lies on or above the graph, like a bowl. Formally, for all $w, v$ and $t \in [0, 1]$:

$$f\big(t w + (1 - t) v\big) \le t f(w) + (1 - t) f(v).$$

Convexity is wonderful because **every local minimum is a global minimum**. Gradient descent with a sensible learning rate can't get stuck. Many classic models have convex losses:

- linear regression with squared error,
- logistic regression with cross-entropy,
- linear SVMs,
- ridge and lasso regression.

## Curvature and the Hessian

The second derivative measures curvature. In many dimensions, the second derivatives form the **Hessian** matrix $H_{ij} = \partial^2 L / \partial w_i \partial w_j$. At a point where the gradient is zero:

| Hessian eigenvalues | Point is a… |
|---|---|
| All positive | Local minimum (a bowl) |
| All negative | Local maximum |
| Mixed signs | **Saddle point** (up in some directions, down in others) |

A twice-differentiable function is convex exactly when its Hessian has no negative eigenvalues anywhere. The ratio of the largest to smallest eigenvalue, the **condition number**, is what made the narrow valley in the last lesson so slow.

## Non-convex landscapes

Neural-network losses are non-convex: there are many minima, plateaus and saddle points. Early worries focused on bad local minima trapping training. Research since the mid-2010s suggests a different picture for large networks:

- In very high dimensions, most critical points are **saddle points**, not local minima: it's unlikely that *every* one of millions of directions curves upward at once.
- Gradient descent escapes saddles, especially with noisy mini-batch gradients, though it can slow down near them.
- Many minima found in large networks reach similar, low loss. What differs is how well they **generalise**.

:::widget gradient-descent
{"surface": "saddle", "lr": 0.05, "steps": 120}
:::

:::callout interview Interview insight
"Neural network losses are non-convex, so why does gradient descent work?" A good answer covers: most critical points in high dimensions are saddles, not bad minima; SGD noise helps escape them; overparameterised networks have many good minima; and in practice, good initialisation, normalisation and adaptive optimisers keep training stable. Then add the honest part: there's no general guarantee, and it remains an active research area.
:::

## Constraints and regularisation, briefly

Many problems minimise a loss subject to constraints ("weights must sum to 1"). **Lagrange multipliers** turn a constrained problem into an unconstrained one, and they're how SVMs are derived. Adding a penalty like $\lambda\lVert w\rVert^2$ to a loss is closely related to constraining $\lVert w\rVert$, which is the bridge between optimisation and regularisation you'll cross in the Hidden Layers track.

:::quiz
Q: Why is convexity such a useful property for training?
+ Every local minimum is a global minimum
- Convex functions have no minimum
- Convex functions can only be minimised with second-order methods
E: In a bowl-shaped function, going downhill always leads to the bottom.

Q: At a point where the gradient is zero, the Hessian has eigenvalues 3 and −2. What kind of point is it?
- A local minimum
- A local maximum
+ A saddle point
E: Mixed signs mean the surface curves up in one direction and down in another.

Q: Which of these models have convex training losses? (Select all that apply.)
+ Linear regression with squared error
+ Logistic regression with cross-entropy
- A two-layer neural network
+ Ridge regression
E: Hidden layers with nonlinear activations make neural-network losses non-convex.

Q: In very high-dimensional non-convex losses, which kind of critical point is most common?
- Local maxima
+ Saddle points
- Global minima
E: With millions of directions, it's rare for all of them to curve the same way, so mixed curvature (saddles) dominates.
:::
