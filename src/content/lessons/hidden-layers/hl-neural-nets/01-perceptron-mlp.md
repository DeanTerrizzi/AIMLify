---
id: perceptron-mlp
title: From Perceptron to Multilayer Network
summary: The artificial neuron, the perceptron learning rule and its XOR wall, and how hidden layers with nonlinear activations become universal function approximators.
minutes: 18
xp: 70
tags: neural networks, perceptron, mlp
---

A neural network is a stack of very simple units. Each one computes a weighted sum of its inputs and passes it through a nonlinear function. Stack enough of them and the result can approximate almost any function. Let's build up from a single neuron.

## The artificial neuron

$$a = \phi(w^\top x + b)$$

A dot product, a bias, and an **activation function** $\phi$. With a sigmoid activation, one neuron is exactly logistic regression. With a step function, it's Rosenblatt's 1958 **perceptron**.

## The perceptron learning rule

For labels $y \in \{-1, +1\}$, predict $\text{sign}(w^\top x + b)$. Whenever an example is misclassified, nudge the weights towards it:

$$w \leftarrow w + y\,x, \qquad b \leftarrow b + y.$$

If the data are linearly separable, this provably converges to a separating line. If they aren't, as with XOR, it cycles forever. A single neuron draws only one straight boundary.

## Hidden layers

Put a layer of neurons between the input and the output:

$$h = \phi(W_1 x + b_1), \qquad \hat y = W_2 h + b_2.$$

The hidden layer computes new features, and the output layer combines them linearly. With two hidden units, one can detect "above line A" and the other "above line B", and the output can combine them into XOR. Crucially, **the hidden features are learned**, not hand-designed.

:::widget nn-playground
{"dataset": "xor", "layers": 1, "width": 4}
:::

## Why nonlinearity is essential

Without $\phi$, two linear layers collapse into one: $W_2(W_1x + b_1) + b_2 = (W_2W_1)x + (W_2b_1 + b_2)$. No matter how many layers you stack, the network stays linear. The activation function is what gives depth its power. Try "none" as the activation in the lab and watch extra layers stop helping.

## The universal approximation theorem

A network with **one** hidden layer and enough units can approximate any continuous function on a bounded region as closely as you like. That sounds like it settles everything, but it says nothing about how many units you'd need (it can be exponentially many) or whether training would find the weights. In practice, **depth** is far more efficient than width: deep networks build features hierarchically, with edges, then textures, then parts, then objects. That's the "deep" in deep learning.

## Counting parameters

A dense layer from $n_{\text{in}}$ to $n_{\text{out}}$ units has $n_{\text{in}}n_{\text{out}}$ weights plus $n_{\text{out}}$ biases. A network $784 \to 256 \to 10$ has $784 \cdot 256 + 256 + 256 \cdot 10 + 10 = 203{,}530$ parameters. Counting parameters quickly is a common interview warm-up and an essential sanity check.

:::exercise
id: nn-perceptron
title: The perceptron learning rule
--- prompt
Write `train_perceptron(X, y, epochs=50)` for labels in $\{-1, +1\}$. Start with zero weights and bias; on each epoch, loop over the examples in order and, whenever `y_i * (w @ x_i + b) <= 0`, update `w += y_i * x_i` and `b += y_i`. Stop early after an epoch with no mistakes. Return `(w, b, mistakes)`, where `mistakes` is the number of mistakes made in the **last** epoch.
--- starter
import numpy as np

def train_perceptron(X, y, epochs=50):
    X = np.asarray(X, dtype=float)
    return np.zeros(X.shape[1]), 0.0, len(X)
--- solution
import numpy as np

def train_perceptron(X, y, epochs=50):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    b = 0.0
    mistakes = 0
    for _ in range(epochs):
        mistakes = 0
        for xi, yi in zip(X, y):
            if yi * (w @ xi + b) <= 0:
                w += yi * xi
                b += yi
                mistakes += 1
        if mistakes == 0:
            break
    return w, b, mistakes
--- tests
import numpy as np
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (200, 2))
y = np.where(X[:, 0] + 2 * X[:, 1] > 0.1, 1.0, -1.0)
keep = np.abs(X[:, 0] + 2 * X[:, 1] - 0.1) > 0.05
X, y = X[keep], y[keep]
w, b, m = train_perceptron(X, y, epochs=200)
assert m == 0, "On linearly separable data the perceptron should eventually make no mistakes"
assert np.all(np.sign(X @ w + b) == y), "Every training point should be classified correctly"
Xx = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
yx = np.array([-1, 1, 1, -1], dtype=float)
assert train_perceptron(Xx, yx, epochs=100)[2] > 0, "XOR is not linearly separable, so mistakes never reach zero"
w1, b1, m1 = train_perceptron([[1.0]], [1.0], epochs=1)
assert w1[0] == 1 and b1 == 1 and m1 == 1, "Starting from zeros, the first example counts as a mistake and moves both the weight and the bias"
assert train_perceptron([[1], [2], [3], [4]], [-1, -1, 1, 1], epochs=1000)[2] == 0, "This split at 2.5 needs the bias to move"
--- hint
Loop over epochs and examples; update only when `y_i * (w @ x_i + b) <= 0`. Count mistakes per epoch and break when an epoch has none.
:::

:::quiz
Q: Why can't a single perceptron learn XOR?
+ No single line separates its classes
- XOR has too many examples for one neuron
- The perceptron rule has a bug that XOR exposes
E: A single neuron's decision boundary is a hyperplane.

Q: What happens if you stack two linear layers with no activation function between them?
+ They collapse into a single linear layer
- The network becomes more expressive
- Training becomes impossible
E: The composition of linear maps is linear.

Q: How many parameters (weights plus biases) does a dense layer from 100 inputs to 50 outputs have?
= 5050
E: 100 × 50 weights + 50 biases = 5,050.

Q: What does the universal approximation theorem NOT tell you? (Select all that apply.)
+ How many hidden units you need
+ Whether gradient descent will find the right weights
- That one hidden layer can approximate continuous functions
+ How well the network will generalise
E: It's an existence result about representation, not about size, training or generalisation.
:::
