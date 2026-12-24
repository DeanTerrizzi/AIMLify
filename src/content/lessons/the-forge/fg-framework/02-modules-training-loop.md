---
id: modules-training-loop
title: Modules, Losses and the Training Loop
summary: Organise a network into layers with forward and backward passes, compose them, and write the training loop every framework uses.
minutes: 25
xp: 90
tags: frameworks, training loop, layers
---

A scalar autograd engine is perfect for understanding, but far too slow for real networks. Frameworks work with whole tensors and organise computation into **modules** (layers) that own their parameters. In this lesson you'll build the skeleton of a framework in NumPy: layers with `forward` and `backward`, a container that chains them, and the canonical training loop.

## A layer is a forward and a backward

Each layer caches what it needs during `forward`, and in `backward` it receives $\partial L/\partial(\text{output})$, stores the gradients for its own parameters, and returns $\partial L/\partial(\text{input})$ for the layer below:

```python
class Linear:
    def __init__(self, n_in, n_out, rng):
        self.W = rng.normal(0, (2 / n_in) ** 0.5, (n_in, n_out))
        self.b = np.zeros(n_out)

    def forward(self, x):
        self.x = x                      # cache the input
        return x @ self.W + self.b

    def backward(self, grad_out):
        self.dW = self.x.T @ grad_out   # gradient for my parameters
        self.db = grad_out.sum(axis=0)
        return grad_out @ self.W.T      # gradient for the layer below
```

A `Sequential` container calls `forward` on each layer in order, and `backward` in **reverse** order. That's backpropagation, organised by layer instead of by scalar.

## The training loop

Every framework's training loop has the same five steps:

```python
for epoch in range(epochs):
    for xb, yb in batches(X, y, batch_size):
        logits = model.forward(xb)              # 1. forward pass
        loss, grad = loss_fn(logits, yb)        # 2. loss and its gradient
        model.backward(grad)                    # 3. backward pass
        optimizer.step(model.parameters())      # 4. update the weights
        # 5. (in PyTorch) optimizer.zero_grad()
```

Wrapped around it: shuffle the data every epoch, evaluate on validation data periodically, log the metrics, save checkpoints, and stop early when validation stops improving.

## Separating concerns

Notice what each piece owns:

- **Modules** own parameters and know their own derivatives.
- **Loss functions** turn predictions and targets into one number and its gradient.
- **Optimisers** know how to update parameters from gradients (SGD, Adam), and nothing about the model.
- **Data loaders** know how to produce batches.

This separation is why you can swap Adam for SGD, or one architecture for another, by changing a single line. PyTorch's `nn.Module`, `torch.optim` and `DataLoader` mirror these roles exactly.

:::callout tip Test layers with finite differences
Every layer you write should pass a numerical gradient check: perturb each input and parameter slightly and compare the change in a scalar output with your `backward`. It takes ten lines and catches most bugs before they waste a day of training.
:::

:::exercise
id: forge-mini-framework
title: A mini framework that trains
--- prompt
Complete `Linear.backward`, `ReLU.forward`/`backward` and `Sequential.backward` (call each layer's `backward` in reverse order). `softmax_ce(logits, y)` is provided and returns the mean cross-entropy and its gradient with respect to the logits. `train_xor()` uses your pieces to train a `Linear(2, 16) → ReLU → Linear(16, 2)` network on XOR and must return the final training accuracy.
--- starter
import numpy as np

class Linear:
    def __init__(self, n_in, n_out, rng):
        self.W = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))
        self.b = np.zeros(n_out)
    def forward(self, x):
        self.x = x
        return x @ self.W + self.b
    def backward(self, g):
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        return np.zeros_like(self.x)
    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]

class ReLU:
    def forward(self, x):
        return x
    def backward(self, g):
        return g
    def params(self):
        return []

class Sequential:
    def __init__(self, *layers):
        self.layers = layers
    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x
    def backward(self, g):
        return g
    def params(self):
        return [p for layer in self.layers for p in layer.params()]

def softmax_ce(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    loss = -np.mean(np.log(p[np.arange(len(y)), y]))
    g = p.copy()
    g[np.arange(len(y)), y] -= 1
    return loss, g / len(y)

def train_xor(steps=1500, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (256, 2))
    y = ((X[:, 0] > 0) != (X[:, 1] > 0)).astype(int)
    model = Sequential(Linear(2, 16, rng), ReLU(), Linear(16, 2, rng))
    for _ in range(steps):
        loss, g = softmax_ce(model.forward(X), y)
        model.backward(g)
        for p, dp in model.params():
            p -= lr * dp
    return np.mean(model.forward(X).argmax(axis=1) == y)
--- solution
import numpy as np

class Linear:
    def __init__(self, n_in, n_out, rng):
        self.W = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))
        self.b = np.zeros(n_out)
    def forward(self, x):
        self.x = x
        return x @ self.W + self.b
    def backward(self, g):
        self.dW = self.x.T @ g
        self.db = g.sum(axis=0)
        return g @ self.W.T
    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]

class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask
    def backward(self, g):
        return g * self.mask
    def params(self):
        return []

class Sequential:
    def __init__(self, *layers):
        self.layers = layers
    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x
    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g
    def params(self):
        return [p for layer in self.layers for p in layer.params()]

def softmax_ce(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    loss = -np.mean(np.log(p[np.arange(len(y)), y]))
    g = p.copy()
    g[np.arange(len(y)), y] -= 1
    return loss, g / len(y)

def train_xor(steps=1500, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (256, 2))
    y = ((X[:, 0] > 0) != (X[:, 1] > 0)).astype(int)
    model = Sequential(Linear(2, 16, rng), ReLU(), Linear(16, 2, rng))
    for _ in range(steps):
        loss, g = softmax_ce(model.forward(X), y)
        model.backward(g)
        for p, dp in model.params():
            p -= lr * dp
    return np.mean(model.forward(X).argmax(axis=1) == y)
--- tests
import numpy as np
rng = np.random.default_rng(1)
lin = Linear(3, 2, rng)
x = rng.normal(size=(4, 3))
g = rng.normal(size=(4, 2))
lin.forward(x)
dx = lin.backward(g)
assert np.allclose(lin.dW, x.T @ g) and np.allclose(lin.db, g.sum(0)) and np.allclose(dx, g @ lin.W.T), "Linear.backward: dW = xᵀg, db = Σg, dx = gWᵀ"
relu = ReLU()
out = relu.forward(np.array([[-1.0, 2.0]]))
assert np.allclose(out, [[0, 2]]) and np.allclose(relu.backward(np.array([[5.0, 5.0]])), [[0, 5]]), "ReLU passes gradient only where its input was positive"
acc = train_xor()
assert acc > 0.95, f"The network should learn XOR (training accuracy {acc:.2f})"
--- hint
`Linear.backward`: `dW = x.T @ g`, `db = g.sum(0)`, return `g @ W.T`. `ReLU` caches the mask `x > 0`. `Sequential.backward` loops over `reversed(self.layers)`.
:::

:::quiz
Q: In what order does a Sequential container call its layers' backward methods?
+ From the last layer to the first
- The same order as forward, from the first to the last
- In parallel
E: Each layer needs the gradient of the loss with respect to its output, which the layer above computes.

Q: What must a layer remember during forward so it can compute gradients later?
+ The inputs (or other intermediates) its local derivatives depend on
- Nothing; backward only needs the weights
- The loss value
E: For a linear layer, ∂L/∂W = xᵀg needs the input x.

Q: Which component should know nothing about the model's architecture?
+ The optimiser
- The model
- The loss's gradient
E: The optimiser updates whatever parameters and gradients it's given. That's why optimisers are interchangeable.

Q: What is the gradient of the mean softmax cross-entropy with respect to the logits?
+ (probabilities − one-hot labels) / batch size
- The softmax probabilities, divided by the batch size
- The one-hot labels minus 1, divided by the batch size
E: The same "prediction minus target" form as logistic regression.
:::
