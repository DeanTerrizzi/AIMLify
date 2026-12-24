---
id: tensors-autograd
title: Tensors and Autograd from Scratch
summary: Build a tiny automatic-differentiation engine. Every operation records how it was made, and one backward call fills in every gradient.
minutes: 25
xp: 90
tags: autograd, backpropagation, frameworks
---

PyTorch, JAX and TensorFlow all rest on the same trick: as your code runs, they record every operation into a graph, then walk that graph in reverse, applying the chain rule to compute every gradient. That's **reverse-mode automatic differentiation**. In PyTorch you start the walk with `loss.backward()`; in JAX you ask for it with `jax.grad`. Building a small version yourself is the fastest way to understand what frameworks do, and to debug them when gradients misbehave.

## The plan: a `Value` that remembers its parents

We'll make a class that wraps one number. The design follows Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd), a complete engine in about 100 lines that's well worth reading afterwards. Each `Value` remembers:

- `data`: the number itself;
- `grad`: $\partial L/\partial(\text{this value})$, filled in by `backward()`;
- `_prev`: the values it was computed from;
- `_backward`: a function that pushes this node's gradient to its parents.

Each operation creates a new `Value` and attaches a small closure that knows the **local derivative**:

```python
def __mul__(self, other):
    out = Value(self.data * other.data, (self, other))
    def _backward():
        self.grad += other.data * out.grad   # ∂(a·b)/∂a = b
        other.grad += self.data * out.grad   # ∂(a·b)/∂b = a
    out._backward = _backward
    return out
```

Notice the `+=`. A value used in several places receives gradient from every use, and the contributions **add up**. Using `=` is the classic autograd bug.

## Running it backwards

To compute all gradients of a final value $L$:

1. Sort the graph **topologically**, so every node comes after the nodes it depends on.
2. Set `L.grad = 1`, since $\partial L/\partial L = 1$.
3. Visit the nodes in **reverse** order, calling each `_backward()`.

By the time a node runs its `_backward`, every node that uses it has already contributed to its gradient. That's why the order matters.

:::widget backprop
:::

## From scalars to tensors

Real frameworks do the same thing with **tensors** (n-dimensional arrays) instead of single numbers, which makes each recorded operation a big, fast, vectorised kernel. The rules are the same; the local derivatives become matrix formulas, like $\partial L/\partial W = X^\top\,\partial L/\partial Z$ from the backpropagation lesson. Gradients of broadcast operations are summed over the broadcast dimensions, a detail that trips up anyone writing custom layers.

:::callout key What this explains about PyTorch
- `loss.backward()` runs the reverse pass you're about to build.
- Gradients **accumulate**, which is why training loops call `optimizer.zero_grad()` every step.
- `torch.no_grad()` stops recording the graph, saving memory at inference time.
- Tensors that require gradients keep their graph alive until `backward()` runs, which is one reason training uses far more memory than inference.
:::

:::exercise
id: forge-micrograd
title: A tiny autograd engine
--- prompt
Complete the `Value` class: implement `__add__`, `__mul__` and `tanh`, each creating a new `Value` whose `_backward` adds the right local gradient (times `out.grad`) to its inputs' `.grad`, and `backward()`, which topologically sorts the graph, sets the output's grad to 1 and calls every node's `_backward` in reverse order. Plain numbers should work as operands (wrap them in `Value`). `__radd__` and `__rmul__` are provided.
--- starter
import math

class Value:
    def __init__(self, data, _prev=()):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_prev)
        self._backward = lambda: None

    def __add__(self, other):
        return Value(self.data + (other.data if isinstance(other, Value) else other))

    def __mul__(self, other):
        return Value(self.data * (other.data if isinstance(other, Value) else other))

    def tanh(self):
        return Value(math.tanh(self.data))

    def backward(self):
        self.grad = 1.0

    __radd__ = lambda self, other: self + other
    __rmul__ = lambda self, other: self * other
--- solution
import math

class Value:
    def __init__(self, data, _prev=()):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_prev)
        self._backward = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def _backward():
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v._prev:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            v._backward()

    __radd__ = lambda self, other: self + other
    __rmul__ = lambda self, other: self * other
--- tests
import math
a, b = Value(2.0), Value(-3.0)
c = a * b + a
c.backward()
assert abs(c.data - (-4.0)) < 1e-12, "Forward: 2 × (−3) + 2 = −4"
assert abs(a.grad - (-2.0)) < 1e-12, "a is used twice, so its gradient is b + 1 = −2 (did you use += ?)"
assert abs(b.grad - 2.0) < 1e-12, "∂c/∂b = a = 2"
x1, x2, w1, w2, bias = Value(2.0), Value(0.0), Value(-3.0), Value(1.0), Value(6.8813735870195432)
n = (x1 * w1 + x2 * w2 + bias).tanh()
n.backward()
assert abs(n.data - 0.7071067811865476) < 1e-9, "A classic neuron: tanh(0.8813735870195432) = 0.7071"
assert abs(w1.grad - 1.0) < 1e-6 and abs(x1.grad - (-1.5)) < 1e-6, "∂n/∂w1 = x1·(1 − n²) = 1.0 and ∂n/∂x1 = w1·(1 − n²) = −1.5"
z = Value(3.0)
y = 2 * z + 1
y.backward()
assert abs(z.grad - 2.0) < 1e-12, "Plain numbers on the left work through __rmul__ and __radd__"
u = Value(1.0)
d = u * 2
g = (d + 1) * (d * 3)
g.backward()
assert abs(u.grad - 30.0) < 1e-9, "g = (2u + 1) × 6u, so the slope at 1 is 24 + 6 = 30: d is used twice, but its backward step must run only once"
v = Value(0.5)
h = 3 * v.tanh()
h.backward()
assert abs(v.grad - 3 * (1 - math.tanh(0.5) ** 2)) < 1e-9, "Multiply tanh's local slope by the gradient that arrives from above"
--- hint
In each operation, wrap plain numbers in `Value`, build `out` with its parents, and define `_backward` using `+=`. For `backward()`, do a depth-first search that appends each node after its parents, then walk the list in reverse.
:::

:::quiz
Q: In `c = a * b + a`, why must the backward functions use `+=` rather than `=`?
+ `a` is used twice, so two gradients add up
- `+=` is faster in Python, as it works in place
- `=` would make the gradient of `a` negative instead
E: Gradients from every use of a value add up; overwriting would keep only the last one.

Q: Why does backward() process nodes in reverse topological order?
+ So each gradient is complete before it's passed on
- Because Python lists are reversed by default, and the graph is stored in a list
- To minimise memory use
E: A node's gradient depends on every node that uses it, which all come later in the forward order.

Q: Why do PyTorch training loops call optimizer.zero_grad() every step?
+ Gradients add up across backward() calls
- It moves the model to the GPU at the start of a step
- It resets the learning rate to its starting value
E: Without it, each step would use the sum of all previous gradients.

Q: For y = tanh(x) with y = 0.5, what is dy/dx?
= 0.75
E: d tanh(x)/dx = 1 − tanh²(x) = 1 − 0.25 = 0.75.
:::
