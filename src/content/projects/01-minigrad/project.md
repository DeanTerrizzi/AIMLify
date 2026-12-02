---
id: minigrad
title: Your own PyTorch
tagline: Build a deep-learning library from scratch, with tensors that work out their own gradients, layers and optimisers, then train it to read handwritten digits.
icon: Cpu
gradient: from-orange-400 to-rose-500
hours: 8
roles: ml-engineer, researcher, infra
repo: minigrad
added: 0.2.0
---
PyTorch, JAX and TensorFlow all rest on one idea: **automatic differentiation**. In this project you build it yourself, in about 600 lines of Python and NumPy, and then use it to train a real model.

You'll write:

- a `Tensor` that records how it was made, with a `backward()` that applies the chain rule through any computation;
- the operations deep learning needs: batched matrix multiplication, softmax, cross-entropy, indexing and more, each checked against finite differences;
- `Module`, `Linear` and `Sequential`, with parameter discovery and saving and loading;
- SGD with momentum and Adam (AdamW), plus gradient clipping;
- a data loader and an honest train/validation/test workflow.

At the end, a network built entirely on your library learns to read handwritten digits, and it should beat 95% test accuracy.

**Why it impresses.** "Implement backpropagation" is a staple of ML interviews, and a from-scratch autograd engine with tests is a well-known portfolio signal: it shows you understand what the framework does for you, which is what lets you debug it when it doesn't. It also pays off straight away: **Tiny GPT**, the next project, runs on the library you build here.

:::writeup
id: overview
title: What I built
words: 40
--- prompt
A few sentences for the top of your README: what is your library, what can it do, and what did you train with it? Write for a busy reviewer who will spend 30 seconds deciding whether to read on.
:::

:::writeup
id: design
title: How it works
words: 80
--- prompt
Explain how `backward()` computes gradients, as if to an engineer who has used PyTorch but never looked inside it. Cover the graph, the topological order and the chain rule, then **one tricky detail** you had to get right: broadcasting, repeated indices, numerical stability, or something else that bit you.
:::

:::writeup
id: results
title: Results
words: 30
--- prompt
What test accuracy did your network reach, and how long did training take? What does the loss curve show: did validation loss track training loss, or start to diverge? Anything surprising?
:::

:::writeup
id: next
title: What I'd do next
words: 25
--- prompt
With another week, what would you add or change? For example: convolutions, a learning-rate schedule, GPU arrays with CuPy, more datasets, or speed-ups. A short list is fine.
:::
