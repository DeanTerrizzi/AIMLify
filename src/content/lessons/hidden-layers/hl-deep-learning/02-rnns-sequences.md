---
id: rnns-sequences
title: "Sequences: RNNs and LSTMs"
summary: Processing data one step at a time with a hidden state, why plain RNNs forget, how LSTM gates fix it, and why transformers replaced them.
minutes: 18
xp: 70
tags: rnn, lstm, sequences
---

Text, speech, sensor readings and user clickstreams are **sequences**: their order matters and their length varies. Before transformers, **recurrent neural networks** were the standard way to model them. They're still used in some streaming and on-device settings, and the problems they ran into explain why attention took over.

## The recurrent idea

An RNN reads a sequence one element at a time, carrying a **hidden state** $h_t$ that summarises everything seen so far:

$$h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b), \qquad \hat y_t = W_{hy}h_t.$$

The same weights are used at every time step, so the network handles any sequence length with a fixed number of parameters. To train it, unroll the loop over time and backpropagate through the unrolled graph: **backpropagation through time**.

## The memory problem

Gradients flowing back through many time steps get multiplied by $W_{hh}$ (and the tanh derivative) again and again. They vanish or explode exponentially, just like in very deep networks, because an unrolled RNN *is* a very deep network. In practice, plain RNNs struggle to connect information more than a few dozen steps apart. Clipping fixes exploding gradients; vanishing ones need a better architecture.

## LSTMs and GRUs

The **LSTM** (long short-term memory, 1997) adds a separate **cell state** $c_t$ that information can flow along almost unchanged, controlled by learned **gates** (sigmoid values between 0 and 1):

- the **forget gate** decides what to erase from the cell;
- the **input gate** decides what new information to write;
- the **output gate** decides what to expose as the hidden state.

The cell update is additive, $c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$, which gives gradients a protected path back through time, the same idea as residual connections. The **GRU** is a lighter variant with two gates. LSTMs powered machine translation, speech recognition and text generation through the mid-2010s.

## Why attention won

RNNs have two structural weaknesses:

1. **Sequential computation**: step $t$ needs step $t - 1$, so a sequence can't be processed in parallel, wasting GPUs.
2. **A bottleneck**: everything about the past must squeeze into one fixed-size state.

Attention, first added on top of RNNs for translation and then used alone in the transformer, lets every position look directly at every other position, in parallel. That's the subject of lesson 4. Some recent architectures (state-space models such as Mamba) revisit recurrence with designs that train in parallel and scale to very long sequences, so the recurrent idea isn't dead.

:::exercise
id: dl-rnn-forward
title: A vanilla RNN forward pass
--- prompt
Write `rnn_forward(X, Wxh, Whh, b, h0)` where `X` has shape `(T, d)` (one input vector per time step), `Wxh` is `(h, d)`, `Whh` is `(h, h)`, `b` is `(h,)` and `h0` is `(h,)`. Return an array of shape `(T, h)` holding every hidden state $h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b)$.
--- starter
import numpy as np

def rnn_forward(X, Wxh, Whh, b, h0):
    return np.zeros((len(X), len(h0)))
--- solution
import numpy as np

def rnn_forward(X, Wxh, Whh, b, h0):
    h = np.asarray(h0, dtype=float)
    out = []
    for x in np.asarray(X, dtype=float):
        h = np.tanh(Wxh @ x + Whh @ h + b)
        out.append(h)
    return np.array(out)
--- tests
import numpy as np
rng = np.random.default_rng(0)
T, d, h = 6, 3, 4
X = rng.normal(size=(T, d))
Wxh, Whh, b = rng.normal(size=(h, d)) * 0.5, rng.normal(size=(h, h)) * 0.5, rng.normal(size=h) * 0.1
H = rnn_forward(X, Wxh, Whh, b, np.zeros(h))
assert H.shape == (T, h), "One hidden state per time step"
assert np.allclose(H[0], np.tanh(Wxh @ X[0] + b)), "The first state starts from h0 = 0"
assert np.allclose(H[3], np.tanh(Wxh @ X[3] + Whh @ H[2] + b)), "Each state feeds the next"
H2 = rnn_forward(X, Wxh, np.zeros((h, h)), b, np.zeros(h))
assert np.allclose(H2[5], np.tanh(Wxh @ X[5] + b)), "With Whh = 0 there is no memory: each state depends only on its own input"
--- hint
Loop over the rows of `X`, updating `h = np.tanh(Wxh @ x + Whh @ h + b)` and collecting each `h`.
:::

:::quiz
Q: Why can an RNN process sequences of any length with a fixed number of parameters?
+ The same weights are reused at every time step
- It truncates every sequence to a fixed length
- It has a separate weight matrix for each position
E: Weight sharing across time is the recurrent idea.

Q: Why do plain RNNs struggle with long-range dependencies?
+ Gradients through many steps vanish or explode
- They cannot store numbers larger than one, so long sums are cut off
- They only see the last input
E: Backprop through time multiplies by the recurrent weights at every step. An unrolled RNN behaves like a very deep network.

Q: What gives the LSTM a protected path for gradients through time?
+ The additive update of its cell state
- Its use of ReLU activations at every step
- Dropout between time steps, which thins them
E: c_t = f ⊙ c_{t−1} + i ⊙ c̃ lets information (and gradients) flow with little shrinkage when the forget gate is near 1.

Q: Which RNN weaknesses did the transformer address? (Select all that apply.)
+ Sequential computation that can't be parallelised across time steps
+ Squeezing the whole past into one fixed-size state
- Having too few parameters
E: Attention processes all positions in parallel and lets each one look at every other directly.
:::
