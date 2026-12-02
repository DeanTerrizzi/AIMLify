---
id: sample
title: Generating text
file: tinygpt/sample.py
xp: 60
minutes: 40
---
--- prompt
A trained GPT gives you a probability for every possible next character. **Generation** is a loop: predict, pick one, append it, repeat. *How* you pick shapes what comes out.

Write **`generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, seed=None)`**. `idx` is a `(B, T)` integer array of prompts; return it with `max_new_tokens` new columns. On each step:

1. **Crop the context** to the last `model.block_size` tokens: the model can't read more than it was built for.
2. Run the model under `no_grad()` and keep only the logits at the **last** position, `logits.data[:, -1, :]`.
3. **Temperature 0** means greedy: take the `argmax`. Otherwise, divide the logits by `temperature`. Below 1 sharpens the distribution (safer, more repetitive); above 1 flattens it (more surprising, more typos).
4. **Top-k**: if `top_k` is set, give every logit below the k-th largest a score of $-\infty$, so only the k most likely characters can be chosen. It's a cheap way to cut off the long tail of nonsense.
5. Softmax (stably: subtract the max) and **sample** one id per row with a NumPy random generator made from `seed`. The same seed must always give the same text.

The tests use a fake "model" with fixed logits, so they can check your sampling exactly: greedy picks, top-k never strays outside the top k, and samples follow the probabilities.

--- starter
"""Generating text one token at a time, with temperature and top-k sampling."""
import numpy as np

from minigrad import no_grad


def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, seed=None):
    """Extend each row of idx (B, T integer ids) by max_new_tokens sampled tokens.
    temperature 0 means greedy (always the most likely token)."""
    rng = np.random.default_rng(seed)
    idx = np.array(idx, dtype=np.int64)
    # TODO
    raise NotImplementedError('generate')

--- hint
The loop body starts: `context = idx[:, -model.block_size:]`, then `with no_grad(): logits, _ = model(context)`, then `logits = logits.data[:, -1, :]`. Finish with `idx = np.concatenate([idx, next_ids[:, None]], axis=1)`.

--- hint
Top-k: `kth = np.sort(logits, axis=-1)[:, -top_k][:, None]`, then `logits = np.where(logits < kth, -np.inf, logits)`. `exp(-inf)` is exactly 0, so those tokens can never be sampled.

--- hint
Sampling: `probs = np.exp(logits - logits.max(axis=-1, keepdims=True))`, normalise each row, then `next_ids = np.array([rng.choice(len(p), p=p) for p in probs])`.

--- tests
import numpy as np

from minigrad import Tensor
from tinygpt.model import GPT
from tinygpt.sample import generate


class FakeModel:
    """Predicts from fixed logits, and checks the context never exceeds block_size."""

    def __init__(self, logits, block_size=4):
        self.logits = np.array(logits, dtype=float)
        self.block_size = block_size

    def __call__(self, idx, targets=None):
        assert idx.shape[1] <= self.block_size, 'crop the context to the last block_size tokens'
        B, T = idx.shape
        return Tensor(np.broadcast_to(self.logits, (B, T, len(self.logits))).copy()), None


def test_shape_and_prompt_are_kept():
    out = generate(FakeModel([0.0, 5.0, 0.0]), np.array([[2, 2]]), 6, temperature=0)
    assert out.shape == (1, 8) and out[0, :2].tolist() == [2, 2]


def test_temperature_zero_is_greedy():
    out = generate(FakeModel([0.0, 5.0, 4.9]), np.zeros((3, 1), dtype=int), 7, temperature=0)
    assert np.all(out[:, 1:] == 1)


def test_top_k_one_is_greedy():
    out = generate(FakeModel([1.0, 3.0, 2.0]), np.zeros((2, 1), dtype=int), 10, temperature=1.0, top_k=1, seed=0)
    assert np.all(out[:, 1:] == 1)


def test_top_k_never_samples_outside_the_top_k():
    out = generate(FakeModel([5.0, 4.9, 4.8, 0.0, -1.0]), np.zeros((4, 1), dtype=int), 60, temperature=1.0, top_k=3, seed=1)
    assert set(np.unique(out[:, 1:]).tolist()) <= {0, 1, 2}


def test_samples_follow_the_probabilities():
    out = generate(FakeModel(np.log([0.7, 0.2, 0.1])), np.zeros((1, 1), dtype=int), 3000, temperature=1.0, seed=0)
    freq = np.bincount(out[0, 1:], minlength=3) / 3000
    assert np.allclose(freq, [0.7, 0.2, 0.1], atol=0.03), f'sampled frequencies {freq.round(3)} should match the probabilities'


def test_seeds_make_sampling_reproducible():
    fake = FakeModel([1.0, 1.0, 1.0, 1.0])
    a = generate(fake, np.zeros((2, 1), dtype=int), 20, seed=3)
    b = generate(fake, np.zeros((2, 1), dtype=int), 20, seed=3)
    c = generate(fake, np.zeros((2, 1), dtype=int), 20, seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_works_with_a_real_gpt():
    model = GPT(10, 6, 16, 2, 1, seed=0)
    out = generate(model, np.zeros((2, 1), dtype=int), 12, temperature=0.8, top_k=5, seed=0)
    assert out.shape == (2, 13) and out.min() >= 0 and out.max() < 10
