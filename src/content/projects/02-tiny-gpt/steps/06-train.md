---
id: train
title: Train it on Shakespeare
file: train.py
kind: run
run: train.py
xp: 120
minutes: 60
timeout: 1800
---
--- prompt
Everything is in place. `train.py` loads about 300,000 characters of Shakespeare, tokenizes them by character, holds out the last 10% for validation, and trains your GPT: about **65,000 parameters**, 1,000 steps of 16 random 64-character windows. Write the three missing pieces.

**`get_batch(data, batch_size, block_size, rng)`**: pick `batch_size` random start positions, take a window of `block_size` tokens from each as the input `x`, and the same window **shifted one to the right** as the targets `y`. So at every position the model learns to predict the next character. Every window must fit inside `data`.

**`lr_at(step, max_lr, min_lr, warmup, total)`**, a learning-rate schedule that many transformers are trained with:

- **Warm-up**: rise linearly, `max_lr · (step + 1) / warmup`, for the first `warmup` steps. Adam's early updates are noisy, and a gentle start stops them from wrecking the fresh weights.
- **Cosine decay**: afterwards, with `progress = (step − warmup) / (total − warmup)` (capped at 1), use `min_lr + ½(max_lr − min_lr)(1 + cos(π · progress))`. That glides from `max_lr` down to `min_lr`.

**The training step** inside `train()`, once per step: set `opt.lr` from the schedule, get a batch, compute the loss, zero the gradients, call `backward()`, **clip** the gradient norm to `config['grad_clip']` (from your optimiser module), and step. Evaluation, logging and saving are written for you.

Press **Run train.py** and watch it learn. It takes about **3 to 4 minutes** on a computer, longer on a phone: keep the app open. The validation loss should fall from about 4.2 (a uniform guess over 62 characters, $\ln 62 \approx 4.13$) to about **1.9**, and the samples in `results/samples.txt` should turn from noise into something that looks like a play: names, line breaks, invented archaic words. A GPT of your own, on a deep-learning library of your own.

--- starter
"""Train a tiny GPT on Shakespeare, using my own minigrad library.

    python train.py      # a few minutes; writes results/
"""
import json
import math
import os
import time

import numpy as np

import minigrad as mg
from minigrad.optim import Adam, clip_grad_norm
from tinygpt import GPT, CharTokenizer, generate

QUICK = os.environ.get('AIML_QUICK') == '1'  # a shorter run for automated checks

CONFIG = {
    'block_size': 64,
    'n_embd': 48,
    'n_head': 4,
    'n_layer': 2,
    'batch_size': 16,
    'steps': 80 if QUICK else 1000,
    'max_lr': 4e-3,
    'min_lr': 4e-4,
    'warmup': 10 if QUICK else 50,
    'weight_decay': 0.01,
    'grad_clip': 1.0,
    'eval_every': 20 if QUICK else 100,
    'eval_batches': 8,
    'seed': 0,
}


def load_text(path='data/shakespeare.txt'):
    with open(path, encoding='utf-8') as f:
        return f.read()


def get_batch(data, batch_size, block_size, rng):
    """Random windows of the token array: inputs x and targets y, where y is x shifted left by one."""
    # TODO
    raise NotImplementedError('get_batch')


def lr_at(step, max_lr, min_lr, warmup, total):
    """Linear warm-up from max_lr/warmup to max_lr over `warmup` steps, then cosine decay to min_lr at `total`."""
    # TODO
    raise NotImplementedError('lr_at')


def estimate_loss(model, data, config, seed=1234):
    """Mean loss over the same `eval_batches` random batches every time (so evaluations are comparable)."""
    rng = np.random.default_rng(seed)
    losses = []
    with mg.no_grad():
        for _ in range(config['eval_batches']):
            x, y = get_batch(data, config['batch_size'], config['block_size'], rng)
            losses.append(model(x, y)[1].item())
    return float(np.mean(losses))


def train(config=CONFIG, log=print):
    """Returns (model, tokenizer, history, metrics)."""
    text = load_text()
    tok = CharTokenizer(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    model = GPT(tok.vocab_size, config['block_size'], config['n_embd'], config['n_head'], config['n_layer'], seed=config['seed'])
    opt = Adam(model.parameters(), lr=config['max_lr'], betas=(0.9, 0.99), weight_decay=config['weight_decay'])
    rng = np.random.default_rng(config['seed'])
    initial_val = estimate_loss(model, val_data, config)
    history = {'step': [0], 'train_loss': [estimate_loss(model, train_data, config)], 'val_loss': [initial_val]}
    log(f'{model.num_parameters():,} parameters, vocabulary of {tok.vocab_size} characters. Initial validation loss {initial_val:.3f}')
    start = time.time()
    steps = config['steps']
    for step in range(steps):
        # TODO: set opt.lr, get a training batch, forward, zero_grad, backward, clip the gradient norm, step
        raise NotImplementedError('the training step')
        if (step + 1) % config['eval_every'] == 0 or step + 1 == steps:
            train_loss = estimate_loss(model, train_data, config)
            val_loss = estimate_loss(model, val_data, config)
            history['step'].append(step + 1)
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            log(f'step {step + 1:4d}/{steps}  lr {opt.lr:.5f}  train {train_loss:.3f}  val {val_loss:.3f}  ({time.time() - start:.0f} s)')
    metrics = {
        'initial_val_loss': initial_val,
        'final_val_loss': history['val_loss'][-1],
        'final_train_loss': history['train_loss'][-1],
        'steps': steps,
        'parameters': model.num_parameters(),
        'vocab_size': tok.vocab_size,
        'tokens_seen': steps * config['batch_size'] * config['block_size'],
        'quick': QUICK,
        'config': config,
    }
    return model, tok, history, metrics


def plot(history, path, vocab_size):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(history['step'], history['train_loss'], marker='o', label='train')
    ax.plot(history['step'], history['val_loss'], marker='o', label='validation')
    ax.axhline(math.log(vocab_size), color='grey', linestyle=':', label='uniform guess')
    ax.set_xlabel('training step')
    ax.set_ylabel('cross-entropy (nats per character)')
    ax.set_title('Tiny GPT on Shakespeare')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    os.makedirs('results', exist_ok=True)
    start = time.time()
    model, tok, history, metrics = train()
    metrics['seconds'] = round(time.time() - start, 1)
    model.save('results/model.npz')
    with open('results/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    plot(history, 'results/loss_curve.png', tok.vocab_size)
    prompt = np.array([tok.encode('ROMEO:\n')])
    samples = [tok.decode(generate(model, prompt, 300, temperature=0.8, top_k=20, seed=s)[0]) for s in range(3)]
    with open('results/samples.txt', 'w', encoding='utf-8') as f:
        f.write('\n\n-----\n\n'.join(samples) + '\n')
    print(f"\nValidation loss {metrics['initial_val_loss']:.2f} → {metrics['final_val_loss']:.2f} in {metrics['seconds']} s. A sample:\n")
    print(samples[0])


if __name__ == '__main__':
    main()

--- hint
`get_batch`: `starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)`, then `x = np.stack([data[s:s + block_size] for s in starts])` and `y` uses `data[s + 1:s + block_size + 1]`. The upper bound keeps the shifted window inside the array.

--- hint
`lr_at`: during warm-up (`step < warmup`) return `max_lr * (step + 1) / warmup`. Otherwise compute `progress = min(1.0, (step - warmup) / max(1, total - warmup))` and plug it into the cosine formula with `math.cos(math.pi * progress)`.

--- hint
The training step: `opt.lr = lr_at(step, config['max_lr'], config['min_lr'], config['warmup'], steps)`, then `x, y = get_batch(train_data, config['batch_size'], config['block_size'], rng)`, `_, loss = model(x, y)`, `opt.zero_grad()`, `loss.backward()`, `clip_grad_norm(model.parameters(), config['grad_clip'])` and `opt.step()`. Delete the `raise` line.

--- tests
import json
import math
import os

import numpy as np
import pytest

from tinygpt import GPT, CharTokenizer
from train import CONFIG, estimate_loss, get_batch, load_text, lr_at, train

RESULTS = 'results/metrics.json'


def test_batches_are_windows_shifted_by_one():
    data = np.arange(100)
    x, y = get_batch(data, 4, 8, np.random.default_rng(0))
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert np.array_equal(y, x + 1), 'targets are the inputs shifted one position to the right'
    assert y.max() <= 99
    xs = np.concatenate([get_batch(data, 16, 8, np.random.default_rng(s))[0][:, 0] for s in range(30)])
    assert xs.min() >= 0 and xs.max() <= 100 - 8 - 1 and len(set(xs.tolist())) > 30, 'start positions should be random and stay in range'


def test_learning_rate_warms_up_then_decays():
    values = [lr_at(s, 1.0, 0.1, 10, 100) for s in range(101)]
    assert np.isclose(values[0], 0.1) and np.isclose(values[9], 1.0)
    assert all(a < b for a, b in zip(values[:9], values[1:10])), 'warm-up should rise linearly'
    assert all(a >= b for a, b in zip(values[10:], values[11:])), 'after warm-up the rate should only fall'
    assert np.isclose(lr_at(55, 1.0, 0.1, 10, 100), 0.55), 'halfway through the decay: min + (max - min) / 2'
    assert np.isclose(values[100], 0.1) and np.isclose(lr_at(500, 1.0, 0.1, 10, 100), 0.1)


def test_a_short_run_learns():
    config = dict(CONFIG, steps=30, eval_every=15, warmup=5, eval_batches=2)
    _, _, history, metrics = train(config, log=lambda *a, **k: None)
    assert metrics['final_val_loss'] < metrics['initial_val_loss'] - 0.5, 'thirty steps should already cut the loss'
    assert history['step'] == [0, 15, 30]


def _metrics():
    if not os.path.exists(RESULTS):
        pytest.fail('No results yet: press "Run train.py", then run the tests again.')
    with open(RESULTS) as f:
        return json.load(f)


def test_your_training_run():
    m = _metrics()
    assert abs(m['initial_val_loss'] - math.log(m['vocab_size'])) < 0.4
    if m['quick']:
        assert m['final_val_loss'] < m['initial_val_loss'] - 1.0
    else:
        assert m['steps'] >= 1000 and m['final_val_loss'] < 2.3, f"final validation loss {m['final_val_loss']:.2f} should be below 2.3"


def test_samples_were_written():
    assert os.path.exists('results/samples.txt'), 'run train.py to generate samples'
    text = open('results/samples.txt', encoding='utf-8').read()
    assert text.count('ROMEO:') >= 3 and len(text) > 600


def test_the_saved_model_reloads():
    m = _metrics()
    cfg = m['config']
    text = load_text()
    tok = CharTokenizer(text)
    model = GPT(tok.vocab_size, cfg['block_size'], cfg['n_embd'], cfg['n_head'], cfg['n_layer']).load('results/model.npz')
    data = np.array(tok.encode(text))
    loss = estimate_loss(model, data[int(0.9 * len(data)) :], cfg)
    assert abs(loss - m['final_val_loss']) < 1e-6, 'the saved weights should reproduce the final validation loss'
