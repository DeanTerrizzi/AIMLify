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
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s : s + block_size] for s in starts])
    y = np.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x, y


def lr_at(step, max_lr, min_lr, warmup, total):
    """Linear warm-up from max_lr/warmup to max_lr over `warmup` steps, then cosine decay to min_lr at `total`."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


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
        opt.lr = lr_at(step, config['max_lr'], config['min_lr'], config['warmup'], steps)
        x, y = get_batch(train_data, config['batch_size'], config['block_size'], rng)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        clip_grad_norm(model.parameters(), config['grad_clip'])
        opt.step()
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
