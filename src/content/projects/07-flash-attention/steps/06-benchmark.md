---
id: benchmark
title: Measure and predict
file: benchmark.py
kind: run
run: benchmark.py
xp: 70
minutes: 30
timeout: 900
---
--- prompt
`benchmark.py` puts everything together. Write its two missing functions:

1. **`measure(s, d=D, sram=SRAM, causal=False, seed=0)`**.
   - Draw `Q`, `K`, `V` and `dO` of shape `(s, d)`, in that order, from `np.random.default_rng(seed).normal`.
   - Choose the tile size with `choose_block(sram, d)`.
   - With a fresh `Memory` each time, run `standard_forward`, then `flash_forward`, then `flash_backward` (square tiles, the same `causal`), and record each one's `traffic`.
   - Return a dict with `'s'`, `'block'`, `'standard'`, `'forward'`, `'backward'`, `'model'` (`flash_traffic` for the same settings) and `'error'`: the largest absolute difference between your output and gradients and those of `attention` and `attention_backward`.
2. **`predict(gpu, lengths=PREDICT, d=D, causal=False, heads=HEADS)`**. For each length, the `roofline` times of the standard and FlashAttention forward passes for `heads` heads at once: multiply both the `flops` and the traffic by `heads`.
   - FlashAttention uses tiles of `choose_block(gpu['sram'] // 2, d)`, because an fp16 element takes 2 bytes, and does `flops(s, d, block, block, causal)` operations.
   - Standard attention computes every score, masked or not.
   - Return `[{'s', 'standard', 'flash', 'speedup'}, ...]`.

Press **Run benchmark.py**. It measures five lengths and five sizes of on-chip memory, predicts speed-ups on a T4, an A100 and an H100, and finds the best number of chunks for decoding. It takes about twenty seconds.

Before you look, predict three things:

- Does FlashAttention's traffic grow with $s$ or with $s^2$?
- The FlashAttention paper proves that its traffic falls in proportion to $1/M$, where $M$ is the size of the on-chip memory. Will square tiles do as well?
- On which GPU will splitting the cache help least?
--- starter
"""Measure the kernels' memory traffic, check it against the model, and predict what it means on real GPUs.

    python benchmark.py    # about five seconds (twenty in the browser); writes results/results.json,
                           # results/report.md and results/flash.png
"""
import json
import os

import numpy as np

from flash import (GPUS, Memory, attention, attention_backward, choose_block, decode_time, flash_backward,
                   flash_forward, flash_traffic, roofline, split_decode, standard_forward, standard_traffic)

QUICK = os.environ.get('AIML_QUICK') == '1'  # smaller sizes for automated checks
D = 64  # the head dimension
SRAM = 32 * 1024  # on-chip elements for one block's tiles: a T4's 64 KB of shared memory, in fp16
LENGTHS = [128, 256, 512] if QUICK else [128, 256, 512, 1024, 2048]
SWEEP = [16384, 32768, 65536, 131072, 262144]  # on-chip memory sizes to try, in elements
SWEEP_LENGTH = 512 if QUICK else 1024
PREDICT = [512, 1024, 2048, 4096, 8192, 16384, 32768]
HEADS = 64  # predictions are for a batch of 4 sequences with 16 heads each
DECODE = {'batch': 1, 'heads': 32, 'length': 32768, 'd': 128}  # one long conversation, generating a token
MOST_SPLITS = 64


def flops(s, d, block_q=None, block_k=None, causal=False):
    """Operations in attention's two matrix multiplications, counting a multiply-add as 2. Without block sizes,
    every score is computed, as standard attention does even when most are masked. With them, only the tiles that
    flash_forward loads are counted."""
    if block_q is None:
        return 4 * s * s * d
    total = 0
    for i in range(0, s, block_q):
        rows = min(block_q, s - i)
        keys = min(s, -(-(i + rows) // block_k) * block_k) if causal else s
        total += rows * keys
    return 4 * d * total


def measure(s, d=D, sram=SRAM, causal=False, seed=0):
    """Run the standard kernel and both FlashAttention kernels on random inputs of length s, and count their
    traffic (see the step's instructions). Returns {'s', 'block', 'standard', 'forward', 'backward', 'model',
    'error'}."""
    # TODO
    raise NotImplementedError('measure')


def predict(gpu, lengths=PREDICT, d=D, causal=False, heads=HEADS):
    """Roofline times of the standard and FlashAttention forward passes on `gpu`, for `heads` heads at once, at
    each length (see the step's instructions). Returns [{'s', 'standard', 'flash', 'speedup'}, ...], with times in
    seconds."""
    # TODO
    raise NotImplementedError('predict')


def slope(x, y):
    """The slope of log y against log x: the power p in y ∝ x^p."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def decoding(gpu, setting=DECODE, most=MOST_SPLITS):
    """Predicted decoding times for 1 to `most` chunks, the best number of chunks, and its speed-up over one."""
    times = [decode_time(setting['batch'], setting['heads'], setting['length'], setting['d'], c, gpu)
             for c in range(1, most + 1)]
    best = int(np.argmin(times)) + 1
    return {'times': times, 'best': best, 'speedup': times[0] / times[best - 1]}


def report(results):
    d, block = results['d'], results['block']
    lines = [
        f"One attention head with d = {d}. FlashAttention used square tiles of {block} rows, the largest whose working "
        f"set fits in {results['sram']:,} elements: a T4's 64 KB of shared memory, in fp16. Traffic counts the elements "
        f"moved between HBM and the chip.",
        '',
        '| Length | Standard | Flash forward | Model | Standard ÷ flash | Flash backward | Causal forward | Largest error |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for r, c in zip(results['lengths'], results['causal']):
        lines.append(f"| {r['s']:,} | {r['standard']:,} | {r['forward']:,} | {r['model']:,} | "
                     f"{r['standard'] / r['forward']:.1f} | {r['backward']:,} | {c['forward']:,} | "
                     f"{max(r['error'], c['error']):.1e} |")
    lines += ['', f"More on-chip memory allows bigger tiles. At length {results['sweep_length']:,}:", '',
              '| On-chip memory (fp16) | Tile | Flash forward | Flash backward |', '|---|---|---|---|']
    for r in results['sweep']:
        lines.append(f"| {2 * r['sram'] // 1024} KB | {r['block']} | {r['forward']:,} | {r['backward']:,} |")
    lines += ['', f"Predicted speed-up of the forward pass over unfused attention, from a roofline model: {HEADS} heads in "
              f"fp16, with tiles as large as each GPU's shared memory allows. Real kernels also spend time on the "
              f"exponentials and other work the model leaves out, so treat these as upper bounds.", '',
              '| GPU | Tile | 1,024 tokens | 4,096 | 16,384 | 16,384, causal |', '|---|---|---|---|---|---|']
    for name, gpu in GPUS.items():
        found = results['predictions'][name]
        at = lambda kind, s: next(r['speedup'] for r in found[kind] if r['s'] == s)
        lines.append(f"| {name} | {choose_block(gpu['sram'] // 2, d)} | {at('full', 1024):.1f}× | {at('full', 4096):.1f}× | "
                     f"{at('full', 16384):.1f}× | {at('causal', 16384):.1f}× |")
    ds = results['decode_setting']
    lines += ['', f"Decoding one token for {ds['batch']} sequence with {ds['heads']} heads and a {ds['length']:,}-token "
              f"cache (d = {ds['d']}). Splitting the cache gives every SM work. Split decoding matched unsplit attention "
              f"to within {results['decode_error']:.1e}.", '',
              '| GPU | SMs | Best number of chunks | Predicted speed-up |', '|---|---|---|---|']
    for name, gpu in GPUS.items():
        found = results['decoding'][name]
        lines.append(f"| {name} | {gpu['sms']} | {found['best']} | {found['speedup']:.2f}× |")
    return '\n'.join(lines) + '\n'


def plot(results, path='results/flash.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    d, block = results['d'], results['block']
    rows, causal = results['lengths'], results['causal']
    fig, (traffic, sizes, decode) = plt.subplots(1, 3, figsize=(15, 4.4))
    s = [r['s'] for r in rows]
    fine = np.unique(np.geomspace(s[0], s[-1], 60).astype(int))
    traffic.plot(fine, [standard_traffic(x, d) for x in fine], '-', color='#555555', lw=1)
    traffic.plot(s, [r['standard'] for r in rows], 'o', color='#555555', label='standard')
    traffic.plot(fine, [flash_traffic(x, d, block, block) for x in fine], '-', color='C0', lw=1)
    traffic.plot(s, [r['forward'] for r in rows], 'o', color='C0', label='flash forward')
    traffic.plot(s, [r['forward'] for r in causal], 'o', color='C0', mfc='white', label='flash forward, causal')
    traffic.plot(s, [r['backward'] for r in rows], '^', color='C1', label='flash backward')
    traffic.set(xscale='log', yscale='log', xlabel='sequence length', ylabel='elements moved, one head',
                title=f'Measured (points) and modelled (lines), d = {d}')
    traffic.minorticks_off()
    traffic.set_xticks(s, [f'{x:,}' for x in s])
    traffic.legend(fontsize=8)
    sweep = results['sweep']
    kb = [2 * r['sram'] / 1024 for r in sweep]
    sizes.plot(kb, [r['forward'] for r in sweep], 'o-', color='C0', label='flash forward')
    sizes.plot(kb, [r['backward'] for r in sweep], '^-', color='C1', label='flash backward')
    for x, r in zip(kb, sweep):
        sizes.annotate(f"{r['block']}", (x, r['forward']), textcoords='offset points', xytext=(0, 7), ha='center',
                       fontsize=8, color='C0')
    sizes.set(xscale='log', yscale='log', xlabel='on-chip memory per block (KB, fp16)', ylabel='elements moved',
              title=f"Bigger tiles move less (s = {results['sweep_length']:,}; labels: tile size)")
    sizes.minorticks_off()
    sizes.set_xticks(kb, [f'{x:g}' for x in kb])
    sizes.legend(fontsize=8)
    for (name, found), color in zip(results['decoding'].items(), ['C2', 'C3', 'C4']):
        times = found['times']
        decode.plot(range(1, len(times) + 1), [times[0] / t for t in times], color=color,
                    label=f"{name}, {GPUS[name]['sms']} SMs")
    ds = results['decode_setting']
    decode.set(xlabel='chunks the cache is split into', ylabel='predicted speed-up over one chunk',
               title=f"Decoding: {ds['heads']} heads, {ds['length']:,}-token cache")
    decode.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs('results', exist_ok=True)
    lengths, causal = [], []
    for s in LENGTHS:
        lengths.append(measure(s))
        causal.append(measure(s, causal=True))
        r = lengths[-1]
        print(f"s = {s:5,}  standard {r['standard']:>12,}  flash forward {r['forward']:>11,}  "
              f"backward {r['backward']:>11,}  causal forward {causal[-1]['forward']:>11,}  error {r['error']:.1e}")
    sweep = [{**measure(SWEEP_LENGTH, sram=sram), 'sram': sram} for sram in SWEEP]
    predictions = {name: {'full': predict(gpu), 'causal': predict(gpu, causal=True)} for name, gpu in GPUS.items()}
    decodes = {name: decoding(gpu) for name, gpu in GPUS.items()}
    rng = np.random.default_rng(1)
    q, K, V = rng.normal(size=128), rng.normal(size=(5000, 128)), rng.normal(size=(5000, 128))
    exact = attention(q[None, :], K, V)[0][0]
    decode_error = max(float(np.abs(split_decode(q, K, V, c) - exact).max()) for c in (1, 2, 7, 64))
    at = lambda name, s: next(r['speedup'] for r in predictions[name]['full'] if r['s'] == s)
    longest = PREDICT[-1]
    error = max(r['error'] for r in lengths + causal + sweep)
    results = {
        'd': D, 'sram': SRAM, 'block': choose_block(SRAM, D), 'lengths': lengths, 'causal': causal,
        'sweep_length': SWEEP_LENGTH, 'sweep': sweep, 'predictions': predictions, 'decoding': decodes,
        'decode_setting': DECODE, 'decode_error': decode_error, 'quick': QUICK,
        'headline': {
            'error': error,
            'digits': int(np.floor(-np.log10(error))),  # decimal places of agreement with the reference
            'longest': LENGTHS[-1],
            'ratio': lengths[-1]['standard'] / lengths[-1]['forward'],
            'saving': 1 - lengths[-1]['forward'] / lengths[-1]['standard'],
            'length_slope': slope(LENGTHS, [r['forward'] for r in lengths]),
            'sram_slope': slope(SWEEP, [r['forward'] for r in sweep]),
            'causal_saving': 1 - causal[-1]['forward'] / lengths[-1]['forward'],
            'kept_length': longest, 'kept_standard': longest * longest, 'kept_gib': 2 * longest * longest / 2 ** 30,
            't4': at('T4', 4096), 'a100': at('A100', 4096), 'h100': at('H100', 4096),
            'decode_chunks': decodes['A100']['best'], 'decode_speedup': decodes['A100']['speedup'],
            't4_decode_speedup': decodes['T4']['speedup'],
        },
    }
    with open('results/results.json', 'w') as f:
        json.dump(results, f, indent=1)
    text = report(results)
    with open('results/report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    plot(results)
    print(text)


if __name__ == '__main__':
    main()
--- hint
In `measure`, create the tensors once, `tensors = [mem.tensor(x) for x in (Q, K, V)]`, and pass the forward pass's `O` and `L` straight to `flash_backward` with `mem.tensor(dO)`. Tensors don't belong to a particular `Memory`, so a fresh one for each kernel just restarts the count.
--- hint
For the error, compare `O.numpy()` with `attention(Q, K, V, causal)[0]`, and each of `g.numpy()` for your gradients with the matching array from `attention_backward(Q, K, V, dO, causal)`. In `predict`, the standard time is `roofline(heads * flops(s, d), heads * standard_traffic(s, d), gpu)`.
--- tests
import json
import os

import pytest

from benchmark import measure, predict
from flash import GPUS, choose_block, flash_traffic, roofline, standard_traffic


def test_measure_counts_every_kernel():
    row = measure(64, d=8, sram=4096)
    block = choose_block(4096, 8)
    assert row['s'] == 64 and row['block'] == block
    assert row['standard'] == standard_traffic(64, 8)
    assert row['forward'] == row['model'] == flash_traffic(64, 8, block, block)
    assert row['backward'] > row['forward'], 'the backward pass moves more'
    assert row['error'] < 1e-10


def test_measure_causal():
    full, causal = measure(64, d=8, sram=2048), measure(64, d=8, sram=2048, causal=True)
    assert causal['forward'] < full['forward'] and causal['backward'] < full['backward']
    assert causal['standard'] == full['standard'], 'the standard kernels move the masked scores too'
    assert causal['error'] < 1e-10


def test_predict_uses_the_roofline():
    gpu = GPUS['A100']
    rows = predict(gpu, [1024, 4096], d=64, heads=1)
    block = choose_block(gpu['sram'] // 2, 64)
    assert [r['s'] for r in rows] == [1024, 4096]
    work = 4 * 4096 ** 2 * 64
    assert rows[1]['standard'] == pytest.approx(roofline(work, standard_traffic(4096, 64), gpu))
    assert rows[1]['flash'] == pytest.approx(roofline(work, flash_traffic(4096, 64, block, block), gpu))
    assert rows[1]['speedup'] == pytest.approx(rows[1]['standard'] / rows[1]['flash'])
    causal = predict(gpu, [4096], d=64, heads=1, causal=True)[0]
    assert causal['standard'] == pytest.approx(rows[1]['standard']) and causal['flash'] < rows[1]['flash']


def test_results_tell_a_consistent_story():
    assert os.path.exists('results/results.json'), 'run benchmark.py first'
    with open('results/results.json') as f:
        results = json.load(f)
    rows = results['lengths']
    assert all(r['forward'] == r['model'] for r in rows), 'the model counts exactly what the kernel moves'
    assert all(r['error'] < 1e-9 for r in rows + results['causal'] + results['sweep'])
    assert all(r['forward'] < r['standard'] for r in rows)
    sweep = [r['forward'] for r in results['sweep']]
    assert all(b < a for a, b in zip(sweep, sweep[1:])), 'more on-chip memory, bigger tiles, less traffic'
    assert results['decoding']['A100']['best'] > 1
