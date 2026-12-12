---
id: effects
title: Effects and interactions
file: lab/effects.py
kind: code
xp: 60
minutes: 30
---
--- prompt
A **factorial** design trains every combination of the factors' levels, each with every seed. Three factors with two levels each make $2 \times 2 \times 2 = 8$ **cells**. One design answers many questions, because any two cells that differ in just one factor make a fair comparison. Write three functions in `lab/effects.py`:

1. **`cells(records, factors, metric)`** returns `(seeds, table)` from `run_all`'s records. `seeds` is the sorted list of their seeds. `table` maps each cell to a NumPy array of the metric (as floats), one value per seed in the order of `seeds`. A cell is a tuple of a record's levels in the order of `factors`: `record['config'][name]` for each factor name. Records can arrive in any order. If a cell has no record for one of the seeds, raise `ValueError` naming the cell and the seed: a missing run must never shift the later values onto the wrong seeds.
2. **`contrast(table, factors, factor, low, high, where=None)`**: the per-seed effect of changing `factor` from `low` to `high`. Pair every cell that has `factor` at `low` with the cell that differs only in having it at `high`, and average the pairs' differences. Averaged over all the other factors' levels, that's the **main effect**. `where`, a dict such as `{'lr': 0.25}`, keeps only the pairs at those levels, giving a **simple effect**: the effect at one level of another factor. Raise `ValueError` if no cell matches.
3. **`effect(table, factors, hypothesis)`** turns a hypothesis from your plan into per-seed values. A hypothesis has `'factor'`, `'from'` and `'to'`, and may have `'where'` and `'across'`. Without `'across'` it's `contrast(table, factors, factor, from, to, where)`. With `'across': [other, a, b]` it's an **interaction**: the same contrast with `other` held at `b`, minus the contrast with `other` held at `a`, both also under `where`. It measures how much one factor's effect changes when another factor changes.

When an interaction is large, a main effect averages over situations that differ, and may describe none of them. Report the simple effects instead.
--- starter
"""Effects in a factorial experiment, worked out seed by seed so that every comparison stays paired."""
import numpy as np


def cells(records, factors, metric):
    """(seeds, table) from a study's records.

    seeds is the sorted list of the records' seeds. table maps each cell, the tuple of a record's levels in the
    order of factors (record['config'][name] for each factor name), to a NumPy array of the metric (as floats), one
    value per seed in the order of seeds. Raises ValueError naming the cell and the seed if a cell lacks a seed."""
    # TODO
    raise NotImplementedError('cells')


def contrast(table, factors, factor, low, high, where=None):
    """Per-seed differences: the metric with `factor` at level high minus the metric with it at level low.

    Each cell with factor at low (and matching every factor: level pair in `where`) is paired with the cell that
    differs only in having factor at high. The result is the average of those differences over the pairs: an array
    with one value per seed. Raises ValueError if no cell matches."""
    # TODO
    raise NotImplementedError('contrast')


def effect(table, factors, hypothesis):
    """Per-seed values of a hypothesis's effect.

    A hypothesis is a dict with 'factor', 'from' and 'to', and optionally 'where' (a dict of levels to hold fixed)
    and 'across' (a list [other, a, b]). Without 'across', the effect is the contrast of factor from 'from' to 'to'
    under 'where'. With it, it's an interaction: that contrast with `other` at b, minus the same contrast with
    `other` at a (both also under 'where')."""
    # TODO
    raise NotImplementedError('effect')
--- hint
`names = list(factors)` and `i = names.index(factor)`. A cell is a tuple, so its partner is `cell[:i] + (high,) + cell[i + 1:]`, and `table[partner] - table[cell]` is one pair's per-seed difference. `np.mean(differences, axis=0)` averages them.
--- hint
Build `cells` in two passes: first collect a dict from seed to value for each cell, then check that every seed is there and make each array in the order of `seeds`. In `effect`, `{**where, other: b}` is `where` with `other` also held at `b`.
--- tests
import numpy as np
import pytest

from lab import cells, contrast, effect

FACTORS = {'warmup': [0.0, 0.1], 'schedule': ['constant', 'cosine'], 'lr': [0.05, 0.25]}
SEEDS = [3, 1, 2]


def accuracy(warmup, schedule, lr, seed):
    """A made-up world: lr 0.25 costs 0.02, cosine adds 0.01 at lr 0.05 and 0.03 at lr 0.25, warmup does nothing,
    and each seed's luck moves every cell by the same amount."""
    cosine = (0.03 if lr == 0.25 else 0.01) if schedule == 'cosine' else 0.0
    return 0.7 + 0.1 * seed + cosine - (0.02 if lr == 0.25 else 0.0)


def records(skip=None):
    out = []
    for seed in SEEDS:
        for w in FACTORS['warmup']:
            for s in FACTORS['schedule']:
                for lr in FACTORS['lr']:
                    if (w, s, lr, seed) != skip:
                        out.append({'seed': seed, 'config': {'warmup': w, 'schedule': s, 'lr': lr, 'batch': 32},
                                    'metrics': {'accuracy': accuracy(w, s, lr, seed), 'diverged': False}})
    return out


def test_cells_line_values_up_by_seed():
    seeds, table = cells(records(), FACTORS, 'accuracy')
    assert seeds == [1, 2, 3] and len(table) == 8
    assert table[(0.0, 'cosine', 0.25)] == pytest.approx([0.81, 0.91, 1.01]), 'one value per seed, in sorted seed order'
    _, shuffled = cells(records()[::-1], FACTORS, 'accuracy')
    assert np.array_equal(shuffled[(0.1, 'constant', 0.05)], table[(0.1, 'constant', 0.05)])
    _, diverged = cells(records(), FACTORS, 'diverged')
    assert diverged[(0.1, 'constant', 0.05)].tolist() == [0.0, 0.0, 0.0]


def test_a_missing_run_is_an_error():
    with pytest.raises(ValueError):
        cells(records(skip=(0.1, 'cosine', 0.25, 2)), FACTORS, 'accuracy')


def test_main_and_simple_effects():
    _, table = cells(records(), FACTORS, 'accuracy')
    assert contrast(table, FACTORS, 'schedule', 'constant', 'cosine') == pytest.approx([0.02] * 3), 'averaged over the other factors'
    assert contrast(table, FACTORS, 'schedule', 'constant', 'cosine', {'lr': 0.25}) == pytest.approx([0.03] * 3)
    assert contrast(table, FACTORS, 'schedule', 'constant', 'cosine', {'lr': 0.05, 'warmup': 0.1}) == pytest.approx([0.01] * 3)
    assert contrast(table, FACTORS, 'schedule', 'cosine', 'constant') == pytest.approx([-0.02] * 3)
    assert contrast(table, FACTORS, 'warmup', 0.0, 0.1) == pytest.approx([0.0] * 3), 'pairing removes each seed\'s luck'
    with pytest.raises(ValueError):
        contrast(table, FACTORS, 'lr', 0.05, 0.25, {'warmup': 0.5})


def test_hypotheses_and_interactions():
    _, table = cells(records(), FACTORS, 'accuracy')
    decay = {'factor': 'schedule', 'from': 'constant', 'to': 'cosine'}
    assert effect(table, FACTORS, {**decay, 'where': {'lr': 0.05}}) == pytest.approx([0.01] * 3)
    assert effect(table, FACTORS, {'factor': 'lr', 'from': 0.05, 'to': 0.25}) == pytest.approx([-0.01] * 3)
    assert effect(table, FACTORS, {**decay, 'across': ['lr', 0.05, 0.25]}) == pytest.approx([0.02] * 3), 'cosine helps 0.02 more at lr 0.25'
    assert effect(table, FACTORS, {**decay, 'across': ['lr', 0.25, 0.05]}) == pytest.approx([-0.02] * 3)
    assert effect(table, FACTORS, {**decay, 'across': ['warmup', 0.0, 0.1], 'where': {'lr': 0.25}}) == pytest.approx([0.0] * 3)
