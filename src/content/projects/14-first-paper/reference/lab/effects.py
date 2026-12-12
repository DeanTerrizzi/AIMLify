"""Effects in a factorial experiment, worked out seed by seed so that every comparison stays paired."""
import numpy as np


def cells(records, factors, metric):
    """(seeds, table) from a study's records.

    seeds is the sorted list of the records' seeds. table maps each cell, the tuple of a record's levels in the
    order of factors (record['config'][name] for each factor name), to a NumPy array of the metric (as floats), one
    value per seed in the order of seeds. Raises ValueError naming the cell and the seed if a cell lacks a seed."""
    names = list(factors)
    seeds = sorted({r['seed'] for r in records})
    by_cell = {}
    for r in records:
        cell = tuple(r['config'][n] for n in names)
        by_cell.setdefault(cell, {})[r['seed']] = float(r['metrics'][metric])
    table = {}
    for cell, values in by_cell.items():
        missing = [s for s in seeds if s not in values]
        if missing:
            raise ValueError(f'Cell {cell} has no run with seed {missing[0]}')
        table[cell] = np.array([values[s] for s in seeds])
    return seeds, table


def contrast(table, factors, factor, low, high, where=None):
    """Per-seed differences: the metric with `factor` at level high minus the metric with it at level low.

    Each cell with factor at low (and matching every factor: level pair in `where`) is paired with the cell that
    differs only in having factor at high. The result is the average of those differences over the pairs: an array
    with one value per seed. Raises ValueError if no cell matches."""
    names = list(factors)
    i = names.index(factor)
    where = where or {}
    diffs = []
    for cell, values in table.items():
        if cell[i] != low or any(cell[names.index(k)] != v for k, v in where.items()):
            continue
        diffs.append(table[cell[:i] + (high,) + cell[i + 1:]] - values)
    if not diffs:
        raise ValueError(f'No cells have {factor} = {low!r} and match {where}')
    return np.mean(diffs, axis=0)


def effect(table, factors, hypothesis):
    """Per-seed values of a hypothesis's effect.

    A hypothesis is a dict with 'factor', 'from' and 'to', and optionally 'where' (a dict of levels to hold fixed)
    and 'across' (a list [other, a, b]). Without 'across', the effect is the contrast of factor from 'from' to 'to'
    under 'where'. With it, it's an interaction: that contrast with `other` at b, minus the same contrast with
    `other` at a (both also under 'where')."""
    where = dict(hypothesis.get('where') or {})
    args = (table, factors, hypothesis['factor'], hypothesis['from'], hypothesis['to'])
    if not hypothesis.get('across'):
        return contrast(*args, where)
    other, a, b = hypothesis['across']
    return contrast(*args, {**where, other: b}) - contrast(*args, {**where, other: a})
