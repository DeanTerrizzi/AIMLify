---
id: config
title: Name every run
file: lab/config.py
kind: code
xp: 50
minutes: 25
---
--- prompt
A study is hundreds of training runs, and its conclusions are only as trustworthy as your record of what each run was. In this project you'll build a small toolkit that keeps that record for you, then use it for a study of your own and write the study up as a short paper.

A run is a **configuration** and a **seed**. A configuration is a dict of training settings, such as `{'lr': 0.25, 'schedule': 'cosine'}`, and `DEFAULTS` in `lab/train.py` lists every setting with its default value. Write five functions in `lab/config.py`:

1. **`full(config)`**: a new dict holding every setting: `DEFAULTS`, overridden by `config`. If `config` has a key that isn't a setting, raise `ValueError` and name that key (the first one in sorted order, if there are several). Without this check, a typo such as `'learning_rate'` would quietly train with the default, and the whole study would measure nothing.
2. **`plain(value)`**: the same value built from plain JSON types, all the way down. Dicts keep their keys as strings and their values converted; lists and tuples become lists; NumPy numbers become Python ones; and a float with a whole-number value becomes an `int`, so that `1.0` and `1` agree. Booleans stay booleans. Check for them before integers, because in Python `True` counts as an `int`. Anything else, such as a string, comes back unchanged.
3. **`canonical(value)`**: `json.dumps(plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False)`. It gives the same string however a configuration was written: in any key order, with `0.1` or `np.float64(0.1)`, with `32` or `32.0`. `allow_nan=False` raises `ValueError` for NaN, which no setting should ever be.
4. **`config_hash(config)`**: the first 12 hexadecimal digits of the SHA-256 hash of `canonical(full(config))`, encoded as UTF-8. Because `full` comes first, `{}` and `DEFAULTS` get the same hash, as they should: they describe the same run.
5. **`grid(factors, fixed=None)`**: every combination of the factors' levels, as a list of new dicts, each also holding the `fixed` settings. Use `itertools.product` over the factors in the order given, so the last factor changes fastest. With no factors, the grid is `[fixed]`.

The hash becomes a run's name. In the next step it lets the runner recognise a run it has already done, however the configuration was written.
--- starter
"""Configurations: complete them, write them down the same way every time, name them by a hash, and build grids."""
import hashlib
import itertools
import json

import numpy as np

from .train import DEFAULTS


def full(config):
    """A new dict: DEFAULTS, overridden by config. Raises ValueError naming the first unknown key (in sorted
    order), so that a misspelt setting can't be silently ignored."""
    # TODO
    raise NotImplementedError('full')


def plain(value):
    """value made of plain JSON types, all the way down.

    Dicts get string keys, and lists and tuples become lists, with their contents converted too. Booleans (Python or
    NumPy) become Python booleans; integers (Python or NumPy) become Python ints; floats (Python or NumPy) become
    Python floats, and a float with a whole-number value becomes an int, so that 1.0 and 1 agree. Anything else,
    such as a string, is returned as it is."""
    # TODO
    raise NotImplementedError('plain')


def canonical(value):
    """value as one canonical JSON string, the same however it was written: json.dumps of plain(value), with
    sort_keys=True, separators=(',', ':') and allow_nan=False (which raises ValueError for NaN)."""
    # TODO
    raise NotImplementedError('canonical')


def config_hash(config):
    """The first 12 hexadecimal digits of the SHA-256 of canonical(full(config)), encoded as UTF-8."""
    # TODO
    raise NotImplementedError('config_hash')


def grid(factors, fixed=None):
    """Every combination of the factors' levels, as a list of new dicts that also contain the fixed settings.

    factors maps each setting to a list of levels. Combinations come in the order of itertools.product over the
    factors in their given order, so the last factor changes fastest. With no factors, the grid is [fixed]."""
    # TODO
    raise NotImplementedError('grid')
--- hint
In `plain`, test the types in this order: `dict`, then `(list, tuple)`, then `(bool, np.bool_)`, then `(int, np.integer)`, then `(float, np.floating)`. For a float, `float(value).is_integer()` says whether to return `int(value)`.
--- hint
`hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]` gives the hash. In `grid`, `itertools.product(*(factors[n] for n in names))` yields one tuple of levels per combination, and `{**fixed, **dict(zip(names, levels))}` turns it into a new dict.
--- tests
import hashlib

import numpy as np
import pytest

from lab import DEFAULTS, canonical, config_hash, full, grid, plain


def test_full_fills_in_every_default():
    c = full({'lr': 0.25})
    assert c['lr'] == 0.25 and c['batch'] == DEFAULTS['batch'] and set(c) == set(DEFAULTS)
    assert full({}) == DEFAULTS
    assert full({}) is not DEFAULTS, 'return a new dict, so nobody can change DEFAULTS by accident'


def test_full_rejects_unknown_settings():
    with pytest.raises(ValueError) as error:
        full({'lr': 0.1, 'zeta': 1, 'learning_rate': 0.1})
    assert 'learning_rate' in str(error.value), 'name the first unknown key in sorted order'


def test_plain_and_canonical():
    assert plain({'a': (1.0, np.int64(2)), 'b': np.float64(0.5), 'c': np.bool_(True), 'd': 'cosine'}) == {
        'a': [1, 2], 'b': 0.5, 'c': True, 'd': 'cosine'}
    assert type(plain(np.float64(3.0))) is int and type(plain(True)) is bool and type(plain(np.bool_(False))) is bool
    a = canonical({'lr': 0.1, 'batch': 32, 'schedule': 'cosine'})
    b = canonical({'schedule': 'cosine', 'batch': np.int64(32), 'lr': np.float64(0.1)})
    assert a == b == '{"batch":32,"lr":0.1,"schedule":"cosine"}'
    assert canonical({'epochs': 20.0}) == canonical({'epochs': 20}) == '{"epochs":20}'
    assert canonical({'x': [1.0, (2, 3.5)], 'y': {'b': True, 'a': np.bool_(False)}}) == '{"x":[1,[2,3.5]],"y":{"a":false,"b":true}}'
    with pytest.raises(ValueError):
        canonical({'lr': float('nan')})


def test_config_hash_names_a_run():
    h = config_hash({'lr': 0.25})
    assert len(h) == 12 and set(h) <= set('0123456789abcdef')
    assert h == config_hash({'lr': np.float64(0.25), 'batch': 32}), 'the same run, written differently, gets the same hash'
    assert h != config_hash({'lr': 0.2500001}) and h != config_hash({'lr': 0.25, 'epochs': 21})
    assert config_hash({}) == config_hash(dict(DEFAULTS)) == hashlib.sha256(canonical(DEFAULTS).encode('utf-8')).hexdigest()[:12]


def test_grid_crosses_every_level():
    fixed = {'epochs': 5}
    g = grid({'warmup': [0.0, 0.1], 'schedule': ['constant', 'cosine', 'step']}, fixed)
    assert len(g) == 6
    assert g[0] == {'epochs': 5, 'warmup': 0.0, 'schedule': 'constant'}
    assert g[1] == {'epochs': 5, 'warmup': 0.0, 'schedule': 'cosine'}, 'the last factor changes fastest'
    assert g[3] == {'epochs': 5, 'warmup': 0.1, 'schedule': 'constant'}
    g[0]['lr'] = 9.0
    assert 'lr' not in g[1] and fixed == {'epochs': 5}, 'every combination is a new dict'
    assert len(grid({'lr': [0.05, 0.25], 'batch': [16, 32, 64], 'depth': [1, 2]})) == 12
    assert grid({}, {'lr': 0.3}) == [{'lr': 0.3}] and grid({}) == [{}]
