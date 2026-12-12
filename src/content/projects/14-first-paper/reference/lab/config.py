"""Configurations: complete them, write them down the same way every time, name them by a hash, and build grids."""
import hashlib
import itertools
import json

import numpy as np

from .train import DEFAULTS


def full(config):
    """A new dict: DEFAULTS, overridden by config. Raises ValueError naming the first unknown key (in sorted
    order), so that a misspelt setting can't be silently ignored."""
    unknown = sorted(set(config) - set(DEFAULTS))
    if unknown:
        raise ValueError(f'Unknown setting {unknown[0]!r}')
    return {**DEFAULTS, **config}


def plain(value):
    """value made of plain JSON types, all the way down.

    Dicts get string keys, and lists and tuples become lists, with their contents converted too. Booleans (Python or
    NumPy) become Python booleans; integers (Python or NumPy) become Python ints; floats (Python or NumPy) become
    Python floats, and a float with a whole-number value becomes an int, so that 1.0 and 1 agree. Anything else,
    such as a string, is returned as it is."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return int(value) if value.is_integer() else value
    return value


def canonical(value):
    """value as one canonical JSON string, the same however it was written: json.dumps of plain(value), with
    sort_keys=True, separators=(',', ':') and allow_nan=False (which raises ValueError for NaN)."""
    return json.dumps(plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False)


def config_hash(config):
    """The first 12 hexadecimal digits of the SHA-256 of canonical(full(config)), encoded as UTF-8."""
    return hashlib.sha256(canonical(full(config)).encode('utf-8')).hexdigest()[:12]


def grid(factors, fixed=None):
    """Every combination of the factors' levels, as a list of new dicts that also contain the fixed settings.

    factors maps each setting to a list of levels. Combinations come in the order of itertools.product over the
    factors in their given order, so the last factor changes fastest. With no factors, the grid is [fixed]."""
    fixed = dict(fixed or {})
    names = list(factors)
    return [{**fixed, **dict(zip(names, levels))} for levels in itertools.product(*(factors[n] for n in names))]
