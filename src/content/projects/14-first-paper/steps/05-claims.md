---
id: claims
title: Claim no more than you found
file: lab/claims.py
kind: code
xp: 60
minutes: 30
---
--- prompt
An interval is the honest summary of an effect, but readers remember sentences. This step turns intervals into verdicts, and verdicts into sentences that claim exactly as much as the evidence shows.

The key is the **smallest effect size of interest**, `sesoi`: the smallest effect that would matter to anyone, decided before the study. It lets a study conclude more than "not significant". An interval that sits close around zero, inside $\pm$`sesoi`, shows there's **no difference that matters**. An interval that straddles zero but reaches far beyond `sesoi` shows only that the study can't tell. Treating those two cases alike is a common error in published research. Lakens (2017) explains this approach, called **equivalence testing**.

Write three functions in `lab/claims.py`:

1. **`verdict(low, high, sesoi)`**: `'increase'` if the interval lies above zero (`low > 0`), `'decrease'` if it lies below zero (`high < 0`), `'none'` if it lies strictly between `-sesoi` and `sesoi`, and `'unclear'` otherwise. Check them in that order. An interval from 0.2 to 0.6 with `sesoi = 1` is an increase: a real one, too small to matter.
2. **`supports(prediction, low, high, sesoi)`**: whether the interval supports a prediction from your plan. `'+'` needs `low > 0`; `'-'` needs `high < 0`; and `'0'`, "no difference that matters", needs `-sesoi < low` and `high < sesoi`. Raise `ValueError` for anything else.
3. **`sentence(subject, change, estimate, low, high, sesoi, level=0.95, unit='points', digits=1)`**: one sentence for the paper, built from the four templates in its docstring. Format numbers with the helpers above it: `number` and `signed` (neither ever writes -0.0), and `percent` for the level. For example, `sentence('adding warmup', 'test accuracy', 0.1, -0.6, 0.9, 1.0, 0.9875)` returns:

> Adding warmup made no difference to test accuracy that matters: the change was between -0.6 and +0.9 points (98.75% CI), inside the ±1.0 points we decided in advance would matter.

The sentences never use the word "significant", which readers hear as "important". They give the size of the effect, its interval, and the threshold that was set in advance.
--- starter
"""From an estimate and its interval to a verdict, and a sentence that claims no more than the interval shows.

sesoi, the smallest effect size of interest, is the smallest effect you decided in advance would matter. It's what
lets a study conclude "no difference that matters" instead of only "no significant difference".
"""


def number(x, digits=1):
    """x with `digits` decimal places, never written as -0.0."""
    text = f'{x:.{digits}f}'
    return text[1:] if text.startswith('-') and float(text) == 0 else text


def signed(x, digits=1):
    """x with a sign and `digits` decimal places (+1.3, -0.4), except that a value that rounds to zero has no sign."""
    text = f'{x:+.{digits}f}'
    return text[1:] if float(text) == 0 else text


def verdict(low, high, sesoi):
    """'increase' if the interval lies above zero (low > 0), 'decrease' if it lies below zero (high < 0), 'none' if
    it lies strictly between -sesoi and sesoi, and otherwise 'unclear'. Check them in that order."""
    # TODO
    raise NotImplementedError('verdict')


def supports(prediction, low, high, sesoi):
    """Whether the interval supports a prediction: '+' needs low > 0; '-' needs high < 0; '0' (no difference that
    matters) needs -sesoi < low and high < sesoi. Raises ValueError for any other prediction."""
    # TODO
    raise NotImplementedError('supports')


def percent(level):
    """A confidence level as a percentage, with at most two decimal places and no trailing zeros: 0.95 -> '95%',
    0.9875 -> '98.75%', 1 - 0.05 / 3 -> '98.33%'."""
    return f'{100 * level:.2f}'.rstrip('0').rstrip('.') + '%'


def sentence(subject, change, estimate, low, high, sesoi, level=0.95, unit='points', digits=1):
    """One sentence that states the result as strongly as the interval allows, and no more strongly.

    subject says what was done ("changing schedule from constant to cosine") and change what it changed ("test
    accuracy"). Below, n(x) is number(x, digits) and s(x) is signed(x, digits); u is ' ' + unit, or '' if unit is
    empty; S is subject with its first letter capitalised; and L is percent(level). By verdict(low, high, sesoi):

    increase:  "{S} raised {change} by {n(estimate)}{u} ({L} CI {n(low)} to {n(high)})."
    decrease:  "{S} lowered {change} by {n(-estimate)}{u} ({L} CI {n(-high)} to {n(-low)})."
        If the whole interval lies inside (-sesoi, sesoi), replace the final "." of either with
        ": a real difference, but smaller than the {n(sesoi)}{u} we decided in advance would matter."
    none:      "{S} made no difference to {change} that matters: the change was between {s(low)} and {s(high)}{u}
                ({L} CI), inside the ±{n(sesoi)}{u} we decided in advance would matter."
    unclear:   "We can't tell whether {subject} changed {change}: the change could be anywhere from {s(low)} to
                {s(high)}{u} ({L} CI)."
    """
    # TODO
    raise NotImplementedError('sentence')
--- hint
In `sentence`, start with `kind = verdict(low, high, sesoi)`, then build that kind's template with f-strings. `subject[:1].upper() + subject[1:]` capitalises just the first letter, and `u = f' {unit}' if unit else ''` copes with an empty unit.
--- hint
The "a real difference, but smaller than..." ending replaces the final full stop for an increase whose `high < sesoi`, and for a decrease whose `low > -sesoi`. A decrease is reported as a positive size, `number(-estimate, digits)`, with the interval `number(-high, digits)` to `number(-low, digits)`.
--- tests
import pytest

from lab import sentence, supports, verdict


def test_verdicts():
    assert verdict(0.2, 3.0, 1.0) == 'increase' and verdict(-3.0, -0.1, 1.0) == 'decrease'
    assert verdict(0.2, 0.6, 1.0) == 'increase', 'real but tiny is still an increase'
    assert verdict(-0.4, 0.5, 1.0) == 'none'
    assert verdict(-0.4, 1.5, 1.0) == 'unclear' and verdict(-2.0, 0.5, 1.0) == 'unclear'
    assert verdict(0.0, 0.5, 1.0) == 'none', 'an interval that touches 0 does not exclude it'
    assert verdict(-0.5, 1.0, 1.0) == 'unclear', 'strictly inside: touching the threshold is not enough'


def test_supports():
    assert supports('+', 0.1, 2.0, 1.0) and not supports('+', -0.1, 2.0, 1.0)
    assert supports('-', -2.0, -0.1, 1.0) and not supports('-', -2.0, 0.0, 1.0)
    assert supports('0', -0.5, 0.5, 1.0) and supports('0', 0.2, 0.6, 1.0), "'0' means no difference that matters"
    assert not supports('0', -0.5, 1.5, 1.0)
    with pytest.raises(ValueError):
        supports('up', 0.1, 2.0, 1.0)


def test_increases_and_decreases():
    assert sentence('changing schedule from constant to cosine', 'test accuracy', 1.3, 0.94, 1.63, 1.0, 0.9875) == (
        'Changing schedule from constant to cosine raised test accuracy by 1.3 points (98.75% CI 0.9 to 1.6).')
    assert sentence('adding warmup', 'test accuracy', -1.26, -1.9, -0.61, 1.0) == (
        'Adding warmup lowered test accuracy by 1.3 points (95% CI 0.6 to 1.9).')
    assert sentence('adding warmup', 'test accuracy', 0.4, 0.2, 0.6, 1.0) == (
        'Adding warmup raised test accuracy by 0.4 points (95% CI 0.2 to 0.6): a real difference, '
        'but smaller than the 1.0 points we decided in advance would matter.')
    assert sentence('halving the batch', 'test loss', -0.02, -0.03, -0.01, 0.05, 0.95, '', 3) == (
        'Halving the batch lowered test loss by 0.020 (95% CI 0.010 to 0.030): a real difference, '
        'but smaller than the 0.050 we decided in advance would matter.')


def test_no_difference_and_cannot_tell():
    assert sentence('adding warmup', 'test accuracy', 0.1, -0.6, 0.94, 1.0, 0.9875) == (
        'Adding warmup made no difference to test accuracy that matters: the change was between -0.6 and +0.9 '
        'points (98.75% CI), inside the ±1.0 points we decided in advance would matter.')
    assert 'between 0.0 and +0.2 points' in sentence('adding warmup', 'test accuracy', 0.1, -0.04, 0.2, 1.0), 'never -0.0'
    assert sentence('doubling the width', 'test loss', 0.01, -0.02, 0.08, 0.05, 0.95, '', 3) == (
        "We can't tell whether doubling the width changed test loss: the change could be anywhere from -0.020 to "
        '+0.080 (95% CI).')
