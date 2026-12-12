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
    if low > 0:
        return 'increase'
    if high < 0:
        return 'decrease'
    if -sesoi < low and high < sesoi:
        return 'none'
    return 'unclear'


def supports(prediction, low, high, sesoi):
    """Whether the interval supports a prediction: '+' needs low > 0; '-' needs high < 0; '0' (no difference that
    matters) needs -sesoi < low and high < sesoi. Raises ValueError for any other prediction."""
    if prediction == '+':
        return low > 0
    if prediction == '-':
        return high < 0
    if prediction == '0':
        return -sesoi < low and high < sesoi
    raise ValueError(f"A prediction is '+', '-' or '0', not {prediction!r}")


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
    n = lambda x: number(x, digits)
    s = lambda x: signed(x, digits)
    u = f' {unit}' if unit else ''
    S = subject[:1].upper() + subject[1:]
    L = percent(level)
    kind = verdict(low, high, sesoi)
    small = f': a real difference, but smaller than the {n(sesoi)}{u} we decided in advance would matter.'
    if kind == 'increase':
        return f'{S} raised {change} by {n(estimate)}{u} ({L} CI {n(low)} to {n(high)})' + (small if high < sesoi else '.')
    if kind == 'decrease':
        return f'{S} lowered {change} by {n(-estimate)}{u} ({L} CI {n(-high)} to {n(-low)})' + (small if low > -sesoi else '.')
    if kind == 'none':
        return (f'{S} made no difference to {change} that matters: the change was between {s(low)} and {s(high)}{u} '
                f'({L} CI), inside the ±{n(sesoi)}{u} we decided in advance would matter.')
    return f"We can't tell whether {subject} changed {change}: the change could be anywhere from {s(low)} to {s(high)}{u} ({L} CI)."
