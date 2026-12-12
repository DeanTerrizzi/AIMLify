"""The plan of a study: read it from plan.py, check it, hash it, and describe its hypotheses in words."""
import hashlib
import math

from .train import DEFAULTS

# For each metric: what one unit of its effects is worth, the unit's name, the decimal places to show, and a phrase
# naming it. Accuracy effects are in percentage points: 0.013 becomes 1.3 points.
UNITS = {
    'accuracy': (100, 'points', 1, 'test accuracy'),
    'train_accuracy': (100, 'points', 1, 'training accuracy'),
    'loss': (1, '', 3, 'test loss'),
    'diverged': (100, 'points', 1, 'the share of runs that diverged'),
}

PLAN_KEYS = ('TITLE', 'QUESTION', 'FACTORS', 'FIXED', 'METRIC', 'SESOI', 'ALPHA', 'POWER', 'MAX_SEEDS', 'HYPOTHESES')
HYPOTHESIS_KEYS = {'name', 'factor', 'from', 'to', 'where', 'across', 'predict', 'why'}
MAX_CELLS = 16
MAX_RUNS = 1000


def read_plan(module):
    """The plan module's settings, as a dict with lower-case keys (title, question, factors, ...)."""
    missing = [k for k in PLAN_KEYS if not hasattr(module, k)]
    if missing:
        raise ValueError(f'plan.py has no {missing[0]}')
    return {k.lower(): getattr(module, k) for k in PLAN_KEYS}


def plan_hash(plan):
    """The first 12 hexadecimal digits of the SHA-256 of the plan's canonical JSON."""
    from .config import canonical
    return hashlib.sha256(canonical(plan).encode('utf-8')).hexdigest()[:12]


def level(value):
    """A level as it reads in a sentence: 0.05 rather than 0.050000, and 0 rather than 0.0."""
    return f'{value:g}' if isinstance(value, float) else str(value)


def cell_count(factors):
    return math.prod(len(levels) for levels in factors.values())


def _check_hypothesis(h, i, factors, names):
    label = f"Hypothesis {i + 1}" + (f" ({h['name']})" if isinstance(h, dict) and h.get('name') else '')
    if not isinstance(h, dict):
        return [f'{label} should be a dict']
    problems = [f'{label} has an unknown key {k!r}' for k in sorted(set(h) - HYPOTHESIS_KEYS)]
    name = h.get('name')
    if not isinstance(name, str) or not name.strip():
        problems.append(f'{label} needs a name')
    elif name in names:
        problems.append(f'{label} has the same name as another hypothesis')
    else:
        names.add(name)
    factor = h.get('factor')
    if factor not in factors:
        return problems + [f"{label}: 'factor' should be one of the plan's factors ({', '.join(factors)})"]
    levels = factors[factor]
    if h.get('from') not in levels or h.get('to') not in levels:
        problems.append(f"{label}: 'from' and 'to' should be levels of {factor}: {levels}")
    elif h['from'] == h['to']:
        problems.append(f"{label}: 'from' and 'to' are the same level")
    where = h.get('where') or {}
    if not isinstance(where, dict):
        problems.append(f"{label}: 'where' should be a dict of factor: level")
        where = {}
    for k, v in where.items():
        if k == factor or k not in factors:
            problems.append(f"{label}: 'where' can only fix other factors, not {k!r}")
        elif v not in factors[k]:
            problems.append(f"{label}: {v!r} isn't a level of {k}")
    across = h.get('across')
    if across:
        if not isinstance(across, (list, tuple)) or len(across) != 3:
            problems.append(f"{label}: 'across' should be [factor, from, to]")
        else:
            other, a, b = across
            if other == factor or other not in factors or other in where:
                problems.append(f"{label}: 'across' needs another factor, not fixed by 'where'")
            elif a not in factors[other] or b not in factors[other] or a == b:
                problems.append(f"{label}: 'across' needs two different levels of {other}")
    if h.get('predict') not in ('+', '-', '0'):
        problems.append(f"{label}: 'predict' should be '+', '-' or '0'")
    why = h.get('why')
    if not isinstance(why, str) or len(why.split()) < 8:
        problems.append(f"{label}: 'why' should give your reason in at least 8 words")
    return problems


def check_plan(plan):
    """Everything wrong with a plan, as a list of sentences. An empty list means the plan can run."""
    problems = []
    if not isinstance(plan['title'], str) or not plan['title'].strip():
        problems.append('TITLE should be the title of your paper')
    if not isinstance(plan['question'], str) or not plan['question'].strip().endswith('?'):
        problems.append('QUESTION should be a question, ending with a question mark')
    factors = plan['factors']
    if not isinstance(factors, dict) or not 1 <= len(factors) <= 4:
        return problems + ['FACTORS should be a dict of 1 to 4 settings, each with a list of levels']
    for name, levels in factors.items():
        if name not in DEFAULTS:
            problems.append(f'FACTORS: {name!r} isn\'t a setting. The settings are: {", ".join(DEFAULTS)}')
        elif not isinstance(levels, list) or len(levels) < 2 or any(a == b for i, a in enumerate(levels) for b in levels[:i]):
            problems.append(f'FACTORS: {name} needs a list of at least 2 different levels')
    if problems:
        return problems
    cells = cell_count(factors)
    if cells > MAX_CELLS:
        problems.append(f'FACTORS make {cells} configurations; keep it to {MAX_CELLS} or fewer')
    fixed = plan['fixed']
    if not isinstance(fixed, dict):
        problems.append('FIXED should be a dict (empty if nothing changes from the defaults)')
    else:
        for k in fixed:
            if k not in DEFAULTS or k in factors:
                problems.append(f'FIXED: {k!r} should be a setting that isn\'t also a factor')
    if plan['metric'] not in UNITS:
        problems.append(f'METRIC should be one of {", ".join(UNITS)}')
    if not isinstance(plan['sesoi'], (int, float)) or not plan['sesoi'] > 0:
        problems.append('SESOI should be a positive number')
    if not isinstance(plan['alpha'], (int, float)) or not 0 < plan['alpha'] <= 0.1:
        problems.append('ALPHA should be above 0 and at most 0.1')
    if not isinstance(plan['power'], (int, float)) or not 0.5 <= plan['power'] < 1:
        problems.append('POWER should be at least 0.5 and below 1')
    seeds = plan['max_seeds']
    if not isinstance(seeds, int) or not 5 <= seeds <= 100:
        problems.append('MAX_SEEDS should be a whole number from 5 to 100')
    elif cells * seeds > MAX_RUNS:
        problems.append(f'{cells} configurations x {seeds} seeds is {cells * seeds} runs; keep it to {MAX_RUNS:,}')
    hypotheses = plan['hypotheses']
    if not isinstance(hypotheses, list) or not 2 <= len(hypotheses) <= 6:
        return problems + ['HYPOTHESES should be a list of 2 to 6 hypotheses']
    names = set()
    for i, h in enumerate(hypotheses):
        problems += _check_hypothesis(h, i, factors, names)
    return problems


def short(h):
    """A hypothesis's comparison in a few words: "schedule: constant → cosine, with lr = 0.05", or for an interaction
    "schedule: constant → cosine, as lr goes 0.05 → 0.25"."""
    text = f"{h['factor']}: {level(h['from'])} → {level(h['to'])}"
    if h.get('across'):
        other, a, b = h['across']
        text += f', as {other} goes {level(a)} → {level(b)}'
    where = ' and '.join(f'{k} = {level(v)}' for k, v in (h.get('where') or {}).items())
    return text + (f', with {where}' if where else '')


def describe(h, metric):
    """(subject, change): a hypothesis in words, for claims.sentence.

    A comparison of two levels reads ("changing schedule from constant to cosine with lr = 0.05", "test accuracy").
    An interaction reads ("changing lr from 0.05 to 0.25", "the effect of changing schedule from constant to cosine
    on test accuracy")."""
    what = UNITS[metric][3]
    where = ' and '.join(f'{k} = {level(v)}' for k, v in (h.get('where') or {}).items())
    change = f"changing {h['factor']} from {level(h['from'])} to {level(h['to'])}"
    if h.get('across'):
        other, a, b = h['across']
        subject, change = f'changing {other} from {level(a)} to {level(b)}', f'the effect of {change} on {what}'
    else:
        subject, change = change, what
    return (subject + (f' with {where}' if where else '')), change
