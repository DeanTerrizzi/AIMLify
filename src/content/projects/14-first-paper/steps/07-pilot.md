---
id: pilot
title: Run a pilot
file: pilot.py
kind: run
run: pilot.py
xp: 60
minutes: 25
timeout: 900
---
--- prompt
How many seeds? Too few, and a real effect hides in the noise. Too many, and you spend compute you could have used on the next question. The answer depends on how much each effect varies from seed to seed, which you can't know until you've run something. So run something small first: a **pilot**.

`pilot.py` trains every configuration in your plan with 5 seeds (1000 to 1004), measures the standard deviation of each hypothesis's per-seed effect, and turns those into a number of seeds for the study. Write that last part, **`choose_seeds(sds, sesoi, alpha, power, max_seeds, min_seeds=MIN_SEEDS)`**, which returns `(n, needed, smallest)`:

- Your $m$ hypotheses share `alpha` (the **Bonferroni** correction), so each one is tested at `alpha / m`. Four hypotheses tested at 5% each could give at least one false positive nearly 20% of the time; at 1.25% each, it's at most 5%.
- `needed[i]` is `seeds_needed(sds[i], sesoi, alpha / m, power)`: the seeds that hypothesis $i$ needs to detect an effect of size `sesoi`.
- `n` is the largest of them, but at least `min_seeds` and at most `max_seeds`.
- `smallest[i]` is `detectable(sds[i], n, alpha / m, power)`: the smallest true effect hypothesis $i$ can detect with `n` seeds. When `n` was capped, that's more than `sesoi`, and the paper must say so.

Then press **Run pilot.py**. It takes a few seconds, and writes `results/pilot.json`, which the study reads, and `results/pilot.md`, an appendix of your paper.

Look at what it found. If a hypothesis needs far more seeds than `MAX_SEEDS`, you can still change the plan now: raise `MAX_SEEDS`, drop or rethink that hypothesis, or accept that it may come out unclear and say so in your paper. Then run the pilot again. A standard deviation from 5 seeds is rough, so treat the pilot's numbers as a guide, not a guarantee.

The pilot's seeds are never used again. They shaped the study, and data that shaped a study mustn't be used to test it.
--- starter
"""The pilot: a few seeds of every configuration in the plan, to measure how much each hypothesis's effect varies
from seed to seed, and so how many seeds the study needs.

    python pilot.py   # writes results/pilot.json and results/pilot.md

The pilot tests nothing. Its seeds (1000 onwards) are never used again, because the study's tests mustn't reuse
the data that shaped the study.
"""
import json
import os

import numpy as np

import plan
from lab import UNITS, cells, check_plan, detectable, effect, grid, plan_hash, read_plan, run_all, seeds_needed
from lab.report import pilot_md

QUICK = os.environ.get('AIML_QUICK') == '1'  # fewer seeds for automated checks
PILOT_SEEDS = list(range(1000, 1003 if QUICK else 1005))
MIN_SEEDS = 5


def choose_seeds(sds, sesoi, alpha, power, max_seeds, min_seeds=MIN_SEEDS):
    """(n, needed, smallest): how many seeds the study should use.

    sds holds the pilot's standard deviation of each hypothesis's per-seed effect. The m = len(sds) hypotheses share
    alpha, so each is tested at alpha / m (Bonferroni). needed[i] = seeds_needed(sds[i], sesoi, alpha / m, power);
    n is the largest of them, but at least min_seeds and at most max_seeds; and smallest[i] = detectable(sds[i], n,
    alpha / m, power) is the smallest true effect hypothesis i can detect with n seeds."""
    # TODO
    raise NotImplementedError('choose_seeds')


def main():
    p = read_plan(plan)
    problems = check_plan(p)
    if problems:
        raise SystemExit('Fix plan.py first:\n- ' + '\n- '.join(problems))
    scale = UNITS[p['metric']][0]
    configs = grid(p['factors'], p['fixed'])
    records = run_all(configs, PILOT_SEEDS)
    _, table = cells(records, p['factors'], p['metric'])
    sds = [float(np.std(effect(table, p['factors'], h) * scale, ddof=1)) for h in p['hypotheses']]
    max_seeds = min(p['max_seeds'], 6) if QUICK else p['max_seeds']
    n, needed, smallest = choose_seeds(sds, p['sesoi'], p['alpha'], p['power'], max_seeds)
    pilot = {
        'plan_hash': plan_hash(p),
        'seeds': PILOT_SEEDS,
        'configurations': len(configs),
        'n': n,
        'capped': max(needed) > n,
        'hypotheses': [{'name': h['name'], 'sd': sd, 'needed': k, 'detectable': d}
                       for h, sd, k, d in zip(p['hypotheses'], sds, needed, smallest)],
    }
    os.makedirs('results', exist_ok=True)
    with open('results/pilot.json', 'w') as f:
        json.dump(pilot, f, indent=2)
    with open('results/pilot.md', 'w') as f:
        f.write(pilot_md(pilot, p))
    for h in pilot['hypotheses']:
        print(f"{h['name']:45s} sd {h['sd']:6.3f}   needs {h['needed']:4d} seeds")
    print(f"The study will use {n} seeds per configuration{' (capped by MAX_SEEDS)' if pilot['capped'] else ''}. "
          f"Next, run experiment.py.")


if __name__ == '__main__':
    main()
--- hint
`m = len(sds)`, then `needed = [seeds_needed(sd, sesoi, alpha / m, power) for sd in sds]`. Clip with `min(max_seeds, max(min_seeds, max(needed)))`.
--- hint
Compute `smallest` after choosing `n`, with the same `alpha / m` and `power`: it answers "with the seeds we'll actually run, what can this hypothesis detect?"
--- tests
import json

import pytest

import plan
from lab import detectable, plan_hash, read_plan, seeds_needed
from pilot import choose_seeds


def test_hypotheses_share_alpha():
    n, needed, smallest = choose_seeds([1.0, 1.5], 1.0, 0.05, 0.8, 40)
    assert needed == [seeds_needed(1.0, 1.0, 0.025, 0.8), seeds_needed(1.5, 1.0, 0.025, 0.8)] == [10, 22], 'each of 2 hypotheses is tested at alpha / 2'
    assert n == 22, 'enough seeds for the hungriest hypothesis'
    assert smallest == pytest.approx([detectable(1.0, 22, 0.025), detectable(1.5, 22, 0.025)])


def test_the_limits():
    n, needed, smallest = choose_seeds([1.0, 3.0], 1.0, 0.05, 0.8, 40)
    assert n == 40 and needed[1] > 40, 'never more than max_seeds'
    assert smallest[1] > 1.0, 'with the cap, the second hypothesis can only detect larger effects'
    assert choose_seeds([0.2, 0.3], 1.0, 0.05, 0.8, 40)[0] == 5, 'never fewer than min_seeds'
    assert choose_seeds([0.2, 0.3], 1.0, 0.05, 0.8, 40, min_seeds=3)[0] == 3


def test_the_pilot_ran_on_its_own_seeds():
    with open('results/pilot.json') as f:
        pilot = json.load(f)
    p = read_plan(plan)
    assert pilot['plan_hash'] == plan_hash(p), 'the plan has changed since the pilot ran: run pilot.py again'
    assert len(pilot['seeds']) >= 3 and min(pilot['seeds']) >= 1000
    assert pilot['n'] <= p['max_seeds'] and pilot['n'] < min(pilot['seeds']), "the study's seeds, 0 to n - 1, never overlap the pilot's"
    m = len(p['hypotheses'])
    assert len(pilot['hypotheses']) == m
    for row in pilot['hypotheses']:
        assert row['needed'] == seeds_needed(row['sd'], p['sesoi'], p['alpha'] / m, p['power'])
