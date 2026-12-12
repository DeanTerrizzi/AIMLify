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
    m = len(sds)
    needed = [seeds_needed(sd, sesoi, alpha / m, power) for sd in sds]
    n = min(max_seeds, max(min_seeds, max(needed)))
    return n, needed, [detectable(sd, n, alpha / m, power) for sd in sds]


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
