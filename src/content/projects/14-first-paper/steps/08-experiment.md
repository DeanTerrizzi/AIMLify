---
id: experiment
title: Run the study
file: experiment.py
kind: run
run: experiment.py
xp: 80
minutes: 35
timeout: 900
---
--- prompt
This is the study itself. `experiment.py` locks your plan, trains every configuration with seeds 0 to $n - 1$ (with $n$ from the pilot), runs your preregistered tests, and writes everything your paper needs. Write the function that runs those tests, **`confirmatory(table, factors, hypotheses, sesoi, alpha, scale=1.0)`**. It returns one dict per hypothesis, in order.

- Every interval is at level $1 - \alpha/m$ for $m$ hypotheses: Bonferroni again, now for the intervals. With 4 hypotheses that's 98.75%, and then all four intervals contain their true effects together with probability at least 95%.
- For each hypothesis `h`: `d = effect(table, factors, h) * scale`, where `scale` turns accuracies into points, and `estimate, low, high = mean_ci(d, level)`.
- The dict holds `name` and `predict`, copied from `h`; `estimate`, `low`, `high` and `level`; `verdict`, which is `verdict(low, high, sesoi)`; `supported`, which is `supports(h['predict'], low, high, sesoi)`; and `wins`, which is `win_rate(d)`.

Then press **Run experiment.py**. With the default plan it takes about half a minute: 8 configurations × 40 seeds. Every run is saved as it finishes, so if the script stops with an error part-way, fix it and run it again: it picks up where it stopped. When it's done, read `results/findings.md` and look at the figure. Which predictions held?

**The lock.** The first run that gets as far as the findings locks your plan: `results/plan-lock.json` keeps the plan, its hash and the date. If you change the plan after that, the paper's method section says that its tests were chosen after the results were known, and should be read as exploratory. That isn't a penalty. It's the difference between a test and a description, and saying which one you did is what makes a paper worth trusting.

Besides your tests, the script reports every main effect and two-way interaction in an **exploratory** appendix, with unadjusted 95% intervals. That's where surprises go: as leads for the next study, not as findings of this one.

Then write your paper. The project's finish page asks for the abstract, introduction, discussion, limitations, conclusion and references, and the README puts them around your tables and figure. Write the abstract last.
--- starter
"""The study: every configuration in the plan, trained with fresh seeds, then the preregistered tests and the
tables, sentences and figure for the paper.

    python pilot.py && python experiment.py   # writes everything in results/ that README.md is built from

The first run that gets as far as the findings locks the plan: results/plan-lock.json keeps the plan, its hash
and the date. If the plan changes after that, the paper says so.
"""
import datetime
import json
import os

import plan
from lab import (UNITS, cells, check_plan, describe, effect, grid, mean_ci, plan_hash, read_plan, run_all,
                 sentence, supports, verdict, win_rate)
from lab.report import exploratory_md, explore, figure, findings_md, method_md, plan_md

LOCK = 'results/plan-lock.json'
PAPER = 'results/paper.json'


def confirmatory(table, factors, hypotheses, sesoi, alpha, scale=1.0):
    """The preregistered tests: one dict per hypothesis, in order.

    With m = len(hypotheses), every interval is at level 1 - alpha / m (Bonferroni), so that the chance of any of the
    m intervals missing its true value is at most alpha. For each hypothesis h, with d = effect(table, factors, h)
    * scale and (estimate, low, high) = mean_ci(d, level), the dict holds: name (h['name']), predict (h['predict']),
    estimate, low, high, level, verdict (verdict(low, high, sesoi)), supported (supports(h['predict'], low, high,
    sesoi)) and wins (win_rate(d))."""
    # TODO
    raise NotImplementedError('confirmatory')


def lock_plan(p):
    """Lock the plan. Until a run has got as far as the findings (results/paper.json), the lock follows the plan;
    after that it never changes. Returns (lock, changed): the lock, and whether the plan now differs from it."""
    current = plan_hash(p)
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    if os.path.exists(LOCK) and os.path.exists(PAPER):
        with open(LOCK) as f:
            lock = json.load(f)
    else:
        lock = {'hash': current, 'date': datetime.date.today().isoformat(), 'plan': p}
        with open(LOCK, 'w') as f:
            json.dump(lock, f, indent=2)
    return lock, lock['hash'] != current


def main():
    p = read_plan(plan)
    problems = check_plan(p)
    if problems:
        raise SystemExit('Fix plan.py first:\n- ' + '\n- '.join(problems))
    if not os.path.exists('results/pilot.json'):
        raise SystemExit('Run pilot.py first: it works out how many seeds the study needs.')
    with open('results/pilot.json') as f:
        pilot = json.load(f)
    if pilot['plan_hash'] != plan_hash(p):
        raise SystemExit('The plan has changed since the pilot ran. Run pilot.py again.')
    lock, changed = lock_plan(p)

    scale, unit, digits, what = UNITS[p['metric']]
    seeds = list(range(pilot['n']))
    records = run_all(grid(p['factors'], p['fixed']), seeds)
    seeds, table = cells(records, p['factors'], p['metric'])
    results = confirmatory(table, p['factors'], p['hypotheses'], p['sesoi'], p['alpha'], scale)
    for r, h in zip(results, p['hypotheses']):
        subject, change = describe(h, p['metric'])
        r['sentence'] = sentence(subject, change, r['estimate'], r['low'], r['high'], p['sesoi'], r['level'], unit, digits)
        print(r['sentence'])

    outputs = {
        'results/method.md': method_md(p, len(seeds), lock, changed, plan_hash(p),
                                       sum(r['metrics']['diverged'] for r in records)),
        'results/findings.md': findings_md(results, p, seeds, table),
        'results/exploratory.md': exploratory_md(explore(table, p['factors'], scale), p),
        'results/plan.md': plan_md(lock['plan'], lock, changed),
    }
    for path, text in outputs.items():
        with open(path, 'w') as f:
            f.write(text)
    figure(results, seeds, table, p, 'results/figure.png')
    paper = {
        'title': p['title'], 'question': p['question'], 'seeds': len(seeds), 'runs': len(records),
        'configurations': len(table), 'hypotheses': len(results), 'supported': sum(r['supported'] for r in results),
        'plan_hash': plan_hash(p), 'locked': lock['date'], 'changed': changed, 'tests': results,
    }
    with open(PAPER, 'w') as f:
        json.dump(paper, f, indent=2)
    print(f"{paper['supported']} of {paper['hypotheses']} predictions supported, from {paper['runs']:,} runs."
          + (' The plan changed after it was locked, so the paper marks these tests as exploratory.' if changed else ''))


if __name__ == '__main__':
    main()
--- hint
`level = 1 - alpha / len(hypotheses)`, computed once. Then loop over the hypotheses: `d = effect(table, factors, h) * scale` and `estimate, low, high = mean_ci(d, level)`.
--- hint
Build each dict with all nine keys: `name`, `predict`, `estimate`, `low`, `high`, `level`, `verdict`, `supported` and `wins`. `verdict` and `supports` both take the interval and `sesoi`; `supports` takes the prediction first.
--- tests
import json
import os

import numpy as np
import pytest

import plan
from experiment import confirmatory
from lab import mean_ci, plan_hash, read_plan, verdict

FACTORS = {'warmup': [0.0, 0.1], 'lr': [0.05, 0.25]}
WHY = 'a reason written before the study ran, as it should be'
HYPOTHESES = [
    {'name': 'low', 'factor': 'warmup', 'from': 0.0, 'to': 0.1, 'where': {'lr': 0.05}, 'predict': '0', 'why': WHY},
    {'name': 'high', 'factor': 'warmup', 'from': 0.0, 'to': 0.1, 'where': {'lr': 0.25}, 'predict': '+', 'why': WHY},
    {'name': 'more', 'factor': 'warmup', 'from': 0.0, 'to': 0.1, 'across': ['lr', 0.05, 0.25], 'predict': '-', 'why': WHY},
]


def toy_table():
    """30 seeds. Warmup adds 0.2 points at lr 0.05 and 2 points at lr 0.25, plus noise."""
    rng = np.random.default_rng(0)
    luck = rng.normal(0.75, 0.02, 30)
    return {(0.0, 0.05): luck, (0.1, 0.05): luck + 0.002 + rng.normal(0, 0.002, 30),
            (0.0, 0.25): luck - 0.03, (0.1, 0.25): luck - 0.01 + rng.normal(0, 0.01, 30)}


def test_confirmatory_tests_every_hypothesis():
    table = toy_table()
    out = confirmatory(table, FACTORS, HYPOTHESES, sesoi=1.0, alpha=0.05, scale=100)
    assert [r['name'] for r in out] == ['low', 'high', 'more'] and [r['predict'] for r in out] == ['0', '+', '-']
    assert all(r['level'] == pytest.approx(1 - 0.05 / 3) for r in out), 'Bonferroni: every interval at 1 - alpha / m'
    d = (table[(0.1, 0.25)] - table[(0.0, 0.25)]) * 100
    assert (out[1]['estimate'], out[1]['low'], out[1]['high']) == pytest.approx(mean_ci(d, 1 - 0.05 / 3))
    assert [r['verdict'] for r in out] == ['increase', 'increase', 'increase']
    assert [r['supported'] for r in out] == [True, True, False], "a real but tiny effect still supports '0'"
    assert out[1]['wins'] > 0.9 and 0 <= out[0]['wins'] <= 1


def test_the_study_followed_its_plan():
    with open('results/pilot.json') as f:
        pilot = json.load(f)
    with open('results/paper.json') as f:
        paper = json.load(f)
    with open('results/plan-lock.json') as f:
        lock = json.load(f)
    p = read_plan(plan)
    assert lock['hash'] == plan_hash(lock['plan']), 'the lock holds the plan as it was locked'
    assert paper['seeds'] == pilot['n'], "the study used the pilot's number of seeds"
    assert paper['runs'] == paper['seeds'] * paper['configurations']
    assert len(paper['tests']) == len(p['hypotheses'])
    for r in paper['tests']:
        assert r['level'] == pytest.approx(1 - p['alpha'] / len(p['hypotheses']))
        assert r['verdict'] == verdict(r['low'], r['high'], p['sesoi'])


def test_the_paper_has_every_part():
    for name in ('method.md', 'findings.md', 'exploratory.md', 'plan.md', 'pilot.md', 'figure.png'):
        assert os.path.exists(f'results/{name}'), f'results/{name} is missing: run experiment.py'
    with open('results/findings.md') as f:
        assert f.read().count('\n- **H') == len(plan.HYPOTHESES), 'one sentence per hypothesis'
