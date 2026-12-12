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
    level = 1 - alpha / len(hypotheses)
    results = []
    for h in hypotheses:
        d = effect(table, factors, h) * scale
        estimate, low, high = mean_ci(d, level)
        results.append({'name': h['name'], 'predict': h['predict'], 'estimate': estimate, 'low': low, 'high': high,
                        'level': level, 'verdict': verdict(low, high, sesoi),
                        'supported': supports(h['predict'], low, high, sesoi), 'wins': win_rate(d)})
    return results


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
