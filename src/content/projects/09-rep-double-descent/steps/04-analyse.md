---
id: analyse
title: Test the claim
file: analyse.py
kind: run
run: analyse.py
xp: 70
minutes: 35
---
--- prompt
A plot that looks right isn't a replication. Turn the claim into checks that could fail, then let the numbers decide. The claim has four parts, the first three from Belkin and others:

1. Test error **peaks at the interpolation threshold**, where $p \approx n$.
2. The peak is **high**: far above the best model below the threshold.
3. Past the threshold, error **falls again**, and the best large model beats the best small one. This is the "modern" regime.
4. The peak comes from fitting noise with a nearly singular system, so **regularisation removes it** (Nakkiran and others 2021).

Write:

- **`regime_best(ps, errors, n, side)`**: the `(p, error)` pair with the lowest error among sizes strictly below `n` (`side='under'`) or strictly above it (`side='over'`).
- **`verdict(summary)`**, which returns a dictionary with:
  - `peak_p` and `peak_error`: where the minimum-norm test error is highest, and how high;
  - `classical_best` and `modern_best`: the best `(p, error)` under and over the threshold;
  - `peak_ratio`: the peak error divided by the classical best error;
  - four booleans: `peak_at_threshold` (`0.8 n <= peak_p <= 1.25 n`), `peak_is_high` (`peak_ratio > 3`), `modern_beats_classical`, and `ridge_removes_peak`, which is true when the ridge test error at `peak_p` is at most 1.5 times the ridge's own best error over the sizes with `p >= n / 2`.

Return plain Python numbers and booleans (wrap them with `float()` and `bool()` if you use NumPy), because `main()` saves them as JSON in `results/verdict.json`, then writes `results/report.md`.

Press **Run analyse.py**, read the report, and write your verdict. If a check fails, don't adjust the thresholds until it passes. Say that it failed, and explain why.
--- starter
"""Turn the double-descent claim into checks that could fail, and write the verdict.

    python analyse.py   # reads results/sweep.json; writes results/verdict.json and results/report.md
"""
import json


def regime_best(ps, errors, n, side):
    """The (p, error) with the lowest error among sizes strictly below n (side='under') or strictly above it ('over')."""
    # TODO
    raise NotImplementedError('regime_best')


def verdict(summary):
    """Every number and check the report needs (see the step's instructions)."""
    # TODO
    raise NotImplementedError('verdict')


def report(summary, v):
    yes = lambda ok: 'yes' if ok else '**no**'
    n = summary['n_train']
    ridge_at_peak = summary['ridge_test'][summary['ps'].index(v['peak_p'])]
    lines = [
        f"Random ReLU features fitted to {n} noisy training points (noise {summary['noise']:g}), tested on fresh points. "
        f"Medians over {summary['seeds']} seeds.",
        '',
        '| Part of the claim | Result | Holds? |',
        '|---|---|---|',
        f"| Test error peaks at the threshold, p = n = {n} | peak at p = {v['peak_p']} | {yes(v['peak_at_threshold'])} |",
        f"| The peak is far above the best smaller model | {v['peak_ratio']:.1f} times the best error below n | {yes(v['peak_is_high'])} |",
        f"| The best large model beats the best small one | {v['modern_best'][1]:.3f} at p = {v['modern_best'][0]}, against {v['classical_best'][1]:.3f} at p = {v['classical_best'][0]} | {yes(v['modern_beats_classical'])} |",
        f"| Ridge (lambda = {summary['ridge']:g}) removes the peak | ridge test error at p = {v['peak_p']}: {ridge_at_peak:.3f} | {yes(v['ridge_removes_peak'])} |",
    ]
    return '\n'.join(lines) + '\n'


def main():
    with open('results/sweep.json') as f:
        summary = json.load(f)
    v = verdict(summary)
    with open('results/verdict.json', 'w') as f:
        json.dump(v, f, indent=1)
    text = report(summary, v)
    with open('results/report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
--- hint
`pairs = [(p, e) for p, e in zip(ps, errors) if p < n]` keeps the sizes below the threshold (use `p > n` for the other side); then `min(pairs, key=lambda pair: pair[1])` picks the best one.
--- hint
Find the index of the peak with `i = max(range(len(ps)), key=lambda k: test[k])`, so you can read `summary['ridge_test'][i]` at the same size. The ridge's own best is `min(e for p, e in zip(ps, ridge) if p >= n / 2)`.
--- tests
import json
import os

import pytest

from analyse import regime_best, verdict

PS = [10, 50, 90, 100, 110, 200, 1000]


def summary(test, ridge):
    return {'ps': PS, 'n_train': 100, 'test': test, 'ridge_test': ridge, 'train': [0.0] * 7, 'norm': [1.0] * 7, 'smin': [1.0] * 7, 'noise': 0.3, 'ridge': 0.01, 'seeds': 5}


def test_regime_best_excludes_the_threshold():
    errors = [5, 1, 3, 0.1, 4, 2, 0.5]
    assert tuple(regime_best(PS, errors, 100, 'under')) == (50, 1)
    assert tuple(regime_best(PS, errors, 100, 'over')) == (1000, 0.5), 'p = n itself belongs to neither side'


def test_a_textbook_curve_passes_every_check():
    v = verdict(summary([2, 0.6, 3, 18, 3, 0.6, 0.4], [2, 0.5, 0.45, 0.44, 0.45, 0.43, 0.41]))
    assert v['peak_p'] == 100 and v['peak_error'] == 18
    assert tuple(v['classical_best']) == (50, 0.6) and tuple(v['modern_best']) == (1000, 0.4)
    assert abs(v['peak_ratio'] - 30) < 1e-9
    assert v['peak_at_threshold'] and v['peak_is_high'] and v['modern_beats_classical'] and v['ridge_removes_peak']
    json.dumps(v)


def test_the_checks_can_fail():
    v = verdict(summary([1.0, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1], [1.0, 0.6, 0.7, 2.0, 0.9, 1.0, 1.2]))
    assert v['peak_p'] == 1000
    assert not v['peak_at_threshold'] and not v['peak_is_high'] and not v['modern_beats_classical'] and not v['ridge_removes_peak']


def test_the_report_was_written():
    if not os.path.exists('results/verdict.json'):
        pytest.fail('No verdict yet: run sweep.py, then press "Run analyse.py", then run the tests again.')
    with open('results/verdict.json') as f:
        v = json.load(f)
    assert v['peak_at_threshold'], 'for minimum-norm least squares, the peak at p = n is a mathematical certainty'
    with open('results/report.md', encoding='utf-8') as f:
        assert '| Part of the claim |' in f.read()
