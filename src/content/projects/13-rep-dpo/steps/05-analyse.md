---
id: analyse
title: Did DPO hold up?
file: analyse.py
kind: run
run: analyse.py
xp: 80
minutes: 35
---
--- prompt
Now test the claims:

1. Policy gradient on the KL-regularised objective finds the formula $\pi_{\text{ref}}\, e^{r/\beta} / Z$, the result DPO is built on.
2. DPO gives the **same policy** as RLHF's reward model followed by reinforcement learning (Rafailov and others, 2023).
3. With more comparisons, DPO comes closer to the **best possible trade-off** between reward and drift.
4. When labellers never make mistakes, **β no longer holds DPO back** (Azar and others, 2024). With a certain label, DPO's loss keeps falling as the winner pulls further ahead, without end. So training pushes every loser's probability toward zero, whatever β is.
5. **IPO's τ still controls the drift** on those labels, because IPO's loss stops rewarding a winner once it's $1/(2\tau)$ ahead.

The report is written. Write:

1. **`shortfall(rows, best)`**: for each row, the best possible reward at the row's KL, minus the row's true reward. `np.interp(row['kl'], best['kl'], best['reward'])` reads the best curve at that KL. Comparing at equal KL is fairer than comparing at equal β, because a policy that drifts further should earn more.
2. **`verdict(results)`**, which returns:
   - `rl_gap`, the largest `gap` in `results['rl']`, and `rlhf_gap`, the largest `gap_to_rlhf` in `results['dpo']`;
   - `by_size`: for each data size, smallest first, `{'n', 'shortfall', 'agreement'}`, the means over all its rows. Also `smallest_n`, `largest_n`, `shortfall_smallest`, `shortfall_largest`, `shortfall_ratio` (largest over smallest) and `agreement_largest`;
   - from `results['certain']`, taken in order of β: `largest_beta`; `beta_range`, the largest β over the smallest; `certain_vs_noisy`, DPO's KL on certain labels over its KL on noisy labels at the largest β; and `dpo_kept`, `noisy_kept` and `ipo_kept`, each method's KL at the largest β over its KL at the smallest;
   - five booleans: `rl_finds_formula` (`rl_gap` is at most 0.01), `dpo_matches_rlhf` (`rlhf_gap` is at most 0.01), `more_data_helps` (`shortfall_ratio` is at most 0.5), `certain_labels_defeat_beta` (`certain_vs_noisy` is at least 5) and `ipo_keeps_control` (`ipo_kept` is at most 0.1).

Press **Run analyse.py** and read `results/report.md`. Real labels are human choices, not certainties. But most pairs of responses are compared only once, and to DPO a single comparison looks just as certain as a thousand that agree. What could you do about that?
--- starter
"""Test DPO's claims, and the problem with labels that are never wrong.

    python analyse.py   # reads results/results.json; writes results/verdict.json and results/report.md
"""
import json

import numpy as np


def shortfall(rows, best):
    """For each run, how much less true reward it earned than the best possible policy with the same KL from the
    reference. `best` is {'kl', 'reward'} in order of increasing KL."""
    # TODO
    raise NotImplementedError('shortfall')


def verdict(results):
    """The numbers and checks for the report (see the step's instructions)."""
    # TODO
    raise NotImplementedError('verdict')


def report(results, v):
    yes = lambda ok: 'yes' if ok else '**no**'
    pct = lambda x: f'{100 * x:.1f}%'
    lines = [
        f"The reference policy earns a true reward of {results['reference_reward']:.3f}. Always picking each prompt's best "
        f"response would earn {results['top_reward']:.3f}.",
        '',
        '| Comparisons | Shortfall from the best trade-off | Response pairs the implied reward orders correctly |',
        '|---|---|---|',
    ]
    for row in v['by_size']:
        lines.append(f"| {row['n']:,} | {row['shortfall']:.3f} | {pct(row['agreement'])} |")
    lines += [
        '',
        f"With labels that are never wrong, raising β {v['beta_range']:.0f}-fold left DPO with {pct(v['dpo_kept'])} of its KL "
        f"from the reference. With noisy labels it kept {pct(v['noisy_kept'])}, and IPO kept {pct(v['ipo_kept'])}.",
        '',
        '| Claim | Holds? |',
        '|---|---|',
        f"| Policy gradient on the KL-regularised objective finds the formula π_ref · e^(r/β) / Z (largest distance {pct(v['rl_gap'])}) | {yes(v['rl_finds_formula'])} |",
        f"| DPO gives the same policy as a reward model followed by reinforcement learning (largest distance {pct(v['rlhf_gap'])}) | {yes(v['dpo_matches_rlhf'])} |",
        f"| More comparisons bring DPO closer to the best trade-off (the shortfall shrinks to {pct(v['shortfall_ratio'])} of its size from {v['smallest_n']:,} to {v['largest_n']:,}) | {yes(v['more_data_helps'])} |",
        f"| With labels that are never wrong, β no longer holds DPO back (at β = {v['largest_beta']:g} it drifts {v['certain_vs_noisy']:.1f} times as far as with noisy labels) | {yes(v['certain_labels_defeat_beta'])} |",
        f"| IPO's τ still controls the drift on those labels (it keeps {pct(v['ipo_kept'])} of its KL as τ grows {v['beta_range']:.0f}-fold) | {yes(v['ipo_keeps_control'])} |",
    ]
    return '\n'.join(lines) + '\n'


def main():
    with open('results/results.json') as f:
        results = json.load(f)
    v = verdict(results)
    with open('results/verdict.json', 'w') as f:
        json.dump(v, f, indent=1)
    text = report(results, v)
    with open('results/report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
--- hint
`gaps = np.array(shortfall(results['dpo'], results['best']))` and `n = np.array([r['n'] for r in results['dpo']])` let you average one data size's shortfalls with `gaps[n == size].mean()`. Convert numbers to plain `int` and `float` so they can be saved as JSON.
--- hint
Sort the certain-label rows with `rows = sorted(results['certain'], key=lambda r: r['beta'])`. Then `rows[0]` and `rows[-1]` have the smallest and largest β, and `rows[-1]['dpo'] / rows[-1]['dpo_noisy']` is `certain_vs_noisy`.
--- tests
import json
import os

import numpy as np
import pytest

from analyse import shortfall, verdict

BEST = {'kl': [0.0, 1.0, 2.0], 'reward': [0.0, 1.0, 1.5]}
CERTAIN = [{'beta': b, 'dpo': 2.0 - 0.1 * i, 'ipo': 1.0 / 10 ** i, 'dpo_noisy': 1.0 / 2 ** i} for i, b in enumerate((0.1, 1.0, 10.0))]


def results(behind=lambda n: 0.4 / np.sqrt(n / 250), certain=CERTAIN[::-1]):
    dpo = []
    for n in (250, 1000, 4000):
        for seed in (0, 1):
            for beta, k in ((0.5, 1.5), (2.0, 0.5)):
                reward = float(np.interp(k, BEST['kl'], BEST['reward'])) - behind(n)
                dpo.append({'n': n, 'seed': seed, 'beta': beta, 'kl': k, 'reward': reward, 'gap_to_rlhf': 1e-12 * n,
                            'agreement': 0.7 + n / 40000})
    return {'best': BEST, 'rl': [{'gap': 0.002}, {'gap': 0.004}], 'dpo': dpo, 'certain': certain}


def test_shortfall():
    rows = [{'kl': 0.5, 'reward': 0.3}, {'kl': 1.5, 'reward': 1.25}, {'kl': 3.0, 'reward': 1.0}]
    assert np.allclose(shortfall(rows, BEST), [0.2, 0.0, 0.5]), 'read the best curve at each KL; past its end, use its last value'


def test_the_numbers():
    v = verdict(results())
    assert abs(v['rl_gap'] - 0.004) < 1e-12 and abs(v['rlhf_gap'] - 4e-9) < 1e-15
    assert [row['n'] for row in v['by_size']] == [250, 1000, 4000]
    assert np.allclose([row['shortfall'] for row in v['by_size']], [0.4, 0.2, 0.1])
    assert v['smallest_n'] == 250 and v['largest_n'] == 4000 and abs(v['shortfall_ratio'] - 0.25) < 1e-9
    assert abs(v['agreement_largest'] - 0.8) < 1e-9
    assert v['largest_beta'] == 10.0 and abs(v['beta_range'] - 100) < 1e-9, 'take the certain-label rows in order of beta'
    assert abs(v['certain_vs_noisy'] - 7.2) < 1e-9 and abs(v['dpo_kept'] - 0.9) < 1e-9
    assert abs(v['noisy_kept'] - 0.25) < 1e-9 and abs(v['ipo_kept'] - 0.01) < 1e-9
    for check in ('rl_finds_formula', 'dpo_matches_rlhf', 'more_data_helps', 'certain_labels_defeat_beta', 'ipo_keeps_control'):
        assert v[check], check
    json.dumps(v, allow_nan=False)


def test_the_checks_can_fail():
    same = [{'beta': b, 'dpo': 1.0 / 10 ** i, 'ipo': 1.0, 'dpo_noisy': 1.0 / 10 ** i} for i, b in enumerate((0.1, 1.0, 10.0))]
    v = verdict(results(behind=lambda n: 0.3, certain=same))
    assert not v['more_data_helps'] and not v['certain_labels_defeat_beta'] and not v['ipo_keeps_control']


def test_the_report_was_written():
    if not os.path.exists('results/verdict.json'):
        pytest.fail('No verdict yet: run experiment.py, then press "Run analyse.py", then run the tests again.')
    with open('results/report.md', encoding='utf-8') as f:
        assert '| Claim |' in f.read()
