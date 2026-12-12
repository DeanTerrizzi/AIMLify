"""Test DPO's claims, and the problem with labels that are never wrong.

    python analyse.py   # reads results/results.json; writes results/verdict.json and results/report.md
"""
import json

import numpy as np


def shortfall(rows, best):
    """For each run, how much less true reward it earned than the best possible policy with the same KL from the
    reference. `best` is {'kl', 'reward'} in order of increasing KL."""
    return [float(np.interp(r['kl'], best['kl'], best['reward']) - r['reward']) for r in rows]


def verdict(results):
    """The numbers and checks for the report (see the step's instructions)."""
    dpo = results['dpo']
    sizes = sorted({r['n'] for r in dpo})
    gaps = np.array(shortfall(dpo, results['best']))
    n = np.array([r['n'] for r in dpo])
    by_size = [{'n': int(s), 'shortfall': float(gaps[n == s].mean()),
                'agreement': float(np.mean([r['agreement'] for r in dpo if r['n'] == s]))} for s in sizes]
    certain = sorted(results['certain'], key=lambda r: r['beta'])
    first, last = certain[0], certain[-1]
    v = {
        'rl_gap': max(r['gap'] for r in results['rl']),
        'rlhf_gap': max(r['gap_to_rlhf'] for r in dpo),
        'by_size': by_size,
        'smallest_n': by_size[0]['n'],
        'largest_n': by_size[-1]['n'],
        'shortfall_smallest': by_size[0]['shortfall'],
        'shortfall_largest': by_size[-1]['shortfall'],
        'shortfall_ratio': by_size[-1]['shortfall'] / by_size[0]['shortfall'],
        'agreement_largest': by_size[-1]['agreement'],
        'largest_beta': last['beta'],
        'beta_range': last['beta'] / first['beta'],
        'certain_vs_noisy': last['dpo'] / last['dpo_noisy'],
        'dpo_kept': last['dpo'] / first['dpo'],
        'noisy_kept': last['dpo_noisy'] / first['dpo_noisy'],
        'ipo_kept': last['ipo'] / first['ipo'],
    }
    v['rl_finds_formula'] = v['rl_gap'] <= 0.01
    v['dpo_matches_rlhf'] = v['rlhf_gap'] <= 0.01
    v['more_data_helps'] = v['shortfall_ratio'] <= 0.5
    v['certain_labels_defeat_beta'] = v['certain_vs_noisy'] >= 5
    v['ipo_keeps_control'] = v['ipo_kept'] <= 0.1
    return v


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
