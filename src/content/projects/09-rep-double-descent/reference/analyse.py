"""Turn the double-descent claim into checks that could fail, and write the verdict.

    python analyse.py   # reads results/sweep.json; writes results/verdict.json and results/report.md
"""
import json


def regime_best(ps, errors, n, side):
    """The (p, error) with the lowest error among sizes strictly below n (side='under') or strictly above it ('over')."""
    pairs = [(p, e) for p, e in zip(ps, errors) if (p < n if side == 'under' else p > n)]
    return min(pairs, key=lambda pe: pe[1])


def verdict(summary):
    """Every number and check the report needs (see the step's instructions)."""
    ps, test, ridge, n = summary['ps'], summary['test'], summary['ridge_test'], summary['n_train']
    i = max(range(len(ps)), key=lambda k: test[k])
    peak_p, peak_error = ps[i], test[i]
    classical = regime_best(ps, test, n, 'under')
    modern = regime_best(ps, test, n, 'over')
    ridge_best = min(e for p, e in zip(ps, ridge) if p >= n / 2)
    return {
        'peak_p': peak_p,
        'peak_error': float(peak_error),
        'classical_best': classical,
        'modern_best': modern,
        'peak_ratio': float(peak_error / classical[1]),
        'peak_at_threshold': bool(0.8 * n <= peak_p <= 1.25 * n),
        'peak_is_high': bool(peak_error / classical[1] > 3),
        'modern_beats_classical': bool(modern[1] < classical[1]),
        'ridge_removes_peak': bool(ridge[i] <= 1.5 * ridge_best),
    }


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
