"""Turn the paper's claims into checks that could fail, and write the verdict.

    python analyse.py   # reads results/results.json; writes results/verdict.json and results/report.md
"""
import json


def find(results, name, weight_decay=0.0):
    """The result with this name and weight decay."""
    for r in results:
        if r['name'] == name and r['weight_decay'] == weight_decay:
            return r
    raise KeyError(f'{name} (weight decay {weight_decay})')


def spearman(xs, ys):
    """Spearman's rank correlation of two equal-length lists without ties (the correlation of their ranks)."""
    n = len(xs)
    rank = lambda v: {i: r for r, i in enumerate(sorted(range(n), key=lambda k: v[k]))}
    rx, ry = rank(xs), rank(ys)
    mean = (n - 1) / 2
    cov = sum((rx[i] - mean) * (ry[i] - mean) for i in range(n))
    var = sum((rx[i] - mean) ** 2 for i in range(n))
    return cov / var


def verdict(data):
    """The numbers and checks for the report (see the step's instructions)."""
    results = data['results']
    label_runs = sorted((r for r in results if r['name'].startswith('labels-') and r['weight_decay'] == 0), key=lambda r: float(r['name'][7:]))
    clean, noise = find(results, 'labels-0'), find(results, 'labels-1')
    regular = find(results, 'labels-1', max(r['weight_decay'] for r in results))
    gauss = find(results, 'gaussian')
    fractions = [float(r['name'][7:]) for r in label_runs]
    test = [r['test_acc'] for r in label_runs]
    fitted = lambda r: r['epochs_to_fit'] is not None
    slowdown = noise['epochs_to_fit'] / clean['epochs_to_fit'] if fitted(clean) and fitted(noise) else None
    return {
        'slowdown': slowdown,
        'test_by_fraction': [[f, t] for f, t in zip(fractions, test)],
        'everything_memorised': all(fitted(r) for r in results),
        'small_slowdown': bool(slowdown is not None and slowdown <= 10),
        'test_falls_to_chance': bool(spearman(fractions, test) < -0.9 and noise['test_acc'] <= 0.15),
        'weight_decay_does_not_stop_it': fitted(regular),
        'noise_inputs_fit_faster': bool(fitted(gauss) and fitted(noise) and gauss['epochs_to_fit'] < noise['epochs_to_fit']),
    }


def report(data, v):
    yes = lambda ok: 'yes' if ok else '**no**'
    rows = ['| Condition | Epochs to memorise | Test accuracy |', '|---|---|---|']
    for r in data['results']:
        name = r['name'] + (f" + weight decay {r['weight_decay']:g}" if r['weight_decay'] else '')
        epochs = r['epochs_to_fit'] if r['epochs_to_fit'] is not None else f"not within {data['max_epochs']}"
        rows.append(f"| {name} | {epochs} | {r['test_acc']:.3f} |")
    slow = f"{v['slowdown']:.1f} times as many epochs" if v['slowdown'] else 'random labels were never fitted'
    checks = [
        '',
        '| Claim | Holds? |',
        '|---|---|',
        f"| The network memorises every condition, even random labels and pure noise | {yes(v['everything_memorised'])} |",
        f"| Random labels take only a small constant factor longer ({slow}) | {yes(v['small_slowdown'])} |",
        f"| Test accuracy falls steadily with label noise, to chance at 100% | {yes(v['test_falls_to_chance'])} |",
        f"| Weight decay doesn't stop it memorising random labels | {yes(v['weight_decay_does_not_stop_it'])} |",
        f"| Random inputs are memorised faster than random labels | {yes(v['noise_inputs_fit_faster'])} |",
    ]
    intro = f"A {data['hidden']}-unit network on {data['n_train']} training images, trained until every training image was classified correctly."
    return '\n'.join([intro, ''] + rows + checks) + '\n'


def main():
    with open('results/results.json') as f:
        data = json.load(f)
    v = verdict(data)
    with open('results/verdict.json', 'w') as f:
        json.dump(v, f, indent=1)
    text = report(data, v)
    with open('results/report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
