"""Tune every model on the validation films, test the winners once, and look beyond accuracy.

    python evaluate.py    # about ten seconds (half a minute in the browser); writes results/results.json,
                          # results/report.md and results/recommender.png
"""
import json
import os

import numpy as np

from recsys import (coverage, ease, ials, item_knn, leave_last_out, make_views, ndcg_at, popular_share, popularity,
                    ranks, recall_at, sampled_ranks, top_k)

QUICK = os.environ.get('AIML_QUICK') == '1'  # fewer settings for automated checks
K = 10
NEGATIVES = 100
LIGHT, HEAVY = 15, 40  # users with fewer than 15 training views, and with at least 40
REGS = [200, 2000] if QUICK else [50, 200, 500, 2000]
CONFIGS = [(16, 10.0), (32, 10.0)] if QUICK else [(16, 10.0), (32, 10.0), (64, 50.0)]


def candidates():
    """Every model to try, as (family, setting, fit), where fit(train) returns a matrix of scores."""
    def linear(reg):
        return lambda X: X @ ease(X, reg)

    def factorised(factors, reg):
        def fit(X):
            U, V = ials(X, factors, reg)
            return U @ V.T
        return fit

    return ([('Popularity', '', popularity), ('Item-kNN', 'shrink 10', item_knn)]
            + [('EASE', f'reg {r:g}', linear(r)) for r in REGS]
            + [('iALS', f'{f} factors, reg {r:g}', factorised(f, r)) for f, r in CONFIGS])


def tune(candidates, train, valid, k=K):
    """Fit every candidate and measure recall@k on the validation films; keep each family's best setting (the first,
    if two tie). Returns ({family: (setting, scores)}, [{'family', 'setting', 'recall'}, ...] for every candidate)."""
    best, table = {}, []
    for family, setting, fit in candidates:
        scores = fit(train)
        recall = recall_at(ranks(scores, train, valid), k)
        table.append({'family': family, 'setting': setting, 'recall': recall})
        if family not in best or recall > best[family][2]:
            best[family] = (setting, scores, recall)
    return {family: (setting, scores) for family, (setting, scores, _) in best.items()}, table


def evaluate(scores, train, valid, test, k=K):
    """Test metrics for one model (see the step's instructions)."""
    seen = train.copy()
    seen[np.arange(len(valid)), valid] = 1
    r = ranks(scores, seen, test)
    top = top_k(scores, seen, k)
    views = train.sum(axis=1)
    return {
        'recall': recall_at(r, k),
        'ndcg': ndcg_at(r, k),
        'sampled': recall_at(sampled_ranks(scores, seen, test, NEGATIVES), k),
        'coverage': coverage(top, train.shape[1]),
        'popular': popular_share(top, train),
        'light': recall_at(r[views < LIGHT], k),
        'heavy': recall_at(r[views >= HEAVY], k),
        'curve': [recall_at(r, j) for j in range(1, 101)],
    }


def matching_k(train, k=K, negatives=NEGATIVES):
    """The cutoff in the full ranking that a sampled hit rate@k really measures. Each sampled film stands for about
    (unseen films) / negatives films of the full ranking, so the top k of the sample is about the top
    k * unseen / negatives of the full list."""
    unseen = train.shape[1] - train.sum(axis=1).mean() - 2
    return int(round(k * unseen / negatives))


def example(data, train, valid, scores, model, views=20):
    """One user's history and recommendations in words: the first user with `views` training views."""
    user = int(np.argmax(train.sum(axis=1) == views))
    mine = data['user'] == user
    history = data['item'][mine][np.argsort(data['step'][mine])]
    seen = train.copy()
    seen[np.arange(len(valid)), valid] = 1
    name = lambda i: f"{data['titles'][i]} ({data['genres'][i]})"
    genres = [data['genres'][i] for i in np.flatnonzero(train[user])]
    favourites = sorted(set(genres), key=lambda g: (-genres.count(g), g))[:2]
    return {'user': user, 'model': model, 'views': views,
            'favourites': [f'{g} ({genres.count(g)})' for g in favourites],
            'recent': [name(i) for i in history[-6:-2]],
            'recommended': [name(i) for i in top_k(scores, seen, 5)[user]]}


def report(results):
    pct = lambda x: f'{100 * x:.1f}%'
    m = results['matching_k']
    models = results['models']
    lines = [
        f"{results['users']:,} users, {results['items']} films and {results['views']:,} views. Each model was tuned on each "
        f"user's second-to-last film and tested on their last. Coverage is the share of the catalogue that appears in "
        f"anyone's top {K}, and the share to the top 50 is the share of all recommendations that go to the 50 most-watched "
        f"films. Light users watched fewer than {LIGHT} films in training, and heavy users at least {HEAVY}.",
        '',
        f'| Model | Setting | Recall@{K} | NDCG@{K} | Coverage | Share to the top 50 | Light users | Heavy users |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for name, r in models.items():
        lines.append(f"| {name} | {r['setting'] or '–'} | {pct(r['recall'])} | {r['ndcg']:.3f} | {pct(r['coverage'])} | "
                     f"{pct(r['popular'])} | {pct(r['light'])} | {pct(r['heavy'])} |")
    lines += [
        '',
        f'The same models, measured three ways: as above; with random films held out instead of each user\'s last; and '
        f'with each held-out film ranked against {NEGATIVES} sampled films instead of the whole catalogue. Recall@{m} is '
        f'what the sampled hit rate really measures.',
        '',
        f'| Model | Recall@{K}, last films held out | Recall@{K}, random films held out | Sampled hit rate@{K} | Recall@{m} |',
        '|---|---|---|---|---|',
    ]
    for name, r in models.items():
        lines.append(f"| {name} | {pct(r['recall'])} | {pct(r['random'])} | {pct(r['sampled'])} | {pct(r['curve'][m - 1])} |")
    ex = results['example']
    lines += ['', f"**User {ex['user']}** watched {ex['views']} films in training, most often "
              + ' and '.join(ex['favourites']) + '. The last four were ' + '; '.join(ex['recent'])
              + f". {ex['model']} recommends " + '; '.join(ex['recommended']) + '.']
    return '\n'.join(lines) + '\n'


def plot(results, path='results/recommender.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = results['models']
    fig, (curves, bars) = plt.subplots(1, 2, figsize=(11, 4.3))
    for name, r in models.items():
        curves.plot(range(1, 101), r['curve'], label=name)
    for cut, label in ((K, f'k = {K}'), (results['matching_k'], f"k = {results['matching_k']}")):
        curves.axvline(cut, color='grey', ls=':', lw=1)
        curves.text(cut + 1, 0.02, label, color='grey', fontsize=8)
    curves.set(xlabel='k: length of the list', ylabel='recall@k (last film held out)', title='Where the held-out film lands',
               xlim=(1, 100), ylim=(0, 1))
    curves.legend(fontsize=8)
    names = list(models)
    ways = [('recall', 'last film held out', '#333333'), ('random', 'random films held out', '#9467bd'),
            ('sampled', f'ranked against {NEGATIVES} sampled films', '#17becf')]  # not the models' colours
    for j, (key, label, color) in enumerate(ways):
        bars.bar([i + (j - 1) * 0.27 for i in range(len(names))], [models[n][key] for n in names], 0.27, color=color, label=label)
    bars.set_xticks(range(len(names)))
    bars.set_xticklabels(names)
    bars.set(ylabel=f'recall@{K} or hit rate@{K}', title='The same models, measured three ways', ylim=(0, 1))
    bars.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs('results', exist_ok=True)
    data = make_views()
    train, valid, test = leave_last_out(data)
    found = candidates()
    best, table = tune(found, train, valid)
    for row in table:
        print(f"validation recall@{K}  {row['family']:10s} {row['setting']:22s} {row['recall']:.3f}")
    models = {}
    random_train, random_valid, random_test = leave_last_out(data, random=True)
    for family, (setting, scores) in best.items():
        models[family] = {'setting': setting, **evaluate(scores, train, valid, test)}
        fit = next(f for fam, s, f in found if fam == family and s == setting)
        models[family]['random'] = evaluate(fit(random_train), random_train, random_valid, random_test)['recall']
        print(f"test recall@{K}  {family:10s} {models[family]['recall']:.3f}   (random split {models[family]['random']:.3f})")
    winner = max(models, key=lambda f: models[f]['recall'])
    results = {'users': data['n_users'], 'items': data['n_items'], 'views': int(len(data['user'])),
               'matching_k': matching_k(train), 'validation': table, 'models': models, 'winner': winner,
               'example': example(data, train, valid, best[winner][1], winner), 'quick': QUICK}
    pop, top = models['Popularity'], models[winner]
    inflation = [m['random'] / m['recall'] - 1 for m in models.values()]  # how much the random split flatters
    results['headline'] = {'best': winner, 'best_recall': top['recall'], 'popularity_recall': pop['recall'],
                           'best_coverage': top['coverage'], 'popularity_coverage': pop['coverage'],
                           'inflation_low': min(inflation), 'inflation_high': max(inflation),
                           'lift': top['recall'] / pop['recall'], 'sampled_lift': top['sampled'] / pop['sampled']}
    with open('results/results.json', 'w') as f:
        json.dump(results, f, indent=1)
    text = report(results)
    with open('results/report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    plot(results)
    print(text)


if __name__ == '__main__':
    main()
