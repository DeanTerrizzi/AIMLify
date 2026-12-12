---
id: evaluate
title: Evaluate it honestly
file: evaluate.py
kind: run
run: evaluate.py
xp: 70
minutes: 30
timeout: 900
---
--- prompt
`evaluate.py` lists the candidates: popularity, item-kNN, EASE with four strengths of regularisation, and iALS in three sizes. Write the two functions that turn them into results:

1. **`tune(candidates, train, valid, k=10)`**. Fit every candidate on `train` and measure its recall@k on the **validation** films, with only `train` marked as seen. Keep each family's best setting, the first one if two tie. Return the winners as `{family: (setting, scores)}`, and a table of every candidate as a list of `{'family', 'setting', 'recall'}`. The test films stay untouched until the end, so the numbers you report weren't tuned on them.
2. **`evaluate(scores, train, valid, test, k=10)`**: the test metrics for one model. First mark each user's validation film as seen too, in a copy of `train`, because they've watched it. Then return a dict with:
   - `'recall'` and `'ndcg'` at k, from `ranks`;
   - `'sampled'`: recall@k of `sampled_ranks` with `NEGATIVES` negatives;
   - `'coverage'` and `'popular'`: `coverage` and `popular_share` of the top-k lists from `top_k`;
   - `'light'` and `'heavy'`: recall@k for the users with fewer than `LIGHT` training views, and for those with at least `HEAVY`;
   - `'curve'`: recall@j for j from 1 to 100, as a list.

Press **Run evaluate.py**. It takes about half a minute: it tunes every model, tests the winners, and refits them on a random split for comparison.

Before you look, predict two things. How much better will the random split make each model look? And `matching_k` estimates which cutoff a sampled hit rate@10 really measures: each of the 100 sampled films stands in for about 4.7 films of the full list, so the top 10 of the sample is roughly the top 47 of the catalogue. Will the numbers agree?
--- starter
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
    # TODO
    raise NotImplementedError('tune')


def evaluate(scores, train, valid, test, k=K):
    """Test metrics for one model (see the step's instructions)."""
    # TODO
    raise NotImplementedError('evaluate')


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
--- hint
`tune`: loop with `for family, setting, fit in candidates:`, then `scores = fit(train)` and `recall_at(ranks(scores, train, valid), k)`. Replace a family's best only when the new recall is strictly higher, so the first of a tie wins.
--- hint
`evaluate`: `seen = train.copy()`, then `seen[np.arange(len(valid)), valid] = 1`. Compute `r = ranks(scores, seen, test)` once and reuse it for recall, NDCG, the segments and the curve. For the segments, `views = train.sum(axis=1)` and `r[views < LIGHT]`. For coverage and popularity share, `top = top_k(scores, seen, k)`.
--- tests
import json
import os

import numpy as np
import pytest

from evaluate import HEAVY, LIGHT, evaluate, tune

USERS, FILMS = 4, 200


def toy():
    """Four users with 5, 25, 45 and 65 training views of films 10 to 199. User u's validation film is u and their
    test film is u + 4."""
    rng = np.random.default_rng(0)
    train = np.zeros((USERS, FILMS))
    for u in range(USERS):
        train[u, rng.choice(np.arange(10, FILMS), size=5 + 20 * u, replace=False)] = 1
    return train, np.arange(USERS), np.arange(USERS) + 4


def test_evaluate_hides_the_validation_film():
    train, valid, test = toy()
    scores = np.zeros((USERS, FILMS))
    scores[np.arange(USERS), valid] = 3.0  # the validation film first...
    scores[np.arange(USERS), test] = 2.0  # ...then the test film
    out = evaluate(scores, train, valid, test, k=1)
    assert out['recall'] == 1.0, 'mark each user\'s validation film as seen'
    assert out['ndcg'] == pytest.approx(1.0)
    assert out['sampled'] == 1.0
    assert out['coverage'] == pytest.approx(4 / FILMS), 'four users, four different top films'
    assert out['popular'] == 0.0, 'nobody watched films 0 to 9 in training'
    assert len(out['curve']) == 100 and out['curve'][0] == 1.0


def test_light_and_heavy_users_are_scored_separately():
    train, valid, test = toy()
    scores = np.random.default_rng(1).random((USERS, FILMS))
    scores[[0, 2], test[[0, 2]]] = 9.0  # users 0 and 2 find their film...
    scores[[1, 3], test[[1, 3]]] = -9.0  # ...and users 1 and 3 don't
    out = evaluate(scores, train, valid, test)
    assert out['recall'] == 0.5
    assert out['light'] == 1.0, f'only user 0 has fewer than {LIGHT} training views'
    assert out['heavy'] == 0.5, f'users 2 and 3 have at least {HEAVY}'
    curve = out['curve']
    assert curve[9] == out['recall'], 'curve[j - 1] is recall@j'
    assert all(a <= b for a, b in zip(curve, curve[1:]))


def lucky(n):
    """A fake model that ranks the validation film first for the first n toy users, and can't decide for the rest."""
    def fit(train):
        scores = np.zeros_like(train)
        scores[np.arange(n), np.arange(n)] = 1.0
        return scores
    return fit


def test_tune_keeps_each_familys_best_setting():
    train, valid, _ = toy()
    candidates = [('A', 'a1', lucky(1)), ('A', 'a2', lucky(3)), ('B', 'b1', lucky(2)), ('B', 'b2', lucky(2))]
    best, table = tune(candidates, train, valid)
    assert [(row['family'], row['setting']) for row in table] == [('A', 'a1'), ('A', 'a2'), ('B', 'b1'), ('B', 'b2')]
    assert [row['recall'] for row in table] == [0.25, 0.75, 0.5, 0.5], 'recall@10 on the validation films'
    assert best['A'][0] == 'a2' and best['A'][1].sum() == 3, 'return the winning setting and its scores'
    assert best['B'][0] == 'b1', 'keep the first of a tie'


def test_results_tell_a_consistent_story():
    assert os.path.exists('results/results.json'), 'run evaluate.py first'
    with open('results/results.json') as f:
        results = json.load(f)
    models = results['models']
    assert set(models) == {'Popularity', 'Item-kNN', 'EASE', 'iALS'}
    m = results['matching_k']
    for name, r in models.items():
        assert r['random'] > r['recall'], f'{name}: a random split should flatter it'
        assert abs(r['sampled'] - r['curve'][m - 1]) < 0.05, f'{name}: sampled hit rate@10 should be close to recall@{m}'
    best, pop = models[results['winner']], models['Popularity']
    assert best['recall'] > 1.5 * pop['recall'] and best['coverage'] > 3 * pop['coverage']
