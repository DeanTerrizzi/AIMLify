"""Synthetic viewing data for a small streaming service: who watched which film, in what order.

Real datasets with this structure exist, but their licences don't allow sharing them in a public repository, so
this generator builds one with the features that make recommendation hard:

- tastes and films live in a hidden 16-dimensional space; each film has one of eight genres, which pulls it along
  that genre's direction, so most people have a favourite genre or two;
- a few films are hugely popular and most are rarely watched (a long tail);
- a few users watch a lot, and most watch a little;
- tastes drift: each user's viewing moves through four stages, so their last films differ from their first.
"""
import numpy as np

GENRES = ['action', 'comedy', 'drama', 'horror', 'romance', 'sci-fi', 'documentary', 'animation']
FIRST = ['The Last', 'Silent', 'Midnight', 'Broken', 'Golden', 'Hidden', 'Northern', 'Electric', 'Paper', 'Velvet',
         'Iron', 'Little', 'Endless', 'Burning', 'Quiet', 'Wild']
SECOND = ['Harbour', 'Orchard', 'Signal', 'Kingdom', 'Garden', 'Frontier', 'Letters', 'Machine', 'River', 'Summer',
          'Station', 'Promise', 'Tide', 'Circus', 'Engine', 'Lantern', 'Island', 'Echo', 'Dynasty', 'Parade']


def make_views(n_users=2000, n_items=500, factors=16, seed=0):
    """A dict with arrays 'user', 'item' and 'step' (the position of the view in that user's history), plus
    'n_users', 'n_items', 'titles' and 'genres'."""
    rng = np.random.default_rng(seed)
    tastes = rng.normal(size=(n_users, factors))
    drift = rng.normal(size=(n_users, factors))
    genre = rng.integers(len(GENRES), size=n_items)
    films = rng.normal(size=(n_items, factors)) * 2 / np.sqrt(factors)
    films[np.arange(n_items), genre] += 1.5
    appeal = -np.log(np.arange(1, n_items + 1))[rng.permutation(n_items)]
    counts = np.clip(np.round(rng.lognormal(np.log(25), 0.7, n_users)), 6, min(150, n_items // 2)).astype(int)
    users, items, steps = [], [], []
    for u in range(n_users):
        seen = np.zeros(n_items, bool)
        history = []
        bounds = np.round(np.linspace(0, counts[u], 5)).astype(int)
        for stage in range(4):
            taste = tastes[u] + drift[u] * (stage / 3 - 0.5)
            noisy = films @ taste + appeal + rng.gumbel(size=n_items)
            noisy[seen] = -np.inf
            picks = np.argsort(-noisy)[:bounds[stage + 1] - bounds[stage]]
            rng.shuffle(picks)
            seen[picks] = True
            history.extend(picks.tolist())
        users += [u] * len(history)
        items += history
        steps += range(len(history))
    titles = [f'{FIRST[i % 16]} {SECOND[i // 16 % 20]}' + (f' {i // 320 + 1}' if i >= 320 else '') for i in range(n_items)]
    genres = [GENRES[g] for g in genre]
    return {'user': np.array(users), 'item': np.array(items), 'step': np.array(steps), 'n_users': n_users,
            'n_items': n_items, 'titles': titles, 'genres': genres}
