"""Turn the paper's claims into checks that could fail, and write the verdict.

    python analyse.py   # reads results/results.json; writes results/verdict.json and results/report.md
"""
import json
from statistics import median


def mean_gap(rounds, a, b):
    """The mean of (a's test accuracy - b's test accuracy) over the given rounds, or None if there are none."""
    if not rounds:
        return None
    return sum(r[a]['test_acc'] - r[b]['test_acc'] for r in rounds) / len(rounds)


def verdict(data):
    """The numbers and checks for the report (see the step's instructions)."""
    rounds = data['rounds']
    dense, pruned = rounds[0], rounds[1:]
    dense_acc = dense['ticket']['test_acc']
    matching = [r['remaining'] for r in pruned if r['ticket']['test_acc'] >= dense_acc - 0.01]
    smallest = min(matching) if matching else None
    never = float('inf')

    def reach(r):
        it = r['ticket']['reach_iteration']
        return never if it is None else it

    moderate = [r for r in pruned if 0.1 <= r['remaining'] <= 0.6]
    ticket_reach = median(reach(r) for r in moderate) if moderate else never
    dense_reach = reach(dense)
    reinit_gap = mean_gap([r for r in pruned if r['remaining'] <= 0.1], 'ticket', 'reinit')
    one_shot_gap = mean_gap([r for r in pruned if r['remaining'] <= 0.05], 'ticket', 'one_shot')
    last = rounds[-1]
    return {
        'dense_acc': dense_acc,
        'sparsest': last['remaining'],
        'sparsest_ticket_acc': last['ticket']['test_acc'],
        'sparsest_one_shot_acc': last['one_shot']['test_acc'],
        'sparsest_reinit_acc': last['reinit']['test_acc'],
        'smallest_matching': smallest,
        'ticket_reach': None if ticket_reach == never else ticket_reach,
        'dense_reach': None if dense_reach == never else dense_reach,
        'reinit_gap': reinit_gap,
        'one_shot_gap': one_shot_gap,
        'ticket_matches_dense': smallest is not None and smallest <= 0.1,
        'ticket_learns_faster': ticket_reach < dense_reach,
        'reinit_is_worse': reinit_gap is not None and reinit_gap >= 0.03,
        'iterative_beats_one_shot': one_shot_gap is not None and one_shot_gap >= 0.01,
    }


def report(data, v):
    yes = lambda ok: 'yes' if ok else '**no**'
    pct = lambda x: f'{100 * x:.1f}%'
    its = lambda i: 'never' if i is None else f'{i:g}'
    pts = lambda g: 'no rounds that sparse' if g is None else f'{100 * g:.1f} points'
    goal = f"{100 * data['threshold']:g}%"
    rows = [f'| Weights left | Ticket | One-shot | New start | Ticket at {goal} | New start at {goal} |', '|---|---|---|---|---|---|']
    for r in data['rounds']:
        t, s, n = r['ticket'], r['one_shot'], r['reinit']
        rows.append(f"| {pct(r['remaining'])} | {t['test_acc']:.3f} | {s['test_acc']:.3f} | {n['test_acc']:.3f} | {its(t['reach_iteration'])} | {its(n['reach_iteration'])} |")
    smallest = 'none did' if v['smallest_matching'] is None else f"the smallest had {pct(v['smallest_matching'])}"
    checks = [
        '',
        '| Claim | Holds? |',
        '|---|---|',
        f"| A ticket with at most 10% of the weights is within a point of the full network ({smallest}) | {yes(v['ticket_matches_dense'])} |",
        f"| Tickets with 10–60% of the weights learn faster than the full network (iteration {its(v['ticket_reach'])} against {its(v['dense_reach'])}) | {yes(v['ticket_learns_faster'])} |",
        f"| The same masks on a new random start do worse at 10% of the weights or fewer ({pts(v['reinit_gap'])}) | {yes(v['reinit_is_worse'])} |",
        f"| Iterative pruning beats one-shot pruning at 5% of the weights or fewer ({pts(v['one_shot_gap'])}) | {yes(v['iterative_beats_one_shot'])} |",
    ]
    sizes = '-'.join(str(s) for s in data['sizes'])
    intro = (f"A {sizes} network on {data['n_train']} training digits, pruned for {len(data['rounds']) - 1} rounds. Test accuracy is "
             f"measured where early stopping would have stopped; speed is the first iteration with {goal} validation accuracy.")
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
