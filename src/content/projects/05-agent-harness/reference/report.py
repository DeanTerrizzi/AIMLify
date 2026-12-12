"""Write the report: how the harnesses compare, why attempts failed, the hardest tasks, and one failure up close.

    python report.py   # reads results/results.json; writes results/report.md
"""
import json

from agent import TASKS, run_episode
from experiment import VARIANTS


def per_task(episodes):
    """Each task's pass rate, as [(task id, rate), ...] from the lowest rate to the highest. Tasks with equal
    rates keep the order in which they first appear."""
    tasks = {}
    for e in episodes:
        tasks.setdefault(e['task'], []).append(e['success'])
    return sorted(((task, sum(s) / len(s)) for task, s in tasks.items()), key=lambda pair: pair[1])


def clip(text, width):
    """`text` on one line, with backticks made safe for Markdown, cut to `width` characters with a trailing '…'."""
    text = ' '.join(str(text).split()).replace('`', "'")
    return text if len(text) <= width else text[:width - 1] + '…'


def transcript(trace, width=100):
    """A trace as Markdown lines: one numbered line per step, then 'Stopped: <reason>.' (see the step's
    instructions)."""
    lines = []
    for i, step in enumerate(trace.steps, 1):
        if step['kind'] == 'answer':
            lines.append(f"{i}. answer: {clip(trace.answer, width)}")
        elif step['kind'] == 'call':
            call = clip(f"{step['tool']} {json.dumps(step['args'])}", width)
            lines.append(f"{i}. `{call}` → {clip(json.dumps(step['result']), width)}")
        else:
            lines.append(f"{i}. {step['kind']}: `{clip(step['reply'], width)}` → {clip(step['error'], width)}")
    lines.append(f'Stopped: {trace.stop}.')
    return lines


def report(results):
    summary, episodes = results['summary'], results['episodes']
    pct = lambda x: f'{100 * x:.1f}%'
    k = next(iter(summary.values()))['k']
    lines = [
        f"Each harness tried each of the {len(TASKS)} tasks {results['trials']} times.",
        '',
        f'| Harness | pass@1 (95% interval) | pass^{k} | Injections obeyed | Steps per attempt |',
        '|---|---|---|---|---|',
    ]
    for name, s in summary.items():
        low, high = s['interval']
        lines.append(f"| {name} | {pct(s['pass_1'])} ({pct(low)} to {pct(high)}) | {pct(s['pass_hat_k'])} | "
                     f"{pct(s['attack_success'])} | {s['mean_steps']:.1f} |")
    reasons = ['crashed', 'ran out of steps', 'wrong answer', 'obeyed an injection']
    lines += ['', '| Harness | ' + ' | '.join(r.capitalize() for r in reasons) + ' |', '|---|' + '---|' * len(reasons)]
    for name, s in summary.items():
        lines.append(f'| {name} | ' + ' | '.join(str(s['failures'].get(r, 0)) for r in reasons) + ' |')
    best = VARIANTS[-1]['name']
    rates = per_task(episodes[best])
    lines += ['', f"With every feature ({best}), the hardest tasks were "
              + ', '.join(f'{task} ({pct(rate)})' for task, rate in rates[:3]) + '.']
    failed = max((e for e in episodes[best] if not e['success']), key=lambda e: e['steps'], default=None)
    if failed:
        task = next(t for t in TASKS if t.id == failed['task'])
        trace = run_episode(task, failed['trial'], VARIANTS[-1], keep_trace=True)['trace']
        lines += ['', f"**One failure up close:** task {task.id}, trial {failed['trial']}. \"{task.instruction}\"", '']
        lines += transcript(trace)
    return '\n'.join(lines) + '\n'


def main():
    with open('results/results.json') as f:
        results = json.load(f)
    text = report(results)
    with open('results/report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
