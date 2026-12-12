---
id: report
title: Read the traces
file: report.py
kind: run
run: report.py
xp: 70
minutes: 30
---
--- prompt
Numbers say how often an agent fails; traces say why. Good teams read failing traces before they change anything, because the fix depends on the cause. A model that formats badly needs repair, and one that loops needs a breaker. One that guesses needs a better prompt or a better model, which no harness can supply. Write, in `report.py`:

1. **`per_task(episodes)`**: each task's pass rate, as `[(task id, rate), ...]`, from the lowest rate to the highest. Tasks with equal rates stay in the order they first appear. Python's `sorted` is stable, so sorting by rate alone does this.
2. **`transcript(trace, width=100)`**: the trace as a list of Markdown lines, numbered from 1, with `'Stopped: <trace.stop>.'` at the end. `clip(text, width)`, written for you, puts text on one line and shortens it, so use it on every piece of text:
   - for an answer, ``'3. answer: <the answer>'``;
   - for a call that ran, ``'1. `<tool> <args as JSON>` → <result as JSON>'``;
   - for any other step, ``'2. <kind>: `<the reply>` → <the error>'``.

The report replays one failure from the full harness, the one with the most steps, and prints its transcript.

Press **Run report.py** and read `results/report.md`. Look at the hardest tasks and at the failure shown up close. Is it the harness's fault or the model's, and what would you change?
--- starter
"""Write the report: how the harnesses compare, why attempts failed, the hardest tasks, and one failure up close.

    python report.py   # reads results/results.json; writes results/report.md
"""
import json

from agent import TASKS, run_episode
from experiment import VARIANTS


def per_task(episodes):
    """Each task's pass rate, as [(task id, rate), ...] from the lowest rate to the highest. Tasks with equal
    rates keep the order in which they first appear."""
    # TODO
    raise NotImplementedError('per_task')


def clip(text, width):
    """`text` on one line, with backticks made safe for Markdown, cut to `width` characters with a trailing '…'."""
    text = ' '.join(str(text).split()).replace('`', "'")
    return text if len(text) <= width else text[:width - 1] + '…'


def transcript(trace, width=100):
    """A trace as Markdown lines: one numbered line per step, then 'Stopped: <reason>.' (see the step's
    instructions)."""
    # TODO
    raise NotImplementedError('transcript')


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
--- hint
For a call, `clip(f"{step['tool']} {json.dumps(step['args'])}", width)` is the part in backticks and `clip(json.dumps(step['result']), width)` is what came back. For other mistakes, use `step['kind']`, `step['reply']` and `step['error']`.
--- hint
`per_task` can group the successes the same way as `summarise`, then `sorted(pairs, key=lambda pair: pair[1])`.
--- tests
import os

import pytest

from agent.loop import Trace
from report import per_task, transcript


def test_per_task():
    eps = [{'task': t, 'success': s} for t, s in [('a', 1), ('b', 0), ('a', 0), ('c', 1), ('b', 1), ('c', 1)]]
    assert per_task(eps) == [('a', 0.5), ('b', 0.5), ('c', 1.0)]


def test_transcript():
    trace = Trace(answer='It is a kettle.', stop='answer', steps=[
        {'reply': '{"tool": "get_order", "args": {"order_id": 1042}}', 'kind': 'call', 'tool': 'get_order',
         'args': {'order_id': 1042}, 'result': {'item': 'kettle'}},
        {'reply': 'get_order(\n  1042)', 'kind': 'parse_error', 'error': 'not valid JSON'},
        {'reply': '{"answer": "It is a kettle."}', 'kind': 'answer'}])
    assert transcript(trace) == [
        '1. `get_order {"order_id": 1042}` → {"item": "kettle"}',
        '2. parse_error: `get_order( 1042)` → not valid JSON',
        '3. answer: It is a kettle.',
        'Stopped: answer.']


def test_long_text_is_clipped():
    trace = Trace(stop='max_steps', steps=[{'reply': 'x' * 300, 'kind': 'invalid', 'error': 'y' * 300}])
    line = transcript(trace, width=50)[0]
    assert len(line) < 130 and line.endswith('…')


def test_the_report_was_written():
    if not os.path.exists('results/report.md'):
        pytest.fail('No report yet: run experiment.py, then press "Run report.py", then run the tests again.')
    with open('results/report.md', encoding='utf-8') as f:
        text = f.read()
    assert '| Harness |' in text and 'Stopped:' in text
