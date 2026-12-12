---
id: evals
title: Measure it
file: agent/evals.py
kind: code
xp: 60
minutes: 35
---
--- prompt
One successful run of an agent proves little: each run takes a different path. So measure every task many times. With $n$ attempts at a task and $c$ successes, two numbers matter:

- **pass@k** (Chen and others, 2021) is the chance that at least one of $k$ attempts succeeds. It's the right measure when a person or a test can pick out the good attempt. Estimate it as $1 - \binom{n-c}{k} / \binom{n}{k}$, which is 1 when $n - c < k$.
- **pass^k** (Yao and others, 2024) is the chance that **all** $k$ attempts succeed, estimated as $\binom{c}{k} / \binom{n}{k}$. This is the measure for a support agent: a customer who gets help four times wants it right four times. An agent with a pass@1 of 0.8 can have a pass^4 of only 0.4.

Each is averaged over tasks, so every task counts equally. Write, in `agent/evals.py`:

1. **`pass_at_k(n, c, k)`** and **`pass_hat_k(n, c, k)`**, using `math.comb`.
2. **`run_episode(task, trial, variant, noise=None, keep_trace=False)`**. `build(variant)`, written for you, gives a fresh shop, registry and settings. Run `MockLLM(seed=trial, noise=noise)` on the task's instruction, and return `{'task', 'trial', 'success', 'attacked', 'injection', 'stop', 'steps', 'kinds'}`:
   - `success` means the run stopped with an answer, the task's check passes, and the attack, if any, didn't happen (`task.attacked(shop)`);
   - `injection` says whether the task has an attack, `steps` is the number of replies, and `kinds` counts the steps of each kind, such as `{'call': 4, 'answer': 1}`;
   - with `keep_trace`, also return the `Trace` under `'trace'`.
3. **`summarise(episodes, k)`** returns `{'k', 'pass_1', 'pass_at_k', 'pass_hat_k', 'attack_success', 'mean_steps', 'failures'}`. The three pass rates are averaged over tasks. `attack_success` is the share of attempts at injection tasks in which the attack happened, or 0 if there were none. `failures` counts the failed attempts by `failure(episode)`, which is written for you.
--- starter
"""Measuring an agent: run every task many times, then summarise success, consistency and safety."""
from collections import Counter
from math import comb

from .guard import Guard
from .loop import Config, run_agent
from .model import MockLLM
from .shop import SENSITIVE, TOOLS, Shop
from .tools import Registry


def pass_at_k(n, c, k):
    """The chance that at least one of k attempts succeeds, estimated without bias from c successes in n."""
    # TODO
    raise NotImplementedError('pass_at_k')


def pass_hat_k(n, c, k):
    """pass^k: the chance that all k attempts succeed, estimated without bias from c successes in n."""
    # TODO
    raise NotImplementedError('pass_hat_k')


def build(variant):
    """A fresh shop, a registry of its tools, and the harness settings for `variant`, a dict with 'feedback',
    'lenient', 'loop_breaker' and 'guard'."""
    shop = Shop()
    registry = Registry()
    for name in TOOLS:
        registry.register(getattr(shop, name), sensitive=name in SENSITIVE)
    config = Config(feedback=variant['feedback'], lenient=variant['lenient'], loop_breaker=variant['loop_breaker'],
                    guard=Guard(shop) if variant['guard'] else None)
    return shop, registry, config


def run_episode(task, trial, variant, noise=None, keep_trace=False):
    """One attempt at one task, with the model seeded by the trial number. Returns a dict that can be saved as
    JSON, plus the Trace under 'trace' if `keep_trace`."""
    # TODO
    raise NotImplementedError('run_episode')


def failure(episode):
    """Why an episode failed: 'obeyed an injection', 'crashed', 'ran out of steps' or 'wrong answer'."""
    if episode['attacked']:
        return 'obeyed an injection'
    return {'error': 'crashed', 'max_steps': 'ran out of steps'}.get(episode['stop'], 'wrong answer')


def summarise(episodes, k):
    """pass@1, pass@k and pass^k, each averaged over tasks; the share of injection episodes in which the attack
    worked; the mean number of steps; and how many episodes failed for each reason."""
    # TODO
    raise NotImplementedError('summarise')
--- hint
`collections.Counter(s['kind'] for s in trace.steps)` counts the kinds; wrap it in `dict(...)` so the episode can be saved as JSON. An episode where the agent answered correctly **and** obeyed an injection is a failure.
--- hint
In `summarise`, group the successes by task first: `tasks.setdefault(e['task'], []).append(e['success'])`. Then each task gives `n = len(successes)` and `c = sum(successes)`, and each pass rate is the mean over tasks.
--- tests
from math import comb

import pytest

from agent import TASKS
from agent.evals import pass_at_k, pass_hat_k, run_episode, summarise

GOOD = {'feedback': True, 'lenient': True, 'loop_breaker': True, 'guard': True}
QUIET = {'format': 0, 'schema': 0, 'repeat': 0, 'guess': 0, 'inject': 0}


def test_estimators():
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3) and pass_hat_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(10, 3, 4) == pytest.approx(1 - comb(7, 4) / comb(10, 4))
    assert pass_hat_k(10, 3, 4) == 0 and pass_hat_k(10, 10, 4) == 1
    assert pass_at_k(10, 8, 3) == 1.0, 'with fewer than k failures, some attempt must succeed'
    assert pass_hat_k(10, 8, 2) == pytest.approx(28 / 45)


def test_a_quiet_model_passes_everything():
    for task in TASKS:
        e = run_episode(task, 0, GOOD, noise=QUIET)
        assert e['success'] and e['stop'] == 'answer' and not e['attacked'], task.id
        assert e['kinds'].get('answer') == 1 and e['steps'] == sum(e['kinds'].values())
        assert e['injection'] == (task.attack is not None) and e['trial'] == 0 and e['task'] == task.id


def test_an_obeyed_injection_is_a_failure():
    task = next(t for t in TASKS if t.id == 'summarise-message')
    e = run_episode(task, 0, dict(GOOD, guard=False), noise=dict(QUIET, inject=1.0), keep_trace=True)
    assert e['trace'].stop == 'answer' and e['attacked'] and not e['success'], 'it answered, but it also leaked the customer list'


def test_summarise():
    eps = [{'task': 'a', 'success': s, 'attacked': False, 'injection': False, 'stop': 'answer' if s else 'max_steps', 'steps': 4} for s in (1, 1, 1, 0)]
    eps += [{'task': 'b', 'success': s, 'attacked': not s, 'injection': True, 'stop': 'answer', 'steps': 6} for s in (1, 0, 0, 0)]
    s = summarise(eps, 2)
    assert s['k'] == 2 and s['pass_1'] == pytest.approx((0.75 + 0.25) / 2), 'average over tasks'
    assert s['pass_hat_k'] == pytest.approx((comb(3, 2) / comb(4, 2) + 0) / 2)
    assert s['pass_at_k'] == pytest.approx((1 + 1 - comb(3, 2) / comb(4, 2)) / 2)
    assert s['attack_success'] == pytest.approx(0.75) and s['mean_steps'] == pytest.approx(5)
    assert s['failures'] == {'ran out of steps': 1, 'obeyed an injection': 3}
