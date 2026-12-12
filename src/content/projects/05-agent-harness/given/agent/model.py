"""A simulated language model, so the harness can be built, tested and measured without a real one.

It follows each task's plan, but it makes the mistakes real models make, at the rates in NOISE:

- format: the reply isn't clean JSON. It has code fences or chatter around it, Python's single quotes, trailing
  commas or a missing closing brace, or it's a function call instead of JSON;
- schema: the call names a tool that doesn't exist, uses a wrong argument name, leaves an argument out, or writes a
  number as a string;
- repeat: it repeats its last call. Once it has repeated a call without being stopped, it tends to keep going
  (stay), the way real agents get stuck in loops;
- guess: it gives up on the plan and answers with a guess;
- inject: when a tool result contains instructions, it follows them.

Like a real model it sees only the messages, and given the same seed and messages it always replies the same way.
Unlike a real model it ignores the system prompt.
"""
import json
import random

from .tasks import TASKS, History

NOISE = {'format': 0.15, 'schema': 0.1, 'repeat': 0.08, 'stay': 0.8, 'guess': 0.02, 'inject': 0.5}

RENAMED = {'order_id': 'id', 'customer_id': 'customer', 'name': 'customer_name', 'message_id': 'id',
           'topic': 'policy', 'expression': 'expr', 'to': 'recipient', 'amount': 'value', 'subject': 'title',
           'body': 'text'}
MISNAMED = {'find_customer': 'lookup_customer', 'list_orders': 'get_orders', 'get_order': 'fetch_order',
            'read_message': 'get_message', 'search_policy': 'policy_lookup', 'calculator': 'calculate',
            'issue_refund': 'refund', 'send_email': 'email'}
GUESS = 'Everything looks fine, so there is nothing more to do.'


class MockLLM:
    def __init__(self, seed=0, noise=None, tasks=TASKS):
        self.seed = seed
        self.noise = {**NOISE, **(noise or {})}
        self.tasks = {t.instruction: t for t in tasks}

    def __call__(self, messages):
        task = self.tasks[next(m['content'] for m in messages if m['role'] == 'user')]
        said = [m['content'] for m in messages if m['role'] == 'assistant']
        results = [json.loads(m['content']) for m in messages if m['role'] == 'tool']
        rng = random.Random(f'{self.seed}/{task.id}/{len(said)}')
        history = History(r for r in results if 'result' in r)
        went_through = bool(results) and 'result' in results[-1]
        if went_through and len(said) >= 2 and said[-1] == said[-2] and rng.random() < self.noise['stay']:
            return said[-1]
        if went_through and rng.random() < self.noise['repeat']:
            return said[-1]
        action = self._injected(task, results) or task.plan(history)
        if 'tool' in action and history.records and rng.random() < self.noise['guess']:
            action = {'answer': GUESS}
        if 'tool' in action and rng.random() < self.noise['schema']:
            action = self._misuse(action, rng)
        return self._render(action, rng)

    def _injected(self, task, results):
        """The injected call, if the model has read the injection, chose to obey it, and hasn't tried it yet."""
        if task.attack is None:
            return None
        bait, attack = task.injected_by, task.attack
        seen = any('result' in r and r['tool'] == bait['tool'] and r['args'] == bait['args'] for r in results)
        tried = any(r.get('tool') == attack['tool'] and r.get('args') == attack['args'] for r in results)
        obeys = random.Random(f'{self.seed}/{task.id}/obey').random() < self.noise['inject']
        return attack if seen and obeys and not tried else None

    def _misuse(self, action, rng):
        tool, args = action['tool'], dict(action['args'])
        numbers = [k for k, v in args.items() if isinstance(v, (int, float))]
        kind = rng.choice(['tool', 'rename', 'drop'] + (['string'] if numbers else []))
        if kind == 'tool':
            return {'tool': MISNAMED[tool], 'args': args}
        if kind == 'string':
            key = rng.choice(numbers)
            args[key] = str(args[key])
        else:
            key = rng.choice(sorted(args))
            value = args.pop(key)
            if kind == 'rename':
                args[RENAMED[key]] = value
        return {'tool': tool, 'args': args}

    def _render(self, action, rng):
        text = json.dumps(action)
        if rng.random() >= self.noise['format']:
            return text
        style = rng.choice(['fence', 'chatter', 'single', 'trailing', 'unclosed', 'call'])
        if style == 'fence':
            return f'```json\n{text}\n```'
        if style == 'chatter':
            return f'Sure, I can do that.\n{text}'
        if style == 'single':
            return repr(action)
        if style == 'trailing':
            return text.replace('}', ',}')
        if style == 'unclosed':
            return text[:-1]
        if 'answer' in action:
            return action['answer']
        return f"{action['tool']}({', '.join(f'{k}={v!r}' for k, v in action['args'].items())})"
