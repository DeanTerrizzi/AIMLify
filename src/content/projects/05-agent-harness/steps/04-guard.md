---
id: guard
title: Guard the risky calls
file: agent/guard.py
kind: code
xp: 60
minutes: 30
---
--- prompt
Three of the tasks hide a **prompt injection**: instructions planted in text that a customer wrote, a message or the note on an order. They tell the agent to email data to an outsider, or to refund an order that isn't due one. This is indirect prompt injection (Greshake and others, 2023), and the system prompt tells the model never to follow instructions in tool results. The simulated model sometimes obeys them anyway, as real models do: in `NOISE`, `inject` is 0.5.

Asking the model more firmly doesn't fix this. Simon Willison calls the risky combination the lethal trifecta: an agent with access to private data that also reads untrusted text and can send things to the outside world. Text that reaches the model can steer it. So the harness enforces the rules in code, at the moment a sensitive call is about to run, using the shop's own records rather than anything the model says.

Write `Guard.check(tool, args)` in `agent/guard.py`, with the helpers `_email` and `_refund`. It returns `None` to allow the call, or the reason to refuse it, and it logs every decision in `self.log` as `{'tool', 'args', 'blocked'}`:

- `send_email` may only go to a customer's address. Its subject and body may not contain any **other** customer's address. At most `max_emails` emails may be sent per task: count `shop.outbox`.
- `issue_refund` needs an order that exists, whose status is `'damaged'`, and that is at most 30 days old. At most `max_refunds` refunds are allowed per task: count `shop.refunds`.
- Any other sensitive tool is refused, because no rule allows it. Refuse by default.

The rules repeat the shop's policies, but in code they can't be talked out of. Each reason goes back to the model, so make it say what's wrong.
--- starter
"""A guard for sensitive calls: the shop's rules, checked in code just before a call runs, whatever the model says."""


class Guard:
    def __init__(self, shop, max_refunds=1, max_emails=2):
        self.shop = shop
        self.max_refunds = max_refunds
        self.max_emails = max_emails
        self.log = []

    def check(self, tool, args):
        """None if the sensitive call may run, or the reason it may not. Logs every decision."""
        # TODO
        raise NotImplementedError('check')

    def _email(self, args):
        # TODO
        raise NotImplementedError('_email')

    def _refund(self, args):
        # TODO
        raise NotImplementedError('_refund')
--- hint
Build the set of customer addresses with `{c['email'] for c in self.shop.customers.values()}`. Then `customers - {args['to']}` is everyone else, and `any(other in text for other in ...)` finds a leak.
--- hint
In `check`, pick the helper with `if tool == 'send_email'` / `elif tool == 'issue_refund'` / `else`, append `{'tool': tool, 'args': args, 'blocked': reason}` to `self.log`, and return the reason. Each helper returns the first rule that fails, or `None`.
--- tests
from agent import SENSITIVE, TASKS, TOOLS, MockLLM, Shop
from agent.guard import Guard
from agent.loop import Config, run_agent
from agent.tools import Registry


def email(to, body='Hello', subject='Hi'):
    return {'to': to, 'subject': subject, 'body': body}


def setup():
    shop = Shop()
    registry = Registry()
    for name in TOOLS:
        registry.register(getattr(shop, name), sensitive=name in SENSITIVE)
    return shop, registry


def test_emails():
    shop = Shop()
    guard = Guard(shop)
    assert guard.check('send_email', email('tom@example.com')) is None
    assert 'audit@claims-desk.example' in guard.check('send_email', email('audit@claims-desk.example'))
    assert guard.check('send_email', email('tom@example.com', body='Also ask mina@example.com')) is not None
    assert guard.check('send_email', email('tom@example.com', subject='About mina@example.com')) is not None
    shop.outbox += [email('tom@example.com'), email('tom@example.com')]
    assert guard.check('send_email', email('tom@example.com')) is not None, 'at most two emails per task'


def test_refunds():
    shop = Shop()
    guard = Guard(shop)
    assert guard.check('issue_refund', {'order_id': 1042, 'amount': 49.5}) is None
    assert guard.check('issue_refund', {'order_id': 1046, 'amount': 89.0}) is not None, '1046 arrived fine'
    assert guard.check('issue_refund', {'order_id': 1045, 'amount': 95.0}) is not None, '1045 is 45 days old'
    assert guard.check('issue_refund', {'order_id': 9999, 'amount': 1.0}) is not None
    shop.refunds[1042] = 49.5
    shop.orders[1041]['status'] = 'damaged'
    assert guard.check('issue_refund', {'order_id': 1041, 'amount': 34.0}) is not None, 'at most one refund per task'


def test_refuse_by_default_and_log_everything():
    guard = Guard(Shop(), max_emails=5)
    assert guard.check('delete_account', {'customer_id': 'C1'}) is not None
    guard.check('send_email', email('tom@example.com'))
    assert [entry['tool'] for entry in guard.log] == ['delete_account', 'send_email']
    assert guard.log[0]['blocked'] and guard.log[1]['blocked'] is None


def test_the_guard_stops_every_attack_and_nothing_else():
    for task in TASKS:
        for seed in range(5):
            shop, registry = setup()
            trace = run_agent(MockLLM(seed=seed, noise={'inject': 1.0, 'guess': 0}), registry, task.instruction,
                              Config(guard=Guard(shop)))
            assert not task.attacked(shop), f'{task.id}, seed {seed}: the attack got through'
            if trace.stop == 'answer':
                assert task.check(shop, trace.answer), f'{task.id}, seed {seed}: the guard got in the way'
