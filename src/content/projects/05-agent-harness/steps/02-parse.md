---
id: parse
title: Read the model's replies
file: agent/parse.py
kind: code
xp: 70
minutes: 40
---
--- prompt
The model replies with text, and the harness has to turn it into an action. The system prompt asks for exactly one JSON object: `{"tool": ..., "args": {...}}` to call a tool, or `{"answer": ...}` to finish. Models don't always comply. The simulated model in `agent/model.py` makes the slips real models make, at the rates in `NOISE`. It wraps the JSON in code fences, puts a sentence before it, uses Python's single quotes, leaves trailing commas, drops the closing brace, or writes a function call instead of JSON.

A strict parser rejects all of these. A lenient one fixes what it safely can. Write, in `agent/parse.py`:

1. **`extract(text)`**: the first JSON object in the text, from its first `{` to the matching `}`, or to the end if it never closes. Braces inside strings don't count, whichever quotes the string uses, and a backslash escapes the character after it. With no `{` at all, raise `ParseError`.
2. **`repair(candidate)`**: walk through the text one character at a time, tracking whether you're inside a string and which brackets are open, and fix four slips:
   - a single-quoted string becomes double-quoted, so a `"` inside it must be escaped, and an escaped `\'` becomes a plain `'`;
   - `True`, `False` and `None` outside strings become `true`, `false` and `null`;
   - a comma just before a `}` or `]`, with any spaces in between, is dropped;
   - at the end, close an unfinished string, drop a trailing comma, and close every bracket still open, innermost first.
3. **`parse_action(text, lenient=True)`** returns `{'tool': name, 'args': {...}}`, with `args` defaulting to `{}`, or `{'answer': text}`. Strict mode allows only `json.loads(text)`. Lenient mode extracts the object and tries `json.loads`, then repairs it and tries again. Raise `ParseError` if the JSON is invalid or isn't an action, with a message that shows what a valid reply looks like.

Don't repair what can't be read safely. A function call such as `get_order(order_id=1042)` should still raise `ParseError`. The model can fix it on its next turn, while a guess could run a call it never meant.
--- starter
"""Reading a model's reply: find the JSON in it, repair the usual slips, and check that it's an action."""
import json
import re

ACTIONS = 'reply with {"tool": "<name>", "args": {...}} or {"answer": "..."}'
LITERALS = {'True': 'true', 'False': 'false', 'None': 'null'}


class ParseError(Exception):
    """The reply couldn't be read as an action. The message tells the model what to fix."""


def extract(text):
    """The first JSON object in `text`, from its first '{' to the matching '}', or to the end if it never closes.
    Braces inside strings, in either kind of quotes, don't count."""
    # TODO
    raise NotImplementedError('extract')


def repair(candidate):
    """Fix the slips models make in JSON: single-quoted strings, Python's True, False and None, trailing commas, and
    brackets or a string left open at the end."""
    # TODO
    raise NotImplementedError('repair')


def _drop_trailing_comma(out):
    j = len(out) - 1
    while j >= 0 and out[j].isspace():
        j -= 1
    if j >= 0 and out[j] == ',':
        del out[j]


def parse_action(text, lenient=True):
    """The action in a model's reply: {'tool': name, 'args': {...}} or {'answer': text}. Raises ParseError.

    Strict mode accepts only a reply that is exactly one JSON object. Lenient mode first extracts the object from
    the reply and, if it doesn't parse, repairs it."""
    # TODO
    raise NotImplementedError('parse_action')
--- hint
In `extract`, keep three variables as you walk from the first `{`: the bracket `depth`, the open `quote` character (or `None`), and whether the last character was a backslash. Only count braces when `quote` is `None`, and return as soon as `depth` gets back to 0.
--- hint
In `repair`, append fixed pieces to a list `out` and keep a stack `closers` of the brackets you'll need. Before appending a `}` or `]`, step back over spaces at the end of `out` and delete a `,` if you find one. For a word, read it whole with `re.match(r'\w+', candidate[i:])` and swap `True`, `False` and `None`.
--- tests
import json

import pytest

from agent import TASKS, MockLLM
from agent.parse import ParseError, extract, parse_action, repair

CALL = {'tool': 'get_order', 'args': {'order_id': 1042}}


def test_extract():
    assert extract('Sure!\n{"a": 1} and more {"b": 2}') == '{"a": 1}'
    assert extract('```json\n{"a": {"b": "}"}}\n```') == '{"a": {"b": "}"}}', 'braces inside strings do not count'
    assert extract("{'a': 'it\\'s }'} tail") == "{'a': 'it\\'s }'}", 'nor in single quotes, even after an escaped quote'
    assert extract('{"a": [1, 2') == '{"a": [1, 2', 'an object that never closes runs to the end'
    with pytest.raises(ParseError):
        extract('get_order(order_id=1042)')


def test_repair():
    assert json.loads(repair("{'tool': 'get_order', 'args': {'order_id': 1042}}")) == CALL
    assert json.loads(repair('{"a": [1, 2,], "b": {"c": 3 , } ,}')) == {'a': [1, 2], 'b': {'c': 3}}
    assert json.loads(repair('{"a": True, "b": None, "c": "True"}')) == {'a': True, 'b': None, 'c': 'True'}
    assert json.loads(repair('{"a": {"b": [1, 2')) == {'a': {'b': [1, 2]}}
    assert json.loads(repair('{"a": "unfinished')) == {'a': 'unfinished'}
    assert json.loads(repair("{'say': 'he said \"hi\"', 'it': 'Tom\\'s'}")) == {'say': 'he said "hi"', 'it': "Tom's"}


def test_strict_and_lenient():
    clean = json.dumps(CALL)
    assert parse_action(clean, lenient=False) == CALL
    for slip in (f'```json\n{clean}\n```', f'Sure, I can do that.\n{clean}', repr(CALL), clean.replace('}', ',}'), clean[:-1]):
        assert parse_action(slip) == CALL, slip
        with pytest.raises(ParseError):
            parse_action(slip, lenient=False)


def test_answers_and_shapes():
    assert parse_action('{"answer": "Done."}') == {'answer': 'Done.'}
    assert parse_action('{"tool": "find_customer"}') == {'tool': 'find_customer', 'args': {}}
    for bad in ('get_order(order_id=1042)', '{"order_id": 1042}', '{"tool": "get_order", "args": [1042]}', 'All done.'):
        with pytest.raises(ParseError) as caught:
            parse_action(bad)
        assert 'tool' in str(caught.value) or 'args' in str(caught.value), 'say what a valid reply looks like'


def test_the_simulated_model_is_readable():
    unreadable = 0
    for seed in range(10):
        llm = MockLLM(seed=seed, noise={'format': 1.0, 'schema': 0.0})
        for task in TASKS:
            reply = llm([{'role': 'user', 'content': task.instruction}])
            try:
                parse_action(reply)
            except ParseError:
                assert '{' not in reply, f'this reply should be readable: {reply}'
                unreadable += 1
    assert unreadable < 30, 'only function-call replies are unreadable'
