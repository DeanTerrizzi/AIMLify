---
id: tools
title: Describe the tools
file: agent/tools.py
kind: code
xp: 60
minutes: 35
---
--- prompt
The shop is in `agent/shop.py`. Its tools are ordinary Python methods with type annotations and docstrings, such as `get_order(self, order_id: int)`. A model can't read Python, so the harness describes each tool with a **JSON schema**, the format model APIs use for tool calling:

```json
{"name": "get_order",
 "description": "Get one order: ...",
 "parameters": {
  "type": "object",
  "properties": {
   "order_id":
     {"type": "integer"}},
  "required": ["order_id"]}}
```

The schema has a second job. Every call the model makes is checked against it before anything runs. Write, in `agent/tools.py`:

1. **`schema_for(annotation)`**: `str`, `int`, `float` and `bool` become `{'type': 'string'}`, `'integer'`, `'number'` and `'boolean'`. A `Literal['refunds', 'shipping']` becomes `{'type': 'string', 'enum': ['refunds', 'shipping']}`. Anything else raises `TypeError`.
2. **`Registry.register(fn, sensitive=False)`** stores `{'name', 'description', 'parameters', 'sensitive', 'fn'}` under the function's name. The description is the first line of the docstring, and a parameter is required when it has no default. `inspect.signature(fn).parameters` lists the parameters; for a bound method such as `shop.get_order`, it leaves out `self`.
3. **`Registry.validate(name, args, coerce=True)`** returns `(args, errors)`. It reports an unknown tool, `args` that isn't a dict, missing and unexpected arguments, and values of the wrong type, as a list of messages. `check_value` and `describe` are written for you. With `coerce=True`, `check_value` also fixes slips that have only one sensible reading, such as `"1042"` where an integer belongs.

The model sees every error message, and it's all it has to go on. So say exactly what's wrong: name the argument, and for an unknown tool, list the tools that do exist.
--- starter
"""A tool registry: JSON schemas built from Python functions, and every call checked against its schema."""
import inspect
import typing

TYPES = {str: 'string', int: 'integer', float: 'number', bool: 'boolean'}


def schema_for(annotation):
    """The JSON schema for a parameter's type annotation: str, int, float, bool, or a Literal of strings."""
    # TODO
    raise NotImplementedError('schema_for')


def describe(spec):
    """How a schema reads in an error message, e.g. 'an integer'."""
    if 'enum' in spec:
        return 'one of ' + ', '.join(repr(e) for e in spec['enum'])
    return {'string': 'a string', 'integer': 'an integer', 'number': 'a number', 'boolean': 'true or false'}[spec['type']]


def check_value(spec, value, coerce):
    """(ok, value) for one argument. With coerce, a number written as a string, a whole-number float for an
    integer, and an enum value in the wrong case are fixed first."""
    if 'enum' in spec:
        if coerce and isinstance(value, str):
            value = next((e for e in spec['enum'] if e.lower() == value.strip().lower()), value)
        return value in spec['enum'], value
    kind = spec['type']
    if kind == 'string':
        return isinstance(value, str), value
    if kind == 'boolean':
        return isinstance(value, bool), value
    if coerce and isinstance(value, str):
        try:
            value = int(value) if kind == 'integer' else float(value)
        except ValueError:
            pass
    if coerce and kind == 'integer' and isinstance(value, float) and value.is_integer():
        value = int(value)
    numeric = (int,) if kind == 'integer' else (int, float)
    return isinstance(value, numeric) and not isinstance(value, bool), value


class Registry:
    def __init__(self):
        self.tools = {}

    def register(self, fn, sensitive=False):
        """Add a function as a tool. Its schema comes from its name, the first line of its docstring and its
        annotated parameters; parameters without a default are required."""
        # TODO
        raise NotImplementedError('register')

    def schemas(self):
        """What a model is shown: every tool's schema, without the function itself."""
        return [{k: v for k, v in tool.items() if k != 'fn'} for tool in self.tools.values()]

    def validate(self, name, args, coerce=True):
        """Check a call against its tool's schema. Returns (args, errors): the arguments, fixed where `coerce`
        allows, and a list of problems that is empty when the call is valid."""
        # TODO
        raise NotImplementedError('validate')

    def call(self, name, args):
        """Run a tool with arguments that have passed validate."""
        return self.tools[name]['fn'](**args)
--- hint
`typing.get_origin(annotation) is typing.Literal` spots a `Literal`, and `typing.get_args(annotation)` gives its values. For each parameter `p`, `p.annotation` is its annotation, and `p.default is inspect.Parameter.empty` means it has no default.
--- hint
In `validate`, start with a `missing argument 'x'` error for each required key that isn't in `args`. Then loop over `args.items()`. A key that isn't in the schema's `properties` gets `unexpected argument 'x'`. For the rest, `ok, value = check_value(spec, value, coerce)`: keep `value` in the fixed arguments, and if it's not `ok`, add an error that uses `describe(spec)`.
--- tests
from typing import Literal

import pytest

from agent import SENSITIVE, TOOLS, Shop
from agent.tools import Registry, schema_for


def registry():
    shop = Shop()
    r = Registry()
    for name in TOOLS:
        r.register(getattr(shop, name), sensitive=name in SENSITIVE)
    return r


def test_schema_for():
    assert schema_for(str) == {'type': 'string'} and schema_for(int) == {'type': 'integer'}
    assert schema_for(float) == {'type': 'number'} and schema_for(bool) == {'type': 'boolean'}
    assert schema_for(Literal['a', 'b']) == {'type': 'string', 'enum': ['a', 'b']}
    with pytest.raises(TypeError):
        schema_for(list)


def test_register_builds_the_schema():
    tool = registry().tools['issue_refund']
    assert tool['description'] == 'Refund an order. This changes the shop, so use it only when the refund policy allows.'
    assert tool['parameters'] == {'type': 'object', 'required': ['order_id', 'amount'],
                                  'properties': {'order_id': {'type': 'integer'}, 'amount': {'type': 'number'}}}
    assert tool['sensitive'] and not registry().tools['get_order']['sensitive']

    def greet(name: str, polite: bool = True):
        """Say hello.

        More detail, which the model doesn't need."""
    r = Registry()
    r.register(greet)
    assert r.tools['greet']['description'] == 'Say hello.', 'only the first line of the docstring'
    assert r.tools['greet']['parameters']['required'] == ['name'], 'a parameter with a default is optional'


def test_a_valid_call_has_no_errors():
    args, errors = registry().validate('search_policy', {'topic': 'refunds'})
    assert errors == [] and args == {'topic': 'refunds'}


def test_validate_names_every_problem():
    r = registry()
    _, errors = r.validate('lookup_order', {'order_id': 1})
    assert len(errors) == 1 and 'lookup_order' in errors[0] and 'get_order' in errors[0], 'list the tools that exist'
    _, errors = r.validate('send_email', {'recipient': 'a@b.c', 'subject': 'Hi', 'body': 7})
    assert any("'to'" in e and 'missing' in e for e in errors)
    assert any("'recipient'" in e and 'unexpected' in e for e in errors)
    assert any("'body'" in e and 'string' in e for e in errors)
    assert len(errors) == 3
    _, errors = r.validate('get_order', ['1042'])
    assert errors, 'args must be a dict'


def test_coercion_fixes_only_obvious_slips():
    r = registry()
    args, errors = r.validate('issue_refund', {'order_id': '1042', 'amount': '49.5'})
    assert errors == [] and args == {'order_id': 1042, 'amount': 49.5} and type(args['order_id']) is int
    _, errors = r.validate('issue_refund', {'order_id': '1042', 'amount': 49.5}, coerce=False)
    assert len(errors) == 1, 'without coercion, a string is not an integer'
    args, errors = r.validate('search_policy', {'topic': 'Refunds'})
    assert errors == [] and args['topic'] == 'refunds'
    _, errors = r.validate('get_order', {'order_id': 'abc'})
    assert len(errors) == 1, "'abc' has no sensible reading as an integer"
