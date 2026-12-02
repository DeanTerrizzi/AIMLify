---
id: schema
title: Validate every request
file: service/schema.py
xp: 50
minutes: 35
---
--- prompt
Your churn model will sit behind a web API, and other teams' code will call it. Some of those callers will have bugs: a fee sent as text, a missing field, a country called "Atlantis". **A model fed garbage returns confident garbage**, so production ML starts with validating inputs and rejecting bad ones with a clear message.

`SCHEMA` describes each field, and the `ValidationError` exception is defined for you. Write **`validate(record)`**, which returns a list of problems, each reading `"field: what's wrong"`, or `[]` for a valid record. Check the fields in `SCHEMA` order:

- If `record` isn't a dict, return `['record must be an object']`.
- **Missing or `None`**: `"plan: required"` for required fields; optional fields may be absent or `None`.
- **Type** (report this and skip the field's other checks):
  - `int` fields need a Python `int`. Booleans don't count: `True` is technically an `int` in Python.
  - `number` fields accept `int` or `float` (not booleans, and not NaN or infinity).
  - `category` fields must be one of `choices`: `"plan: must be one of basic, plus, pro"`.
  - `code` fields must match `pattern`: `"country: must be a two-letter country code"`.
- **Range**: `"monthly_fee: must be at least 0"`, or `"tenure_months: must be at most 600"`.
- Finally, every key that isn't in `SCHEMA` gets `"colour: unexpected field"`.

Notice what *isn't* an error: a country code the model has never seen, like `"MX"`. That's valid input from a new market. Spotting that the traffic has changed is the monitoring's job (step 5), not the validator's. Rejecting it would turn a business opportunity into an outage.

Being strict about unexpected fields is a judgement call. It catches clients sending the wrong payload, at the cost of breaking callers who add fields. Be ready to defend your choice.

--- starter
"""What a valid request looks like, and a validator that says exactly what's wrong."""
import math
import re

SCHEMA = {
    'tenure_months': {'type': 'int', 'min': 0, 'max': 600, 'required': True},
    'monthly_fee': {'type': 'number', 'min': 0, 'max': 1000, 'required': True},
    'plan': {'type': 'category', 'choices': ['basic', 'plus', 'pro'], 'required': True},
    'country': {'type': 'code', 'pattern': r'^[A-Z]{2}$', 'required': True},
    'sessions_per_week': {'type': 'number', 'min': 0, 'max': 200, 'required': True},
    'support_tickets': {'type': 'int', 'min': 0, 'max': 1000, 'required': True},
    'payment_method': {'type': 'category', 'choices': ['card', 'paypal', 'invoice'], 'required': True},
    'last_login_days': {'type': 'int', 'min': 0, 'max': 3650, 'required': False},
}


class ValidationError(Exception):
    def __init__(self, errors):
        super().__init__('; '.join(errors))
        self.errors = list(errors)


def validate(record):
    """A list of problems with one request record ([] if it's valid). Each problem reads 'field: what's wrong'."""
    # TODO
    raise NotImplementedError('validate')

--- hint
Loop `for field, spec in SCHEMA.items():` with `value = record.get(field)`. Handle `value is None` first (required or not), then check the type for `spec['type']`, using `continue` after a type error so a wrong type isn't also reported as out of range.

--- hint
The boolean trap: `isinstance(True, int)` is `True` in Python, so test `isinstance(value, bool) or not isinstance(value, int)` for integers. For numbers, also reject non-finite values with `math.isfinite(value)`. For `code` fields, `re.match(spec['pattern'], value)`.

--- hint
Range checks only run once the type is right: `if 'min' in spec and value < spec['min']`, then `elif` for `max`. Unexpected fields come last: `for field in record: if field not in SCHEMA`.

--- tests
import math

from service.schema import validate

GOOD = {'tenure_months': 12, 'monthly_fee': 19.5, 'plan': 'plus', 'country': 'US', 'sessions_per_week': 4.5, 'support_tickets': 1, 'payment_method': 'card', 'last_login_days': 3}


def test_valid_records_have_no_errors():
    assert validate(GOOD) == []
    assert validate({k: v for k, v in GOOD.items() if k != 'last_login_days'}) == [], 'last_login_days is optional'
    assert validate(dict(GOOD, last_login_days=None)) == []
    assert validate(dict(GOOD, sessions_per_week=5, country='MX')) == [], 'ints are fine for number fields, and MX is a valid new market'


def test_missing_required_fields():
    record = dict(GOOD, country=None)
    del record['plan']
    assert validate(record) == ['plan: required', 'country: required']


def test_types():
    assert validate(dict(GOOD, tenure_months='12')) == ['tenure_months: must be an integer']
    assert validate(dict(GOOD, tenure_months=12.0)) == ['tenure_months: must be an integer']
    assert validate(dict(GOOD, support_tickets=True)) == ['support_tickets: must be an integer'], 'True is not a ticket count'
    assert validate(dict(GOOD, monthly_fee='free')) == ['monthly_fee: must be a number']
    assert validate(dict(GOOD, monthly_fee=math.nan)) == ['monthly_fee: must be a number']


def test_ranges():
    assert validate(dict(GOOD, monthly_fee=-1)) == ['monthly_fee: must be at least 0']
    assert validate(dict(GOOD, tenure_months=601)) == ['tenure_months: must be at most 600']
    assert validate(dict(GOOD, tenure_months=600, monthly_fee=0)) == []


def test_categories_and_codes():
    assert validate(dict(GOOD, plan='gold')) == ['plan: must be one of basic, plus, pro']
    assert validate(dict(GOOD, country='Atlantis')) == ['country: must be a two-letter country code']
    assert validate(dict(GOOD, country='us')) == ['country: must be a two-letter country code']


def test_unexpected_fields_and_non_objects():
    assert validate(dict(GOOD, colour='red', churned=1)) == ['colour: unexpected field', 'churned: unexpected field']
    assert validate([1, 2]) == ['record must be an object']


def test_every_problem_is_reported():
    errors = validate({'tenure_months': -5, 'monthly_fee': 'x', 'plan': 'gold', 'country': 'US', 'sessions_per_week': 1, 'support_tickets': 0, 'payment_method': 'cash', 'extra': 1})
    assert errors == ['tenure_months: must be at least 0', 'monthly_fee: must be a number', 'plan: must be one of basic, plus, pro', 'payment_method: must be one of card, paypal, invoice', 'extra: unexpected field']
