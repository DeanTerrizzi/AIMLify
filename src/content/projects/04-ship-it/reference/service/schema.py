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
    if not isinstance(record, dict):
        return ['record must be an object']
    errors = []
    for field, spec in SCHEMA.items():
        value = record.get(field)
        if value is None:
            if spec['required']:
                errors.append(f'{field}: required')
            continue
        kind = spec['type']
        if kind == 'int' and (isinstance(value, bool) or not isinstance(value, int)):
            errors.append(f'{field}: must be an integer')
            continue
        if kind == 'number' and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
            errors.append(f'{field}: must be a number')
            continue
        if kind == 'category' and value not in spec['choices']:
            errors.append(f"{field}: must be one of {', '.join(spec['choices'])}")
            continue
        if kind == 'code' and not (isinstance(value, str) and re.match(spec['pattern'], value)):
            errors.append(f'{field}: must be a two-letter country code')
            continue
        if 'min' in spec and value < spec['min']:
            errors.append(f"{field}: must be at least {spec['min']}")
        elif 'max' in spec and value > spec['max']:
            errors.append(f"{field}: must be at most {spec['max']}")
    for field in record:
        if field not in SCHEMA:
            errors.append(f'{field}: unexpected field')
    return errors
