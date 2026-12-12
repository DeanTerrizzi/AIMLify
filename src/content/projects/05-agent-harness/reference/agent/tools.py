"""A tool registry: JSON schemas built from Python functions, and every call checked against its schema."""
import inspect
import typing

TYPES = {str: 'string', int: 'integer', float: 'number', bool: 'boolean'}


def schema_for(annotation):
    """The JSON schema for a parameter's type annotation: str, int, float, bool, or a Literal of strings."""
    if typing.get_origin(annotation) is typing.Literal:
        return {'type': 'string', 'enum': list(typing.get_args(annotation))}
    if annotation in TYPES:
        return {'type': TYPES[annotation]}
    raise TypeError(f'no JSON schema for the annotation {annotation!r}')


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
        properties, required = {}, []
        for name, p in inspect.signature(fn).parameters.items():
            properties[name] = schema_for(p.annotation)
            if p.default is inspect.Parameter.empty:
                required.append(name)
        self.tools[fn.__name__] = {
            'name': fn.__name__,
            'description': (inspect.getdoc(fn) or '').split('\n')[0],
            'parameters': {'type': 'object', 'properties': properties, 'required': required},
            'sensitive': sensitive,
            'fn': fn,
        }
        return fn

    def schemas(self):
        """What a model is shown: every tool's schema, without the function itself."""
        return [{k: v for k, v in tool.items() if k != 'fn'} for tool in self.tools.values()]

    def validate(self, name, args, coerce=True):
        """Check a call against its tool's schema. Returns (args, errors): the arguments, fixed where `coerce`
        allows, and a list of problems that is empty when the call is valid."""
        if name not in self.tools:
            return args, [f"unknown tool {name!r}; the tools are {', '.join(self.tools)}"]
        if not isinstance(args, dict):
            return args, ['args must be a JSON object']
        params = self.tools[name]['parameters']
        fixed, errors = {}, [f'missing argument {key!r}' for key in params['required'] if key not in args]
        for key, value in args.items():
            spec = params['properties'].get(key)
            if spec is None:
                errors.append(f'unexpected argument {key!r}')
                continue
            ok, fixed[key] = check_value(spec, value, coerce)
            if not ok:
                errors.append(f'argument {key!r} must be {describe(spec)}, not {value!r}')
        return fixed, errors

    def call(self, name, args):
        """Run a tool with arguments that have passed validate."""
        return self.tools[name]['fn'](**args)
