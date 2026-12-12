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
    start = text.find('{')
    if start < 0:
        raise ParseError(f'there is no JSON object in your reply; {ACTIONS}')
    depth, quote, escaped = 0, None, False
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in '"\'':
            quote = ch
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


def repair(candidate):
    """Fix the slips models make in JSON: single-quoted strings, Python's True, False and None, trailing commas, and
    brackets or a string left open at the end."""
    out, closers, quote, i = [], [], None, 0
    while i < len(candidate):
        ch = candidate[i]
        if quote:
            if ch == '\\' and i + 1 < len(candidate):
                following = candidate[i + 1]
                out.append("'" if quote == "'" and following == "'" else ch + following)
                i += 2
                continue
            if ch == quote:
                out.append('"')
                quote = None
            else:
                out.append('\\"' if ch == '"' else ch)
        elif ch in '"\'':
            out.append('"')
            quote = ch
        elif ch in '{[':
            out.append(ch)
            closers.append('}' if ch == '{' else ']')
        elif ch in '}]':
            _drop_trailing_comma(out)
            out.append(ch)
            if closers:
                closers.pop()
        elif ch.isalpha() or ch == '_':
            word = re.match(r'\w+', candidate[i:]).group()
            out.append(LITERALS.get(word, word))
            i += len(word)
            continue
        else:
            out.append(ch)
        i += 1
    if quote:
        out.append('"')
    _drop_trailing_comma(out)
    return ''.join(out) + ''.join(reversed(closers))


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
    try:
        if lenient:
            candidate = extract(text)
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                obj = json.loads(repair(candidate))
        else:
            obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ParseError(f'your reply is not valid JSON ({e.msg}); {ACTIONS}')
    if isinstance(obj, dict) and isinstance(obj.get('answer'), str):
        return {'answer': obj['answer']}
    if isinstance(obj, dict) and isinstance(obj.get('tool'), str):
        args = obj.get('args', {})
        if not isinstance(args, dict):
            raise ParseError('"args" must be a JSON object')
        return {'tool': obj['tool'], 'args': args}
    raise ParseError(f'that JSON is not an action; {ACTIONS}')
