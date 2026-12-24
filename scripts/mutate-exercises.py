"""Checks that the tests of every coding exercise reject wrong answers.

It makes small, realistic mistakes in each reference solution (a swapped comparison, the wrong axis, `sum` turned into
`len`, a skipped step), runs the exercise's tests on each one, and lists the mistakes that still pass. Some of those
are harmless: they don't change what the code does. The rest are gaps in the tests.

    npm run check:wrong-answers -- [--only=id-part,...] [--jobs=6] [--budget=6] [--json=report.json] [--quiet] [--all]

Code that the starter already gives is left alone. Changes that rarely matter (a different random seed, one training
step more or fewer) are tried but only listed with --all. Runs on ordinary Python rather than Pyodide, because it needs
thousands of runs; the npm script needs `uv`, which fetches the packages. --budget is the time in seconds each exercise
may take before its mistakes are sampled.
"""
from __future__ import annotations

import ast
import copy
import json
import multiprocessing as mp
import os
import re
import signal
import sys
import time
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parent.parent / "src" / "content"


# ---------------------------------------------------------------- reading the content


def sections(text: str) -> tuple[dict[str, str], dict[str, str]]:
    header: dict[str, str] = {}
    parts: dict[str, list[str]] = {}
    current = None
    for line in text.split("\n"):
        m = re.match(r"^---\s*([a-zA-Z][\w-]*)\s*$", line)
        if m:
            current = m.group(1).lower()
            parts[current] = []
        elif current:
            parts[current].append(line)
        else:
            h = re.match(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$", line)
            if h:
                header[h.group(1).lower()] = h.group(2).strip()
    return header, {k: "\n".join(v).strip() for k, v in parts.items()}


def exercises() -> list[dict]:
    found = []
    for path in sorted(ROOT.rglob("*.md")):
        if "projects" in path.relative_to(ROOT).parts:
            continue
        for m in re.finditer(r"^:::(exercise|problem)\s*$([\s\S]*?)^:::\s*$", path.read_text(), re.M):
            header, parts = sections(m.group(2))
            solution = parts.get("solution") if m.group(1) == "exercise" else parts.get("reference")
            if solution and parts.get("tests"):
                found.append({"id": header.get("id", "?"), "file": str(path.relative_to(ROOT)), "starter": parts.get("assistant") or parts.get("starter") or "", "solution": solution, "tests": parts["tests"]})
    return found


# ---------------------------------------------------------------- making mistakes

COMPARE = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is}
ARITHMETIC = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult, ast.FloorDiv: ast.Div, ast.Mod: ast.FloorDiv, ast.Pow: ast.Mult}
# A call swapped for a similar one: plain names and attributes such as np.mean alike.
SWAPS = {"sum": ["len", "mean", "max"], "mean": ["sum", "median"], "max": ["min"], "min": ["max"], "any": ["all"], "all": ["any"], "argmax": ["argmin"], "argmin": ["argmax"], "maximum": ["minimum"], "minimum": ["maximum"], "log": ["log2"], "log2": ["log"], "median": ["mean"], "var": ["std"], "std": ["var"], "sin": ["cos"], "cos": ["sin"], "ceil": ["floor"], "floor": ["ceil"], "append": ["extend"], "zeros": ["ones"], "ones": ["zeros"], "nanmean": ["mean"], "nansum": ["sum"], "popleft": ["pop"], "heappop": ["heappushpop"], "tril": ["triu"], "triu": ["tril"], "searchsorted": [], "lower": ["upper"]}
# A call dropped, leaving its first argument (or its object, for a method).
DROPS = {"abs", "sqrt", "exp", "log", "log1p", "expm1", "sorted", "reversed", "set", "round", "cumsum", "cumprod", "clip", "unique", "flip", "square", "copy", "lower", "upper", "strip", "tanh", "transpose", "sort", "deepcopy", "int"}


class Mistakes:
    """Walks a syntax tree and yields (tree with one mistake, line, description)."""

    def __init__(self, tree: ast.Module, starter: ast.Module):
        self.tree = tree
        self.given = {ast.dump(n) for n in ast.walk(starter) if isinstance(n, ast.stmt) and not isinstance(n, (ast.Pass, ast.Return))}
        self.signatures = {n.name: ast.dump(n.args) for n in ast.walk(starter) if isinstance(n, ast.FunctionDef)}
        self.targets = [n for n in tree.body if ast.dump(n) not in self.given]

    def __iter__(self):
        for top in self.targets:
            name = getattr(top, "name", "(top level)")
            for node, parent, chance in self.walk(top):
                for change, description in self.changes(node, parent):
                    yield self.with_change(node, change), getattr(node, "lineno", 0), name, description, chance or self.minor(node, description)

    def walk(self, top):
        """Every node the learner has to write, with its parent and whether it only feeds a random generator."""
        stack = [(top, None, False)]
        while stack:
            node, parent, chance = stack.pop()
            if isinstance(node, ast.stmt) and ast.dump(node) in self.given:
                continue
            if isinstance(node, ast.arguments) and isinstance(parent, ast.FunctionDef) and self.signatures.get(parent.name) == ast.dump(node):
                continue
            yield node, parent, chance
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("default_rng", "seed", "RandomState"):
                chance = True
            for _, value in ast.iter_fields(node):
                for child in value if isinstance(value, list) else [value]:
                    if isinstance(child, ast.AST):
                        stack.append((child, node, chance or (isinstance(child, ast.keyword) and child.arg in ("random_state", "seed"))))

    def minor(self, node, description: str) -> bool:
        """Changes that seldom make an answer wrong."""
        if description in ("dropped int()", "range stops one early") or description.startswith("dropped random_state"):
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return (isinstance(node.value, int) and node.value >= 30) or (isinstance(node.value, float) and abs(node.value) < 1e-5)
        return False

    def with_change(self, node, change):
        """A copy of the tree where `change` has been applied to the copy of `node`."""
        memo: dict = {}
        tree = copy.deepcopy(self.tree, memo)
        twin = memo[id(node)]
        new = change(twin)
        if new is not twin:

            class Put(ast.NodeTransformer):
                def visit(self, n):
                    return new if n is twin else self.generic_visit(n)

            tree = Put().visit(tree)
            for n in ast.walk(tree):  # A body left empty needs something in it.
                for f in ("body",):
                    if isinstance(getattr(n, f, None), list) and not getattr(n, f) and not isinstance(n, ast.Module):
                        n.body = [ast.Pass()]
        return ast.fix_missing_locations(tree)

    def changes(self, node, parent):
        def put(**fields):
            def apply(n):
                for k, v in fields.items():
                    setattr(n, k, v)
                return n

            return apply

        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            new = COMPARE[type(node.ops[0])]
            yield put(ops=[new()]), f"{type(node.ops[0]).__name__} → {new.__name__}"
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and type(node.op) in ARITHMETIC and not (isinstance(node, ast.BinOp) and any(isinstance(s, (ast.JoinedStr, ast.Constant)) and isinstance(getattr(s, "value", ""), str) for s in (node.left, node.right))):
            new = ARITHMETIC[type(node.op)]
            yield put(op=new()), f"{type(node.op).__name__} → {new.__name__}"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            yield (lambda n: put(left=n.right, right=n.left)(n)), "a @ b → b @ a"
        if isinstance(node, ast.BoolOp):
            new = ast.Or if isinstance(node.op, ast.And) else ast.And
            yield put(op=new()), f"{type(node.op).__name__} → {new.__name__}"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)) and not (isinstance(node.operand, ast.Constant) and isinstance(parent, (ast.Index, ast.Slice, ast.Subscript))):
            yield (lambda n: n.operand), "dropped " + ("not" if isinstance(node.op, ast.Not) else "minus sign")
        if isinstance(node, ast.Constant) and not isinstance(parent, (ast.Expr, ast.JoinedStr, ast.FormattedValue)):
            v = node.value
            if isinstance(v, bool):
                yield put(value=not v), f"{v} → {not v}"
            elif isinstance(v, int) and abs(v) < 10**6:
                yield put(value=v + 1), f"{v} → {v + 1}"
                if v > 0:
                    yield put(value=v - 1), f"{v} → {v - 1}"
            elif isinstance(v, float) and abs(v) > 1e-5:
                yield put(value=v * 1.5), f"{v} → {v * 1.5:g}"
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            for other in SWAPS.get(name, []):

                def swap(n, other=other):
                    if isinstance(n.func, ast.Name):
                        n.func.id = {"mean": "len"}.get(other, other)
                    else:
                        n.func.attr = other
                    return n

                yield swap, f"{name} → {other}"
            if name in DROPS and not isinstance(parent, ast.Expr):
                if node.args:
                    yield (lambda n: n.args[0]), f"dropped {name}()"
                elif isinstance(f, ast.Attribute):
                    yield (lambda n: n.func.value), f"dropped .{name}()"
            for i, k in enumerate(node.keywords):
                if k.arg and k.arg not in ("dtype", "seed", "maxlen"):

                    def without(n, i=i):
                        del n.keywords[i]
                        return n

                    yield without, f"dropped {k.arg}={ast.unparse(k.value)}"
            if name == "range" and len(node.args) == 1:
                yield (lambda n: put(args=[ast.BinOp(n.args[0], ast.Sub(), ast.Constant(1))])(n)), "range stops one early"
        if isinstance(node, ast.Attribute) and node.attr == "T":
            yield (lambda n: n.value), "dropped .T"
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice) and isinstance(node.ctx, ast.Load):
            yield (lambda n: n.value), f"dropped [{ast.unparse(node.slice)}]"
        if isinstance(node, ast.IfExp):
            yield (lambda n: n.body), "always the first case"
            yield (lambda n: n.orelse), "always the second case"
        if isinstance(node, (ast.If, ast.While)) and not isinstance(node, ast.While):
            yield put(test=ast.Constant(True)), "if → always"
            yield put(test=ast.Constant(False)), "if → never"
        if isinstance(node, (ast.AugAssign, ast.Break, ast.Continue)) or (isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant)):
            yield (lambda n: ast.Pass()), f"skipped `{ast.unparse(node)[:60]}`"
        if isinstance(node, ast.Assign) and all(isinstance(t, (ast.Subscript, ast.Attribute)) for t in node.targets):
            yield (lambda n: ast.Pass()), f"skipped `{ast.unparse(node)[:60]}`"


# ---------------------------------------------------------------- running the tests


def attempt(code: str, tests: str, limit: float, cwd: str) -> tuple[bool, float]:
    """Runs the code and then its tests in a forked child. True if everything passes within the limit."""
    started = time.time()
    pid = os.fork()
    if pid == 0:
        try:
            os.setpgid(0, 0)
            sink = os.open(os.devnull, os.O_WRONLY)
            os.dup2(sink, 1)
            os.dup2(sink, 2)
            os.chdir(cwd)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.setitimer(signal.ITIMER_REAL, limit)
            sys.setrecursionlimit(3000)
            ns = {"__name__": "__main__"}
            exec(compile(code, "<solution>", "exec"), ns)
            exec(compile(tests, "<tests>", "exec"), ns)
            os._exit(0)
        except BaseException:
            os._exit(1)
    _, status = os.waitpid(pid, 0)
    return status == 0, time.time() - started


def warm_up(source: str) -> None:
    for name in ("numpy", "pandas", "sklearn", "scipy", "matplotlib", "statsmodels"):
        if re.search(rf"^\s*(import|from)\s+{name}\b", source, re.M):
            try:
                __import__(name)
                if name == "sklearn":
                    for m in set(re.findall(r"from\s+(sklearn\.[\w.]+)", source)):
                        __import__(m)
            except ImportError:
                pass


def examine(job: tuple[dict, float]) -> dict:
    ex, budget = job
    import tempfile
    import warnings

    warnings.filterwarnings("ignore")
    warm_up(ex["solution"] + "\n" + ex["tests"])
    result = {"id": ex["id"], "file": ex["file"], "tried": 0, "caught": 0, "missed": [], "minor": [], "functions": {}}
    with tempfile.TemporaryDirectory() as cwd:
        ok, base = attempt(ex["solution"], ex["tests"], 60, cwd)
        result["seconds"] = round(base, 2)
        if not ok:
            result["error"] = "the reference solution fails here"
            return result
        tree = ast.parse(ex["solution"])
        try:
            starter = ast.parse(ex["starter"])
        except SyntaxError:
            starter = ast.Module([], [])
        original = ast.unparse(tree)
        seen, mistakes = {original}, []
        for changed, line, name, description, minor in Mistakes(tree, starter):
            code = ast.unparse(changed)
            if code not in seen:
                seen.add(code)
                mistakes.append((code, line, name, description, minor))
        limit = max(2.0, 4 * base + 1)
        # Slow exercises get an even sample of their mistakes instead of all of them.
        room = max(8, int(budget / max(base, 0.02)))
        step = max(1, len(mistakes) / room)
        chosen = [mistakes[int(i * step)] for i in range(min(room, len(mistakes)))]
        result["possible"] = len(mistakes)
        lines = ex["solution"].split("\n")
        for code, line, name, description, minor in chosen:
            passed, _ = attempt(code, ex["tests"], limit, cwd)
            if passed and minor:
                result["minor"].append(f"line {line}: {description}")
                continue
            f = result["functions"].setdefault(name, [0, 0])
            f[0] += 1
            result["tried"] += 1
            if passed:
                result["missed"].append({"line": line, "function": name, "mistake": description, "code": lines[line - 1].strip() if 0 < line <= len(lines) else ""})
            else:
                f[1] += 1
                result["caught"] += 1
    return result


def main() -> None:
    options = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--"))
    jobs = exercises()
    if options.get("only"):
        parts = options["only"].split(",")
        jobs = [e for e in jobs if any(p in e["id"] for p in parts)]
    if options.get("shard"):
        k, n = map(int, options["shard"].split("/"))
        jobs = jobs[k - 1 :: n]
    budget = float(options.get("budget", 6))
    started = time.time()
    results = []
    with mp.get_context("spawn").Pool(int(options.get("jobs", 6)), maxtasksperchild=12) as pool:
        for r in pool.imap_unordered(examine, [(e, budget) for e in jobs]):
            results.append(r)
            if "quiet" in options:
                continue
            print(f"{r['id']}: {r.get('error') or str(r['caught']) + ' of ' + str(r['tried']) + ' caught'}")
            for m in r["missed"]:
                print(f"    line {m['line']}: {m['mistake']}   [{m['code'][:110]}]")
            if "all" in options:
                for m in r["minor"]:
                    print(f"    probably harmless: {m}")
    results.sort(key=lambda r: r["id"])
    if options.get("json"):
        Path(options["json"]).write_text(json.dumps(results, indent=1))
    tried = sum(r["tried"] for r in results)
    caught = sum(r["caught"] for r in results)
    print(f"{len(results)} exercises, {tried} mistakes tried, {caught} caught ({caught / max(1, tried):.0%}), {sum('error' in r for r in results)} not run, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
