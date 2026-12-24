---
id: eager-graph
title: Eager Execution, Graphs and Tracing
summary: Why frameworks capture programs as graphs, and how. Running op by op versus building a graph first, tracing with stand-in values, what tracing can't see, guards, graph breaks and recompilation in torch.compile, JAX's composable transformations, intermediate representations, and exporting models to run without Python.
minutes: 26
xp: 110
tags: frameworks, tracing, jit, torch-compile, jax, graphs
added: 0.5.0
---

Write `y = torch.relu(x @ w + b)` in PyTorch and three things happen at once: a matrix multiplication runs, then an addition, then a ReLU, each launched on the GPU as soon as Python reaches it. That is **eager execution**, and it is how most people first meet a framework. This lesson is about the alternative, a whole graph of the computation captured before it runs, and about the machinery modern frameworks use to get the benefits of both.

## Two ways to run a model

**Eager execution**, also called define-by-run, runs each operation when Python calls it. It is easy to work with: you can print any tensor, step through with a debugger, and use ordinary Python `if` statements and loops. But every operation pays Python's and the framework's overhead, a few microseconds each, and is a separate GPU kernel that reads its inputs from memory and writes its output back. Above all, the framework never sees more than one operation ahead, so it can't optimise across them.

**Graph execution**, or define-and-run, first builds the whole computation as a data structure and then runs it. TensorFlow 1 worked this way. A runtime that can see the whole graph can:

- **fuse** chains of operations into single kernels, so intermediate results never travel to and from memory;
- **plan memory** for every tensor in advance;
- **spread** operations across devices;
- **run without Python at all**, in a C++ server or on a phone.

Early graph APIs were awkward to use, though: you wrote code that *described* computations, and errors surfaced far from the line that caused them.

Modern frameworks offer both. You write eager code, and when you want speed you capture a graph from it, with `torch.compile` in PyTorch, `jax.jit` in JAX or `tf.function` in TensorFlow. How they capture it explains most of their surprises.

## Tracing

The simplest way to capture a graph is **tracing**: call the function once with stand-in objects in place of real tensors. Each stand-in records every operation applied to it, along with the new stand-in that operation returns, and the record is the graph. In JAX, the stand-ins are called tracers. They carry a shape and a data type but no values, and the recorded program, a *jaxpr*, is handed to the XLA compiler. PyTorch's `torch.fx` uses proxies in the same way, and produces a graph of nodes that can be inspected, rewritten and turned back into Python code.

A trace is a *specialisation*. It holds for the shapes and data types it was traced with, so `jax.jit` caches compiled versions by input shapes and data types, and traces again whenever a new combination arrives.

## What tracing can't see

A trace records only what happened to the stand-ins, and that has consequences.

**Control flow that depends on values.** `if x.sum() > 0:` asks a question that a stand-in without values can't answer. JAX raises an error. PyTorch's older `torch.jit.trace` ran with a real example input, and silently recorded whichever branch that input took, so the graph gave wrong answers for inputs that should have taken the other branch. The fix is control flow that is itself an operation in the graph: `jnp.where` to select element by element, or `lax.cond`, `lax.scan` and `lax.while_loop` for branches and loops.

**Python loops are unrolled.** A loop over `range(1000)` runs at trace time and records 1,000 copies of its body. That gives correct results but slow compilation, and `lax.scan` keeps the loop as a single operation.

**Side effects happen once, at trace time.** Printing, appending to a list or reading a global variable inside a traced function happens while tracing, not each time the compiled function runs. Random numbers are the classic case: a random generator hidden in global state would be read once and baked in as a constant. That is why JAX requires random keys to be passed in explicitly, and why it asks for *pure* functions, whose outputs depend only on their inputs.

**Shapes are fixed.** Every new input shape means a new trace and a new compilation. A model fed sentences of every length from 1 to 512 would compile hundreds of times. The usual fix is to pad inputs to a few bucket sizes, such as 64, 128, 256 and 512. Some compilers can also treat a dimension as symbolic, and compile one version that works for every size.

## Guards and graph breaks

`torch.compile` captures graphs in a cleverer way. Its front end, TorchDynamo, reads the function's Python bytecode as it is about to run, follows the code, and pulls out the runs of tensor operations into graphs, leaving the rest to ordinary Python.

With each captured graph it records **guards**: the conditions under which the graph is still valid, such as the input shapes and data types, the values of any Python numbers and flags the code depended on, and which module is being called. Every call checks the guards. If one fails, it recompiles, up to a limit, after which it falls back to eager execution.

When it reaches code it can't capture, it inserts a **graph break**. It compiles the graph captured so far, runs the awkward code eagerly, and starts a new graph afterwards. Code that can cause a break includes:

- a library it doesn't understand;
- `.item()`, which pulls a value out of a tensor and into Python;
- `print` statements;
- data-dependent Python branches.

Each break splits the program into smaller graphs, with fewer chances to optimise and more overhead between them.

A few habits help:

- Compile the model, or the whole training step, and keep data-dependent logic outside it.
- Expect the first calls to be slow while compilation happens.
- Use logging to list graph breaks and recompilations. `fullgraph=True` turns any graph break into an error instead.

## Composable transformations

JAX takes the idea further. Its transformations are interpreters that run a function on special stand-ins, and they compose freely:

- `jit` compiles a function with XLA.
- `grad` differentiates it.
- `vmap` vectorises it: write the code for one example, and `vmap` adds a batch dimension to every operation inside.
- `shard_map` runs it in parallel on many devices, each working on its own share of the data.

So `jit(vmap(grad(loss)))` is a compiled function that returns one gradient per example, which is difficult to write by hand. This only works for pure functions, so JAX code passes parameters and state explicitly, as nested structures of arrays called pytrees, rather than hiding them inside objects. PyTorch's `torch.func` offers the same transformations for PyTorch code.

## Intermediate representations

A captured graph is stored in an **intermediate representation** (IR), such as a jaxpr, an FX graph, StableHLO or ONNX. Most are lists of operations in **static single assignment** form, in which every value is assigned exactly once and carries its shape and data type. Compilers lower an IR in stages, from whole operations such as `matmul` and `softmax`, to loops over memory buffers, to machine code. The next lesson follows that path.

Even before lowering, a graph can be cleaned up with standard passes from compiler design:

- **Dead-code elimination** removes values that never reach an output.
- **Common-subexpression elimination** computes identical expressions once.
- **Constant folding** precomputes anything whose inputs are all constants.
- **Algebraic simplification** rewrites, for example, $x \cdot 1$ as $x$, and two transposes in a row as nothing at all.

## Exporting models

Serving a model without Python means exporting a complete graph, with no breaks allowed:

- `torch.export` produces an `ExportedProgram`, with the allowed ranges of any dynamic dimensions declared up front.
- **ONNX** is a common format that many inference runtimes accept, among them ONNX Runtime and TensorRT.
- Mobile and edge runtimes, such as LiteRT (formerly TensorFlow Lite), Core ML and ExecuTorch, have their own formats and converters.

Always check an exported model against the original on real inputs. Conversions can change numerics, or drop support for an operation.

:::exercise
id: tiny-tracer
title: A tiny tracer
--- prompt
`Proxy` objects stand in for a function's inputs and record every operation into a `Graph`. Each node is a tuple `(name, op, args)`, where `op` is `"add"`, `"sub"` or `"mul"`, and each argument is either a name (a string, for an input or an earlier node) or a constant number.

- Complete `Proxy`: `+`, `-` and `*` must work with the proxy on either side (`x + 1` and `1 + x`), append a node, and return a new proxy for its result. Using a proxy as a condition, as in `if x:`, must raise `TraceError`, because a stand-in has no value to branch on.
- `run(graph, *inputs)`: interpret the graph and return its output, or a tuple if there are several.
- `eliminate_dead_code(graph)`: remove the nodes that don't contribute to any output.
- `eliminate_common_subexpressions(graph)`: when a node repeats an earlier node's op and arguments, drop it and make everything that used it, outputs included, use the earlier one. `add` and `mul` are commutative, so `a * b` and `b * a` count as the same expression.

`trace` is written for you.
--- starter
class TraceError(Exception):
    pass


class Graph:
    def __init__(self):
        self.inputs = []
        self.nodes = []
        self.outputs = []


class Proxy:
    def __init__(self, graph, name):
        self.graph = graph
        self.name = name

    def _emit(self, op, a, b):
        name = f"v{len(self.graph.nodes)}"
        args = tuple(x.name if isinstance(x, Proxy) else x for x in (a, b))
        self.graph.nodes.append((name, op, args))
        return Proxy(self.graph, name)

    def __add__(self, other):
        return self._emit("add", self, other)


def trace(fn, n_inputs):
    graph = Graph()
    proxies = [Proxy(graph, f"x{i}") for i in range(n_inputs)]
    graph.inputs = [p.name for p in proxies]
    result = fn(*proxies)
    results = result if isinstance(result, tuple) else (result,)
    graph.outputs = [r.name if isinstance(r, Proxy) else r for r in results]
    return graph


def run(graph, *inputs):
    return None


def eliminate_dead_code(graph):
    return graph


def eliminate_common_subexpressions(graph):
    return graph
--- solution
class TraceError(Exception):
    pass


class Graph:
    def __init__(self):
        self.inputs = []
        self.nodes = []
        self.outputs = []


class Proxy:
    def __init__(self, graph, name):
        self.graph = graph
        self.name = name

    def _emit(self, op, a, b):
        name = f"v{len(self.graph.nodes)}"
        args = tuple(x.name if isinstance(x, Proxy) else x for x in (a, b))
        self.graph.nodes.append((name, op, args))
        return Proxy(self.graph, name)

    def __add__(self, other):
        return self._emit("add", self, other)

    def __radd__(self, other):
        return self._emit("add", other, self)

    def __sub__(self, other):
        return self._emit("sub", self, other)

    def __rsub__(self, other):
        return self._emit("sub", other, self)

    def __mul__(self, other):
        return self._emit("mul", self, other)

    def __rmul__(self, other):
        return self._emit("mul", other, self)

    def __bool__(self):
        raise TraceError("can't branch on a traced value")


def trace(fn, n_inputs):
    graph = Graph()
    proxies = [Proxy(graph, f"x{i}") for i in range(n_inputs)]
    graph.inputs = [p.name for p in proxies]
    result = fn(*proxies)
    results = result if isinstance(result, tuple) else (result,)
    graph.outputs = [r.name if isinstance(r, Proxy) else r for r in results]
    return graph


OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b}


def run(graph, *inputs):
    env = dict(zip(graph.inputs, inputs))
    value = lambda a: env[a] if isinstance(a, str) else a
    for name, op, args in graph.nodes:
        env[name] = OPS[op](*(value(a) for a in args))
    outs = [value(o) for o in graph.outputs]
    return outs[0] if len(outs) == 1 else tuple(outs)


def eliminate_dead_code(graph):
    live = {o for o in graph.outputs if isinstance(o, str)}
    kept = []
    for name, op, args in reversed(graph.nodes):
        if name in live:
            kept.append((name, op, args))
            live.update(a for a in args if isinstance(a, str))
    graph.nodes = kept[::-1]
    return graph


def eliminate_common_subexpressions(graph):
    seen, rename, nodes = {}, {}, []
    for name, op, args in graph.nodes:
        args = tuple(rename.get(a, a) if isinstance(a, str) else a for a in args)
        key = (op, tuple(sorted(args, key=repr)) if op in ("add", "mul") else args)
        if key in seen:
            rename[name] = seen[key]
        else:
            seen[key] = name
            nodes.append((name, op, args))
    graph.nodes = nodes
    graph.outputs = [rename.get(o, o) if isinstance(o, str) else o for o in graph.outputs]
    return graph
--- tests
import random

f = lambda x, y: (x + y) * (x + y) + 3 * x
g = trace(f, 2)
assert len(g.nodes) == 5, f"(x + y) * (x + y) + 3 * x records 5 operations; got {len(g.nodes)}: {g.nodes}"
assert run(g, 2, 5) == 55, f"Expected 55, got {run(g, 2, 5)}"
rng = random.Random(1)
for _ in range(20):
    a, b = rng.randint(-50, 50), rng.randint(-50, 50)
    assert run(g, a, b) == f(a, b), "The graph must compute the same thing as the function"

assert run(trace(lambda x: 10 - x * 2, 1), 3) == 4, "Constants on the left must work too: 10 - x * 2 at 3 is 4"
assert run(trace(lambda x, y: (x - y, y - x), 2), 7, 2) == (5, -5), "Several outputs come back as a tuple"

def loop(x):
    for _ in range(4):
        x = x * 2
    return x
assert len(trace(loop, 1).nodes) == 4 and run(trace(loop, 1), 3) == 48, "A Python loop is unrolled into one node per iteration"

calls = []
def noisy(x):
    calls.append("traced")
    return x + 1
ng = trace(noisy, 1)
assert run(ng, 1) == 2 and run(ng, 5) == 6 and calls == ["traced"], "Python side effects happen once, while tracing, not each time the graph runs"

def branchy(x):
    if x:
        return x * 2
    return x
try:
    trace(branchy, 1)
    assert False, "Branching on a proxy should raise TraceError"
except TraceError:
    pass

def wasteful(x, y):
    unused = x * 100
    also_unused = unused + y
    return x + y
d = eliminate_dead_code(trace(wasteful, 2))
assert len(d.nodes) == 1 and run(d, 2, 3) == 5, f"Only x + y is needed; got {d.nodes}"

c = eliminate_common_subexpressions(trace(f, 2))
assert len(c.nodes) == 4, f"x + y should be computed once; got {c.nodes}"
assert all(run(c, a, b) == f(a, b) for a, b in [(1, 2), (-3, 4), (10, 0)]), "CSE must not change the results"
sym = eliminate_common_subexpressions(trace(lambda x, y: x * y + y * x, 2))
assert len(sym.nodes) == 2 and run(sym, 3, 4) == 24, f"x * y and y * x are the same expression; got {sym.nodes}"
noncomm = eliminate_common_subexpressions(trace(lambda x, y: (x - y) * (y - x), 2))
assert len(noncomm.nodes) == 3 and run(noncomm, 5, 2) == -9, "Subtraction isn't commutative, so x - y and y - x must both stay"
out = eliminate_common_subexpressions(trace(lambda x, y: (x + y, y + x), 2))
assert len(out.nodes) == 1 and out.outputs[0] == out.outputs[1], "Outputs must be renamed to the surviving node too"
def partly_wasteful(x, y):
    total = x + y
    never_used = total * 7
    scaled = total * x
    return scaled - 1
d = eliminate_dead_code(trace(partly_wasteful, 2))
assert len(d.nodes) == 3 and run(d, 2, 3) == 9, f"Keep every node the output depends on, directly or not, in the original order; only total * 7 is dead. Got {d.nodes}"
--- hint
Each operator method calls `_emit` with the arguments in the right order: `__rsub__(self, other)` handles `other - self`. For dead code, walk the nodes backwards from the outputs, keeping a node only if its name is live and then marking its arguments live. For common subexpressions, keep a dict from `(op, args)` to the first node's name, and a dict that renames duplicates; rename each node's arguments before looking it up.
:::

:::quiz
Q: A function contains `if x.sum() > 0:`, and is captured by a tracer that records whatever happened with one real example input. What goes wrong?
+ The graph contains only the branch that the example took
- Tracing fails with an error every time, because Python's if can't be recorded by any tracer
- The graph runs both branches and averages them
- Nothing, because tracing records both branches
E: Inputs that should take the other branch then get wrong answers. Stand-ins without values can't branch, so a tracer either raises an error, as JAX does, or silently records one branch. Graph-level control flow, such as `where` or `cond`, avoids the problem.

Q: A jitted function contains a Python `for` loop of 1,000 iterations. What does the trace contain?
+ 1,000 copies of the loop body, which makes compilation slow
- A single loop operation
- Only the first iteration
- Nothing until the function is called with real data
E: The loop runs at trace time. A loop primitive such as `lax.scan` keeps it as one operation.

Q: Sentences of every length from 1 to 512 tokens are fed to a compiled model with fixed shapes. What is the usual fix for constant recompilation?
+ Pad the inputs to a few bucket sizes
- Turn off the compiler's cache of earlier versions
- Recompile in a background thread
- Truncate every sentence to the length of the shortest
E: Each new shape means a new trace. A handful of buckets bounds the number of compilations, at the cost of some wasted padding. Marking the length as dynamic is another option.

Q: What is a graph break in `torch.compile`?
+ A point where capture stops and plain Python runs
- An error that stops the program at an unsupported line
- A guard that has failed, so the graph is thrown away
- A part of the graph removed by dead-code elimination
E: A new graph starts after the code that can't be captured. Breaks are legal but costly: smaller graphs give the compiler fewer chances to fuse and plan.

Q: A traced graph computes a = x + y, b = y + x, c = a × b and d = 3 × x, and returns only c. After dead-code elimination and common-subexpression elimination, treating + and × as commutative, how many nodes are left?
= 2 ~ 0
E: d is dead, and b duplicates a, leaving a = x + y and c = a × a.

Q: Why does JAX make you pass random keys explicitly?
+ A hidden global generator would be read only once, when tracing
- Explicit keys generate better random numbers, because each of them is chosen by a person
- GPUs can't produce random numbers without them
- It makes code shorter
E: Anything outside a function's inputs is invisible to the trace, or frozen into it as a constant. Pure functions are what make transformations like jit and vmap safe.
:::
