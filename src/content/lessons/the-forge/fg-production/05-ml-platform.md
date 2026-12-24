---
id: ml-platform
title: The ML Platform
summary: The shared tooling that lets a company run many models. Development environments, orchestration, experiment tracking, model registries and compute, reproducibility and lineage, pipelines as cached DAGs, and whether to build or buy.
minutes: 22
xp: 85
tags: production, ml platform, pipelines, reproducibility, model registry
added: 0.5.0
---

With one model, a few scripts and a notebook can work. With fifty, the same problems repeat in every team: everyone writes their own pipelines, notebooks stop running, and nobody knows which data trained the model in production. An **ML platform** is the shared tooling that makes the common path easy and the right way the easy way.

## The pieces

| Component | What it does |
|---|---|
| **Development environment** | Standard images, notebooks and remote machines with GPUs, so every project starts the same way |
| **Data and features** | Access to the warehouse, feature definitions and the feature store |
| **Orchestration** | Runs pipelines as graphs of steps, on a schedule or a trigger, with retries and caching |
| **Experiment tracking** | Records parameters, metrics, artefacts and code versions for every run |
| **Model registry** | Stores model versions with their lineage, evaluation reports and approval status |
| **Deployment and serving** | Turns a registered model into a service or a batch job |
| **Monitoring** | Watches inputs, outputs, performance and costs |
| **Compute management** | Shares clusters and GPUs fairly with queues and quotas |

## Reproducibility and lineage

A trained model is the product of five things: **code, data, configuration, environment** (library and driver versions) and **randomness**. To reproduce it you need all five, so record all five for every run. **Lineage** connects them: for any model in production, you can find the data snapshot, code commit and parameters that made it, and every model that a given dataset fed into.

## Pipelines as cached graphs

A pipeline is a directed acyclic graph (DAG) of steps: load data, clean it, build features, train, evaluate. Running every step every time wastes hours, so orchestrators **cache** results.

The trick is a **cache key** for each step: a hash of the step's code version, its parameters, and the cache keys of its inputs. If the key matches a stored result, reuse it. Because each key includes its inputs' keys:

- changing a step invalidates that step and **everything downstream** of it;
- steps **upstream** or on other branches are reused.

The same keys give you lineage for free. One trap: a step like "load the latest data" must include the data snapshot (a date or version) in its parameters. Otherwise its key never changes and the pipeline keeps reusing old data. Steps with uncontrolled randomness have the same problem.

## The model registry

A registry moves each model version through stages, typically *staging*, *production* and *archived*, with an evaluation report, a model card and an approval attached to each promotion. Rolling back means promoting the previous version again, which only works if its features and serving code still exist.

## From notebook to production

Notebooks are excellent for exploring and poor for production: hidden state, out-of-order cells and no tests. A healthy path moves code from notebooks into modules with tests, run by the orchestrator, in the same container image as development. Keeping the development and production environments the same removes a whole class of "works on my machine" bugs.

## Build or buy?

- **Buy** (managed services or established open-source tools) when the component isn't what makes your company different, which is most of the time.
- **Build** when you have unusual scale or needs, and the people to maintain it for years.
- Count the full cost of building: maintenance, upgrades, documentation and support for every team that uses it.
- Watch for **lock-in**: prefer open formats and interfaces, so you can switch later.

Good platform teams treat data scientists as their customers and measure success by how quickly an idea can go from a notebook to a monitored model in production.

:::exercise
id: prod-pipeline-cache
title: A cached pipeline
--- prompt
A pipeline is a dict from step name to `{"deps": [...], "code": version, "params": {...}}`. Write:

- `topo_order(steps)`: the step names in an order where every step comes after all its dependencies. When several steps are ready, take them in alphabetical order. Raise `ValueError` if there's a cycle.
- `cache_keys(steps)`: a dict from each step to its cache key: the SHA-256 hex digest of `json.dumps([name, code, params, dep_keys], sort_keys=True).encode()`, where `dep_keys` lists the cache keys of its dependencies in the order they're listed.
- `plan_run(steps, cache)`: the steps whose key isn't in the set `cache`, in topological order.
--- starter
import hashlib
import json

def topo_order(steps):
    return sorted(steps)


def cache_keys(steps):
    return {name: name for name in steps}


def plan_run(steps, cache):
    return topo_order(steps)
--- solution
import hashlib
import heapq
import json

def topo_order(steps):
    waiting = {name: len(spec["deps"]) for name, spec in steps.items()}
    children = {name: [] for name in steps}
    for name, spec in steps.items():
        for d in spec["deps"]:
            children[d].append(name)
    ready = [name for name, n in waiting.items() if n == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for child in children[name]:
            waiting[child] -= 1
            if waiting[child] == 0:
                heapq.heappush(ready, child)
    if len(order) != len(steps):
        raise ValueError("the pipeline has a cycle")
    return order


def cache_keys(steps):
    keys = {}
    for name in topo_order(steps):
        spec = steps[name]
        payload = [name, spec["code"], spec["params"], [keys[d] for d in spec["deps"]]]
        keys[name] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return keys


def plan_run(steps, cache):
    keys = cache_keys(steps)
    return [name for name in topo_order(steps) if keys[name] not in cache]
--- tests
import copy
import hashlib
import json
steps = {
    "load": {"deps": [], "code": "v1", "params": {"snapshot": "2026-12-01"}},
    "clean": {"deps": ["load"], "code": "v2", "params": {}},
    "features": {"deps": ["clean"], "code": "v3", "params": {"window": 7}},
    "train": {"deps": ["features"], "code": "v1", "params": {"lr": 0.1, "seed": 0}},
    "evaluate": {"deps": ["train", "features"], "code": "v1", "params": {}},
    "report": {"deps": ["clean"], "code": "v1", "params": {}},
}
order = topo_order(steps)
assert order == ["load", "clean", "features", "report", "train", "evaluate"], f"Got {order}: take ready steps alphabetically"
keys = cache_keys(steps)
expected = hashlib.sha256(json.dumps(["load", "v1", {"snapshot": "2026-12-01"}, []], sort_keys=True).encode()).hexdigest()
assert keys["load"] == expected, "Hash json.dumps([name, code, params, dep_keys], sort_keys=True)"
assert len(set(keys.values())) == 6
cache = set(keys.values())
assert plan_run(steps, cache) == [], "Nothing changed, so nothing runs"
c1 = copy.deepcopy(steps); c1["train"]["params"]["lr"] = 0.05
assert plan_run(c1, cache) == ["train", "evaluate"], "A new learning rate reruns train and everything downstream of it"
c2 = copy.deepcopy(steps); c2["load"]["params"]["snapshot"] = "2026-12-08"
assert plan_run(c2, cache) == order, "New data reruns the whole pipeline"
c3 = copy.deepcopy(steps); c3["clean"]["code"] = "v3"
assert plan_run(c3, cache) == ["clean", "features", "report", "train", "evaluate"]
c4 = copy.deepcopy(steps); c4["train"]["params"] = {"seed": 0, "lr": 0.1}
assert plan_run(c4, cache) == [], "The order of parameters mustn't change the key"
try:
    topo_order({"a": {"deps": ["b"], "code": "1", "params": {}}, "b": {"deps": ["a"], "code": "1", "params": {}}})
    raise AssertionError("A cycle should raise ValueError")
except ValueError:
    pass
--- hint
Use Kahn's algorithm: count each step's unfinished dependencies, keep the ready steps in a heap (`heapq`) so the alphabetically first comes out first, and raise if some steps never become ready. Compute the keys in topological order so each step's dependency keys already exist.
:::

:::quiz
Q: In a pipeline load → clean → features → train → evaluate, with a report step that also depends on clean, which steps rerun when the features code changes? (Select all that apply.)
+ features
+ train
+ evaluate
- report
- clean
E: A change invalidates the step and everything downstream of it; report and clean don't depend on features.

Q: A step "load the latest data" has no parameters. What goes wrong with caching?
+ Its cache key never changes, so the pipeline keeps reusing the first data it loaded
- It runs every time
- The cache fills up
- Nothing: the orchestrator detects new data automatically
E: Put the snapshot date or data version in its parameters.

Q: A colleague retrains your model with the same code and the same data, and gets different metrics. What else could differ? (Select all that apply.)
+ Library or driver versions
+ Random seeds or non-deterministic GPU operations
+ Configuration values
- The model registry's stage names
E: A model depends on code, data, configuration, environment and randomness. Record all five.

Q: When does it make most sense to build a platform component yourself rather than buy one?
+ When your needs are unusual, and you can maintain it
- Whenever an engineer has time to start building one this month
- Always: it avoids paying for licences and depending on others
- Never: bought components are better by definition, and cheaper
E: Building is a long-term commitment; most components aren't a competitive advantage.
:::
