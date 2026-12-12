---
id: runner
title: Never run anything twice
file: lab/runner.py
kind: code
xp: 60
minutes: 30
---
--- prompt
Every run in a study should happen exactly once and be written down the moment it finishes. Then a crash, a closed laptop or a bug in your analysis costs at most the run that was in progress: run the script again and it carries on from where it stopped. Write two functions in `lab/runner.py`:

1. **`run_all(configs, seeds, path=CACHE, log=print)`** trains every configuration with every seed, and returns a list of **records**: seed by seed, and within each seed, configuration by configuration. A record is a dict:
   - `'hash'`: `config_hash(config)`;
   - `'seed'`: the seed, as an `int`;
   - `'config'`: the full configuration as `canonical` writes it, which is `json.loads(canonical(full(config)))`;
   - `'metrics'`: whatever `train(config, seed)` returned;
   - `'version'`: `VERSION`, the version number of the training code.

   Start by loading the cache with `load_cache(path)`. A run whose `(hash, seed)` is already there is reused, not trained again. Append each new run to the file at `path` as soon as it finishes, as one line of `json.dumps(record)`. If `os.path.dirname(path)` isn't empty, create that folder first with `os.makedirs(folder, exist_ok=True)`. At the end, call `log` once with a short summary, such as `'320 runs: 40 trained in 4.1s, 280 from the cache'`.
2. **`load_cache(path=CACHE)`** reads that file back, as a dict from `(hash, seed)` to record. If the file doesn't exist, return `{}`. Skip blank lines, and lines that aren't valid JSON (`json.loads` raises `ValueError` for them), such as the last line of a run cut off while saving. Skip records whose `'version'` isn't the current `VERSION` too: when you change the training code and its `VERSION`, old results disappear instead of mixing with new ones.

One JSON object per line is a format called **JSON Lines**. Appending a line is cheap, and it can't damage the lines already there.

Why seed by seed? If a study stops halfway, every seed it finished has all of its configurations, so every paired comparison can use it.
--- starter
"""Running experiments: every run is saved as soon as it finishes, keyed by its configuration and seed, and a run
that has been saved is never repeated."""
import json
import os
import time

from .config import canonical, config_hash, full
from .train import VERSION, train

CACHE = 'results/runs.jsonl'


def load_cache(path=CACHE):
    """The saved runs in the JSON-lines file at path, as a dict from (hash, seed) to the record.

    Returns {} if the file doesn't exist. Skips blank lines, lines that aren't valid JSON (the last line of a run
    that was interrupted while saving) and records whose 'version' isn't the training code's current VERSION."""
    # TODO
    raise NotImplementedError('load_cache')


def run_all(configs, seeds, path=CACHE, log=print):
    """Every configuration with every seed: a list of records, seed by seed, and within a seed config by config.

    A record is a dict: hash (config_hash of the config), seed (as an int), config (the full config, as canonical
    writes it: json.loads(canonical(full(config)))), metrics (what train returned) and version (VERSION).

    Runs already in the cache are reused. Each new run is trained, then appended to the file at path straight away
    as one line of JSON (creating its folder if needed), so an interrupted study resumes where it stopped. Going seed by seed means that if it stops early, every finished seed is complete.
    Finally calls log once with a short summary: how many runs were trained and how many came from the cache."""
    # TODO
    raise NotImplementedError('run_all')
--- hint
Compute `h = config_hash(config)` once per run and use `(h, seed)` as the key. Append with `with open(path, 'a', encoding='utf-8') as f:` and `f.write(json.dumps(record) + '\n')`.
--- hint
Add each new record to the in-memory cache as well as the file, so that a configuration listed twice isn't trained twice. Count the runs you trained, and time them with `time.time()`, for the summary. In `load_cache`, `record.get('version') == VERSION` decides whether to keep a record.
--- tests
import json

import lab.runner as runner
from lab import VERSION, config_hash, load_cache, run_all

QUIET = dict(log=lambda *args: None)
TINY = {'epochs': 1, 'n_train': 40}  # a real run that takes a moment


def fake_train(calls):
    def train(config, seed):
        calls.append((config_hash(config), seed))
        return {'accuracy': 0.5 + seed / 100 + config.get('lr', 0.1), 'loss': 1.0, 'train_accuracy': 0.9, 'diverged': False}
    return train


def test_every_run_is_trained_once_and_saved(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, 'train', fake_train(calls))
    path = tmp_path / 'results' / 'runs.jsonl'
    configs = [{'lr': 0.1}, {'lr': 0.2}]
    records = run_all(configs, [0, 1, 2], path=str(path), **QUIET)
    assert len(calls) == 6 and len(records) == 6
    assert [(r['seed'], r['config']['lr']) for r in records] == [(0, 0.1), (0, 0.2), (1, 0.1), (1, 0.2), (2, 0.1), (2, 0.2)], 'seed by seed, then config by config'
    first = records[0]
    assert first['hash'] == config_hash({'lr': 0.1}) and first['version'] == VERSION
    assert first['metrics']['accuracy'] == 0.6 and first['config']['batch'] == 32, 'the record holds the full config'
    lines = path.read_text().splitlines()
    assert len(lines) == 6 and json.loads(lines[0]) == first, 'one line of JSON per run, written as it finishes'
    again = run_all(configs + [{'lr': 0.3}], [0, 1, 2], path=str(path), **QUIET)
    assert len(calls) == 9, 'only the three new runs are trained'
    assert again[:2] == records[:2] and len(path.read_text().splitlines()) == 9


def test_the_cache_skips_damaged_lines_and_old_code(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, 'train', fake_train(calls))
    path = str(tmp_path / 'runs.jsonl')
    run_all([{'lr': 0.1}], [0, 1], path=path, **QUIET)
    with open(path, 'a') as f:
        f.write('\n{"hash": "abc", "seed": 7, "metr\n')
    h = config_hash({'lr': 0.1})
    assert set(load_cache(path)) == {(h, 0), (h, 1)}
    assert load_cache(str(tmp_path / 'missing.jsonl')) == {}
    monkeypatch.setattr(runner, 'VERSION', VERSION + 1)
    assert load_cache(path) == {}, 'runs saved by an older VERSION of the training code are ignored'
    run_all([{'lr': 0.1}], [0], path=path, **QUIET)
    assert len(calls) == 3, 'so they are trained again'


def test_real_runs_are_reproducible(tmp_path):
    messages = []
    a = run_all([TINY], [3, 4], path=str(tmp_path / 'a.jsonl'), log=messages.append)
    b = run_all([dict(reversed(list(TINY.items())))], [3], path=str(tmp_path / 'b.jsonl'), **QUIET)
    assert a[0]['metrics'] == b[0]['metrics'], 'the same configuration and seed train the same network'
    assert a[1]['metrics'] != a[0]['metrics'], 'a different seed gives a different run'
    assert len(messages) == 1 and isinstance(messages[0], str), 'call log once, with a summary'
