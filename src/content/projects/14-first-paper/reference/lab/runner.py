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
    if not os.path.exists(path):
        return {}
    cache = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get('version') == VERSION:
                cache[(record['hash'], record['seed'])] = record
    return cache


def run_all(configs, seeds, path=CACHE, log=print):
    """Every configuration with every seed: a list of records, seed by seed, and within a seed config by config.

    A record is a dict: hash (config_hash of the config), seed (as an int), config (the full config, as canonical
    writes it: json.loads(canonical(full(config)))), metrics (what train returned) and version (VERSION).

    Runs already in the cache are reused. Each new run is trained, then appended to the file at path straight away
    as one line of JSON (creating its folder if needed), so an interrupted study resumes where it stopped. Going seed by seed means that if it stops early, every finished seed is complete.
    Finally calls log once with a short summary: how many runs were trained and how many came from the cache."""
    cache = load_cache(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    records, trained, started = [], 0, time.time()
    for seed in seeds:
        seed = int(seed)
        for config in configs:
            key = (config_hash(config), seed)
            if key not in cache:
                record = {'hash': key[0], 'seed': seed, 'config': json.loads(canonical(full(config))),
                          'metrics': train(config, seed), 'version': VERSION}
                with open(path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(record) + '\n')
                cache[key] = record
                trained += 1
            records.append(cache[key])
    log(f'{len(records)} runs: {trained} trained in {time.time() - started:.1f}s, {len(records) - trained} from the cache')
    return records
