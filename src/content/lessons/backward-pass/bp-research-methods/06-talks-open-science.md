---
id: talks-open-science
title: Talks, Posters and Open Science
summary: Share research so people understand it, trust it and can build on it. Conference talks and posters, releasing code, data and models with the right licences, model cards and datasheets, reproducibility from seeds to containers, keeping track of experiments, and estimating the energy and carbon cost of your work.
minutes: 28
xp: 130
tags: research, presentations, open science, reproducibility, licences, carbon
added: 0.5.0
---

A paper that nobody understands, or that nobody can reproduce, has little effect. Talks and posters are how most people first meet your work, and released code, data and models are how they build on it. This lesson covers both, along with the record-keeping that makes your own results trustworthy.

## Talks

Conference talks are short: an oral presentation usually lasts 10 to 20 minutes and a spotlight a few minutes. A few principles hold at any length:

- **One message.** Decide what you want the audience to remember, say it early and repeat it at the end. A short talk is an advertisement for the paper, not a replacement for it.
- **Start with a concrete example** of the problem before any formalism.
- **One idea per slide**, with a headline that states the point, such as "Pruning heads hurts translation but not classification", rather than a topic such as "Results".
- **Figures over text.** Build complex figures up in steps, and if you show an equation, say in words what each part means.
- **Rehearse aloud** with a timer, at least once in front of someone who will interrupt you.
- **Take questions well.** Repeat the question for the room, answer briefly, and if you don't know, say so and say how you'd find out.

Longer talks, such as seminars and job talks, leave room for context and several results, but the same rules apply: a clear arc, one message per section and a closing summary. Behavioural Rounds, Research Talks and Take-Homes covers research talks in interviews.

## Posters

Poster sessions are crowded and short on attention, so design for three distances:

- **From across the room**: a title that states the finding, and one large figure.
- **At arm's length**: the problem, the idea and the key result, readable in under a minute.
- **In conversation**: the details you explain in person, plus a QR code linking to the paper and code.

Prepare a 30-second pitch and a 3-minute walk-through, and ask visitors what they work on. The best conversations, and some collaborations, start there.

## Releasing your work

Sharing artefacts multiplies a paper's impact, and many venues now expect it.

- **Code**: release the code that produced the paper's results, with an environment file, a README that reproduces the main table, and a script for each figure. Code that is clean enough to run beats perfect code that's never released.
- **Data**: share it if you can, with a **datasheet** (Gebru and others, 2021) describing how it was collected, what it contains, what it's meant for and its limitations. If you can't share it, say why and describe it.
- **Models**: share weights with a **model card** (Mitchell and others, 2019) covering intended uses, evaluation results across relevant groups and known limitations. Hubs such as Hugging Face host models and datasets with their cards.
- **Licences**: without a licence, others can't legally reuse your work. Common choices are MIT or Apache 2.0 for code and Creative Commons licences such as CC BY for data and text. Model weights are released under open-source licences or custom terms. Check that you're allowed to release what you built on, since datasets and models carry their own licences.

Openness has limits. Some data is private or sensitive, some models are judged too risky to release openly, and companies often publish selectively. When you can't share everything, share what you can: detailed methods, evaluation code, or access for auditors.

## Reproducibility

Terms vary between fields, but three levels are useful. Your work is **repeatable** if you get the same result running your own code again, **reproducible** if others get it with your code and data, and **replicable** if others reach a consistent conclusion with new code or new data. Habits that make the first two easy:

- **Seeds**: set the seed of every random number generator you use (Python's, NumPy's and the framework's), and record them.
- **Determinism**: GPUs use some non-deterministic operations for speed. Frameworks can force deterministic algorithms, at some cost in speed; at the least, know whether your results are bit-for-bit repeatable.
- **Environments**: pin package versions in a lock file or use a container image, and record the hardware and driver versions.
- **Configurations**: store each run's full configuration, and name its results by a **hash of the configuration**. Identical runs then can't be confused, and finished runs are never repeated by accident.
- **Data versions**: record a hash or version of every dataset and preprocessing step.
- **Results from logs**: generate tables and plots from logged results with scripts, never by copying numbers by hand.

The **ML Reproducibility Challenge**, which began in 2018 and became an official NeurIPS track in 2026, invites people to reproduce recently published papers and publishes their reports. It's also excellent training: reproducing a paper teaches you more about it than reading it does.

## Energy and carbon

Training and running models uses energy, and the resulting emissions depend heavily on where and how. A rough estimate of a training run's energy in kilowatt-hours needs four numbers: the average power per GPU $P$ in watts, the number of GPUs $G$, the hours $T$, and the data centre's **power usage effectiveness** (PUE), its total energy use divided by the energy used by its computers, typically between 1.1 and 1.6.

$$E_{\text{kWh}} = \frac{P \cdot G \cdot T \cdot \mathrm{PUE}}{1000}$$

Emissions are that energy times the **carbon intensity** of the electricity, which ranges from under 50 grams of CO₂-equivalent per kilowatt-hour on low-carbon grids to over 700 on coal-heavy ones. The same experiment can differ in emissions more than tenfold depending on where it runs.

Strubell and others (2019) drew wide attention to the energy cost of NLP research. Patterson and others (2021) estimated that the choice of model architecture, processor and data centre could change the carbon footprint of training by roughly 100 to 1,000 times. Luccioni and others (2023) estimated that the final training run of the 176-billion-parameter BLOOM model emitted about 25 tonnes of CO₂-equivalent, and about twice that once hardware manufacturing and idle power were included. Report the compute behind your results, such as GPU type, count and hours, and ideally for the whole project: tuning and failed runs can cost many times the final run.

:::exercise
id: reproducible-runs
title: A tiny experiment manager
--- prompt
Implement the bookkeeping that keeps experiments reproducible:

- `config_hash(config)`: serialise the configuration dict as canonical JSON with `json.dumps(config, sort_keys=True, separators=(",", ":"))`, hash it with SHA-256 and return the first 12 hexadecimal characters.
- `run_all(configs, train, cache)`: for each configuration, call `train(config)` only if its hash isn't already a key in the dict `cache`, storing the result under the hash. Return `(results, n_trained)`: the result of every configuration in order, and how many were actually trained.
- `summarise(configs, results, by)`: group the results by the values of the keys listed in `by`, as tuples. Return a list of `(group, mean, std, n)` with the sample standard deviation (`ddof=1`, or 0.0 for a single run), sorted by mean, highest first, with ties broken by group.
- `training_footprint(gpu_watts, n_gpus, hours, pue=1.2, grid_g_per_kwh=400)`: return `(kwh, kg_co2e)` using the lesson's formula.
--- starter
import hashlib
import json
import numpy as np

def config_hash(config):
    return str(hash(str(config)))[:12]

def run_all(configs, train, cache):
    return [train(c) for c in configs], len(configs)

def summarise(configs, results, by):
    return []

def training_footprint(gpu_watts, n_gpus, hours, pue=1.2, grid_g_per_kwh=400):
    kwh = gpu_watts * n_gpus * hours / 1000
    return kwh, kwh * grid_g_per_kwh
--- solution
import hashlib
import json
import numpy as np

def config_hash(config):
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]

def run_all(configs, train, cache):
    results, trained = [], 0
    for config in configs:
        key = config_hash(config)
        if key not in cache:
            cache[key] = train(config)
            trained += 1
        results.append(cache[key])
    return results, trained

def summarise(configs, results, by):
    groups = {}
    for config, result in zip(configs, results):
        groups.setdefault(tuple(config[k] for k in by), []).append(result)
    rows = []
    for group, values in groups.items():
        v = np.asarray(values, float)
        std = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rows.append((group, float(v.mean()), std, len(v)))
    return sorted(rows, key=lambda row: (-row[1], row[0]))

def training_footprint(gpu_watts, n_gpus, hours, pue=1.2, grid_g_per_kwh=400):
    kwh = gpu_watts * n_gpus * hours * pue / 1000
    return kwh, kwh * grid_g_per_kwh / 1000
--- tests
import hashlib
import json
import numpy as np
calls = []
def train(config):
    # A stand-in for a training run: the score depends on the settings plus seed noise
    calls.append(config_hash(config))
    rng = np.random.default_rng(config["seed"])
    return 0.9 - 0.04 * (np.log10(config["lr"]) + 1) ** 2 - 0.03 * config["wd"] + rng.normal(0, 0.01)
h = config_hash({"lr": 0.1, "seed": 0})
assert len(h) == 12 and int(h, 16) >= 0, "12 hexadecimal characters"
assert h == hashlib.sha256(json.dumps({"lr": 0.1, "seed": 0}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12], "SHA-256 of the canonical JSON"
assert h == config_hash({"seed": 0, "lr": 0.1}), "Key order mustn't change the hash"
assert h != config_hash({"lr": 0.1, "seed": 1}) and h != config_hash({"lr": "0.1", "seed": 0}), "Any change to a value, even its type, changes the hash"
grid = [{"lr": lr, "wd": wd, "seed": s} for lr in (0.01, 0.1, 1.0) for wd in (0.0, 0.5) for s in range(3)]
cache = {}
results, trained = run_all(grid, train, cache)
assert trained == 18 and len(cache) == 18 and len(results) == 18, "Eighteen new runs"
more = grid + [{"lr": 0.1, "wd": 0.0, "seed": 3}]
results2, trained2 = run_all(more, train, cache)
assert trained2 == 1 and len(calls) == 19 and results2[:18] == results, "Rerunning the grid trains only the new configuration"
summary = summarise(grid, results, ["lr", "wd"])
assert len(summary) == 6 and all(n == 3 for _, _, _, n in summary), "Six groups of three seeds"
group, mean, std, n = summary[0]
assert group == (0.1, 0.0) and abs(mean - 0.9) < 0.02 and std > 0, "The best group, with its mean and spread over seeds"
means = [m for _, m, _, _ in summary]
assert means == sorted(means, reverse=True), "Sorted best first"
by_lr = summarise(grid, results, ["lr"])
assert by_lr[0][0] == (0.1,) and by_lr[0][3] == 6, "Grouping by learning rate alone pools weight decays and seeds"
assert summarise([{"a": 1, "seed": 0}], [0.5], ["a"]) == [((1,), 0.5, 0.0, 1)], "A single run has no spread"
kwh, kg = training_footprint(700, 8, 24 * 14)
assert abs(kwh - 2257.92) < 1e-6 and abs(kg - 903.168) < 1e-6, "Eight 700 W GPUs for two weeks at PUE 1.2 on a 400 g/kWh grid"
low = training_footprint(700, 8, 24 * 14, grid_g_per_kwh=30)[1]
assert kg / low > 10, "The same run on a low-carbon grid emits over ten times less"
pair = summarise([{"a": 1, "seed": 0}, {"a": 1, "seed": 1}], [1.0, 3.0], ["a"])
assert pair[0][3] == 2 and abs(pair[0][1] - 2) < 1e-12 and abs(pair[0][2] - np.sqrt(2)) < 1e-12, "The sample standard deviation of 1 and 3 is √2: divide by n - 1"
--- hint
Canonical JSON with sorted keys makes equal configurations serialise identically. In run_all, look the hash up in the cache before training. In summarise, build a dict from each group tuple to its list of results, then compute the statistics and sort with key=lambda row: (-row[1], row[0]).
:::

:::quiz
Q: What should a slide's headline usually be?
+ The point the slide makes, stated as a sentence
- The section name, such as "Results"
- The paper's title
E: A headline like "Pruning heads hurts translation" tells the audience what to see in the figure.

Q: Why name experiment results by a hash of the full configuration?
+ Each configuration gets exactly one name of its own
- Hashes make training faster
- It hides the hyperparameters from reviewers until the paper is accepted
E: The hash is a short, unique fingerprint of exactly what was run. So runs aren't confused or repeated by mistake.

Q: A training run uses 8 GPUs averaging 500 W for 100 hours in a data centre with a PUE of 1.5. How many kilowatt-hours is that?
= 600 ~ 1
E: 500 × 8 × 100 × 1.5 / 1000 = 600 kWh.

Q: What does a datasheet for a dataset describe?
+ Its collection, contents, uses and limits
- Only the file format, such as the type of each column
- The model trained on it, with its scores on the test set
E: It says how the data were collected, what they contain, what they're meant for and where they fall short. Datasheets help others decide whether a dataset suits their purpose.

Q: Which of these is replication rather than reproduction?
+ Reaching a consistent conclusion with new code or new data
- Rerunning the authors' code on their data
- Running your own code again with the same seed
E: Replication tests whether a finding holds beyond the original artefacts.
:::
