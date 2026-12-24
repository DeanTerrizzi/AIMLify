---
id: batch-processing
title: "Batch Processing: From Unix Pipes to Dataflow Engines"
summary: How large datasets are processed offline. The Unix philosophy, MapReduce's map, shuffle and reduce, joins at scale (sort-merge, broadcast and partitioned hash joins) and data skew, dataflow engines such as Spark, query optimisers and single-machine engines, and the batch jobs that build training sets, features and predictions.
minutes: 27
xp: 110
tags: batch-processing, mapreduce, spark, joins, dataflow, shuffle
added: 0.5.0
---

Systems that process data come in three kinds. **Services** answer requests as they arrive, and are judged by response time. **Batch jobs** take a large, fixed input, process it and produce an output, typically on a schedule; nobody is waiting on each record, so they are judged by **throughput**: how much data per hour, or how long the whole job takes. **Stream processors**, the subject of the next two lessons, sit in between: they handle events shortly after they happen.

Most of the data work behind machine learning is batch: building training sets, computing features for millions of entities, backfilling a new feature over years of history, and scoring every customer overnight. This lesson follows batch processing from a single machine to thousands.

## The Unix philosophy

A surprising amount of batch processing can be done with a pipeline of small Unix tools. Suppose a prediction server logs one line per request, holding a time, a request id, a model name, a status code and a latency:

```text
2026-11-03T09:14:02 r-81c2 churn-v7 500 38
```

This finds the three models with the most failed requests (status 500):

```bash
grep ' 500 ' requests.log | cut -d ' ' -f 3 | sort | uniq -c | sort -rn | head -3
```

`cut` keeps the model name, sorting puts equal names next to each other, `uniq -c` counts each group, and the second `sort` ranks the counts.

Each tool does one thing, reads lines on its input and writes lines on its output, and knows nothing about the others. The first `sort` is more capable than it looks: when its input doesn't fit in memory, it sorts chunks, writes them to disk, and merges them, just like an LSM-tree's compaction, so this pipeline works on files far bigger than RAM.

The same design ideas carry over to large-scale systems:

- **A uniform interface.** Any tool can feed any other because everything is a stream of lines.
- **Immutable inputs.** The pipeline never modifies `requests.log`, so you can run it again and again while you experiment, and a bug in the pipeline can't damage the data.
- **Composition.** Small, well-understood steps are combined into bigger jobs.

## MapReduce

In 2004, Google described **MapReduce**, a way to run this kind of job across thousands of machines. Its open-source copy, Hadoop, defined big-data processing for a decade. The model is still the clearest way to understand distributed batch jobs.

The input lives in a distributed file system, split into large blocks across many machines. A job has three stages:

1. **Map.** For each input record, a mapper function emits any number of key–value pairs. In the log example, it skips the successful requests, and for each failed one emits the model's name as the key and 1 as the value. Mappers run in parallel, ideally on the machines that already hold their block of input, so the data doesn't cross the network.
2. **Shuffle.** Every pair is sent to a **reducer** chosen by the hash of its key, so all pairs with the same key meet at the same reducer. Each reducer sorts what it receives by key.
3. **Reduce.** For each key, the reducer function receives all the values for that key and emits the output: here, the sum of the ones.

The shuffle is the expensive part. It moves data across the network, sorts it and writes it to disk, so a good job design minimises how much data is shuffled, for example by summing counts on the mapper side first (a **combiner**) and shuffling one partial count per model instead of one pair per failed request.

Fault tolerance comes from immutability and determinism. If a machine fails, its tasks are simply run again elsewhere on the same input, and since the inputs never change and the functions are deterministic, the result is the same. This is why batch jobs should avoid side effects such as writing to a database from inside a mapper: a retried task would write twice.

## Joins at scale

Real jobs combine datasets: page views with user profiles, transactions with merchants, impressions with clicks. Joins are where most of the cost and most of the cleverness lie. There are three main strategies.

**Sort-merge join (reduce-side).** Both datasets are mapped to pairs keyed by the join key, such as the user id, each record tagged with which dataset it came from. The shuffle brings each user's profile and all of their page views to the same reducer, which can then join them. It works for datasets of any size, at the price of shuffling both.

**Broadcast hash join (map-side).** If one dataset is small, such as a few million user profiles that fit in memory, send a full copy to every mapper. Each mapper loads it into a hash table and joins the big dataset as it streams past. Nothing is shuffled at all.

**Partitioned hash join.** If both datasets are already partitioned the same way, for example both split into 64 parts by the hash of the user id, mapper $i$ only needs partition $i$ of the other dataset. Each pair of partitions is joined independently.

### Skew

All of these assume that keys are spread evenly. Real keys aren't: one celebrity has millions of followers, one merchant has more transactions than ten thousand others, and the reducer that receives the hot key runs for hours after the rest have finished. A job takes as long as its slowest task, so one hot key can dominate the whole run, the tail latency problem again.

The fixes are versions of the salting idea from the sharding lesson: find the hot keys, split each one's records across several reducers by adding a random suffix, and send a copy of the matching records from the other dataset to each of them.

## Dataflow engines

MapReduce writes the output of every stage to the distributed file system, and real jobs chain dozens of stages. All that writing and re-reading is slow. **Dataflow engines** such as Apache Spark, Flink and Tez, and more recently Dask and Ray, treat the whole job as one graph of operators:

- Operators are not limited to map and reduce: there are joins, filters, group-bys and arbitrary functions.
- Data is passed from one operator to the next in memory, or streamed, and only written to disk when it must be, such as for a shuffle.
- The engine sees the whole graph, so it can schedule work where the data is and avoid unnecessary sorting.

Apache Beam often appears in the same list, but it isn't an engine. It's a way of describing a job once, for batch or streaming data, and then running it on an engine you choose, such as Flink, Spark or Google Cloud Dataflow.

Fault tolerance changes too. Instead of re-reading materialised intermediate files, Spark remembers how each piece of data was computed, its **lineage**, and recomputes lost pieces from their inputs. That only works if operators are deterministic. A step that uses an unseeded random number generator or iterates over an unordered set can give different results when recomputed, and the job may then mix data from the two versions.

## Declarative queries and optimisers

Most batch jobs today are written as SQL or as **DataFrame** operations, in Spark, BigQuery, Snowflake, Polars or DuckDB, rather than as hand-written map and reduce functions. Because the job says *what* to compute rather than *how*, a **query optimiser** can rewrite it:

- **Predicate pushdown** applies filters as early as possible, ideally inside the file reader, so that Parquet row groups whose statistics can't match are never read.
- **Column pruning** reads only the columns the query uses.
- **Join planning** picks a broadcast join when one side is small, and reorders joins to keep intermediate results small.

Do you need a cluster at all? Machines with hundreds of gigabytes of memory and dozens of cores are routine, and single-machine engines such as DuckDB and Polars process hundreds of gigabytes of Parquet surprisingly quickly. A distributed engine is worth its overhead when data is genuinely large or the job must be shared across a team's infrastructure. Many datasets are smaller than they feel.

## What batch jobs produce

A batch job's output is usually not a report, but a dataset that something else uses:

- **Training sets** joined from many sources, often with **as-of joins** that attach to each labelled example the feature values as they were at that example's time, not as they are now.
- **Feature backfills:** computing a new feature over years of history, so that a model can be trained with it.
- **Batch predictions:** scoring every user overnight and loading the results into a key–value store for the app to read.
- **Search and vector indexes,** built in bulk from documents and embeddings.

The healthiest pattern treats outputs as immutable too. Write each run's output to a new location, check it, and then switch the pointer that consumers read, atomically. A bad run never overwrites good data, and rolling back means moving the pointer back. Combined with deterministic jobs, this makes every run reproducible: the same code on the same inputs gives the same training set.

:::exercise
id: mini-mapreduce
title: A tiny MapReduce, with two kinds of join
--- prompt
Write a single-machine MapReduce and use it.

- `run_mapreduce(records, mapper, reducer, partitions=4)`: call `mapper(record)` on every record; it yields `(key, value)` pairs. Send each pair to partition `hash(key) % partitions`. Then, partition by partition, sort the pairs by key, group the values of each key into a list, and call `reducer(key, values)`, which yields output records. Return all output records in a list.
- `count_mapper(line)` and `count_reducer(word, counts)`: count how often each word appears across all lines (split on whitespace, lower-case). The reducer yields `(word, total)`. Its values may be partial counts from a combiner, so add them up.
- `join_mapper(record)` and `join_reducer(user_id, records)`: a reduce-side join. Records are dicts with `"table"` set to `"users"` (with `user_id` and `country`) or `"views"` (with `user_id` and `url`). Key every record by its `user_id`. The reducer yields `(url, country)` for each view, using the country of that user's profile. Views whose user has no profile are dropped. Records reach the reducer in no particular order.
- `broadcast_join(views, users)`: the same join without a shuffle: build a dict from the small `users` list, then stream through `views`, returning the list of `(url, country)` pairs.
--- starter
def run_mapreduce(records, mapper, reducer, partitions=4):
    output = []
    for record in records:
        for key, value in mapper(record):
            # Calls the reducer once per value, without grouping by key.
            output.extend(reducer(key, [value]))
    return output


def count_mapper(line):
    for word in line.split():
        yield word.lower(), 1


def count_reducer(word, counts):
    yield word, len(counts)


def join_mapper(record):
    yield record["user_id"], record


def join_reducer(user_id, records):
    # Assumes the profile comes first, which the shuffle doesn't promise.
    country = records[0].get("country")
    for r in records[1:]:
        yield r["url"], country


def broadcast_join(views, users):
    return []
--- solution
def run_mapreduce(records, mapper, reducer, partitions=4):
    shards = [[] for _ in range(partitions)]
    for record in records:
        for key, value in mapper(record):
            shards[hash(key) % partitions].append((key, value))
    output = []
    for shard in shards:
        shard.sort(key=lambda kv: kv[0])
        i = 0
        while i < len(shard):
            key = shard[i][0]
            values = []
            while i < len(shard) and shard[i][0] == key:
                values.append(shard[i][1])
                i += 1
            output.extend(reducer(key, values))
    return output


def count_mapper(line):
    for word in line.split():
        yield word.lower(), 1


def count_reducer(word, counts):
    yield word, sum(counts)


def join_mapper(record):
    yield record["user_id"], record


def join_reducer(user_id, records):
    profiles = [r for r in records if r["table"] == "users"]
    if not profiles:
        return
    country = profiles[0]["country"]
    for r in records:
        if r["table"] == "views":
            yield r["url"], country


def broadcast_join(views, users):
    country = {u["user_id"]: u["country"] for u in users}
    return [(v["url"], country[v["user_id"]]) for v in views if v["user_id"] in country]
--- tests
import random
from collections import Counter

lines = ["the cat sat", "The dog sat", "a cat and a dog", "THE END"]
counts = dict(run_mapreduce(lines, count_mapper, count_reducer))
expected = Counter(w.lower() for line in lines for w in line.split())
assert counts == dict(expected), f"Word counts should match a direct count: expected {dict(expected)}, got {counts}"
for p in (1, 3, 7):
    assert dict(run_mapreduce(lines, count_mapper, count_reducer, partitions=p)) == dict(expected), f"The result must not depend on the number of partitions (failed with {p})"
assert list(count_reducer("cat", [3, 1, 2])) == [("cat", 6)], "A combiner may send partial counts such as 3, 1 and 2, so add the values up instead of counting them"

rng = random.Random(1)
users = [{"table": "users", "user_id": u, "country": rng.choice(["GB", "FR", "JP", "BR"])} for u in range(50)]
views = [{"table": "views", "user_id": rng.randrange(60), "url": f"/page/{rng.randrange(20)}"} for _ in range(600)]
records = users + views
rng.shuffle(records)
reduce_side = run_mapreduce(records, join_mapper, join_reducer, partitions=5)
truth = [(v["url"], users[v["user_id"]]["country"]) for v in views if v["user_id"] < 50]
assert sorted(reduce_side) == sorted(truth), "The reduce-side join should pair every view of a known user with that user's country, wherever the profile lands in the values"
assert sorted(broadcast_join(views, users)) == sorted(truth), "The broadcast join should give exactly the same pairs"


def by_country_mapper(pair):
    url, country = pair
    yield country, 1


per_country = dict(run_mapreduce(reduce_side, by_country_mapper, count_reducer))
assert per_country == dict(Counter(c for _, c in truth)), "Chaining a second job over the join's output should count views per country"
--- hint
Group with a loop over each sorted partition, collecting values while the key stays the same. In the join reducer, separate the profile from the views by their `"table"` field instead of relying on position.
:::

:::quiz
Q: Which stage of a MapReduce job usually costs the most?
+ The shuffle, which crosses the network
- The map, which reads all of the input from disk
- The reduce, which writes the final output
- Starting the tasks on each of the machines
E: It sends every key–value pair to the right reducer, sorted. That's why combiners, broadcast joins and careful partitioning all aim to shuffle less data.

Q: You join a 2 TB table of page views with a 200 MB table of user profiles. Which join strategy avoids a shuffle?
+ A broadcast hash join: send the profiles to every mapper and look them up in memory
- A sort-merge join on the user id
- A partitioned hash join, after repartitioning the views
- A nested-loop join
E: When one side fits in memory, copying it everywhere is far cheaper than shuffling the big side.

Q: A job's reducers mostly finish in 10 minutes, but one runs for 3 hours. What is the likely cause, and the fix?
+ A hot key; split it across several reducers by salting it
- The cluster is too small; add more machines, so that each of them has fewer keys to handle
- The mappers are too slow; add a combiner
- The output is too big; compress it
E: More machines don't help, because the hot key still goes to one reducer. A job is as slow as its slowest task.

Q: Why must operators in a Spark job be deterministic?
+ Lost data is recomputed, and must come out the same
- Because Spark can only run deterministic code on its workers
- Because deterministic code runs faster on a large cluster
- So that the job can be written in SQL
E: Seed random generators, and avoid depending on the iteration order of unordered collections.

Q: Why write each run of a batch job to a new location and then switch a pointer, rather than overwriting the old output?
+ A bad run never destroys good output
- It uses less storage than overwriting does
- It makes the job run faster on large inputs
- Object storage doesn't allow overwriting files
E: Rolling back is just moving the pointer. Immutable outputs make batch pipelines easy to check, roll back and reproduce.
:::
