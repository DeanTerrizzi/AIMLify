---
id: streams-cdc
title: Event Streams, Logs and Change Data Capture
summary: Data that never stops arriving. Events, message queues versus log-based brokers such as Kafka, partitions, offsets and consumer groups, at-least-once and exactly-once delivery, the dual-write problem, change data capture, log compaction, the duality of streams and tables, and how one log can feed both training and serving.
minutes: 25
xp: 110
tags: streaming, kafka, change-data-capture, event-log, messaging
added: 0.5.0
---

A batch job assumes its input is finished: yesterday's logs, last month's orders. Most data is never finished. Users keep clicking, payments keep arriving and sensors keep reporting. A batch job can process this only in chunks, a day or an hour at a time, so its results are always at least that old. **Stream processing** handles data continuously instead, as a sequence of **events**.

An event is a small, immutable record of something that happened at a particular time: a page was viewed, a payment was made, a model made a prediction. **Producers** write events, **consumers** read them, and related events are grouped into **topics** or **streams**. This lesson is about how events travel and are stored, and how a database's own changes can become a stream.

## Message brokers

Producers could send events straight to consumers, over the network or with webhooks, but then every consumer must be online at all times, and a slow consumer slows the producer. Most systems put a **message broker** in between, which accepts events, stores them and delivers them. There are two quite different kinds.

**Message queues**, such as RabbitMQ or Amazon SQS, treat each message as a task. The broker hands each message to one of the consumers, waits for it to **acknowledge** that it has finished, and then deletes the message. If a consumer crashes before acknowledging, the message is delivered again to someone else. This spreads work across consumers nicely, but processing order isn't preserved, and once a message has been handled it is gone.

**Log-based brokers**, such as Apache Kafka, Amazon Kinesis, Pulsar and Redpanda, treat a topic as an **append-only log**, much like the storage engines and replication logs of earlier lessons:

- A topic is split into **partitions**. Each partition is an ordered log stored on disk and replicated across brokers. Producers choose a partition by hashing a key, such as the user id, so all events for one user land in one partition, in order.
- Consumers don't delete anything. Each consumer simply remembers its position in each partition, its **offset**, and reads onwards from there. Messages are kept for a fixed time or size, such as seven days, whether or not anyone has read them.
- A **consumer group** shares the work of reading a topic: each partition is assigned to exactly one consumer in the group, so the group can have at most as many busy consumers as the topic has partitions.

The log design has big advantages. Order is preserved within each partition. A slow consumer only falls behind; it doesn't slow anyone else, and the disk is the buffer. Several independent consumers, a search indexer, a feature pipeline and an archiver, can read the same topic at their own pace. And because messages are kept, a consumer can **replay** history by resetting its offset, after fixing a bug, say, or to build a new derived dataset from the last week of events.

## Delivery guarantees

A consumer reads a message, processes it and then records its offset (**commits** it). A crash can happen between any two of those steps, which gives three possible guarantees:

- **At most once:** commit the offset first, then process. A crash after the commit loses the message.
- **At least once:** process first, then commit. A crash after processing but before the commit means the message is processed again after the restart. This is the usual default.
- **Exactly once:** each message affects the result exactly once, even with crashes and retries.

Exactly once doesn't mean the message is *delivered* once, which is impossible to guarantee. It means the *effects* happen once, which is achievable in two ways. Make processing **idempotent**, so that a duplicate does no harm: give every event a unique id and ignore ids that have already been processed, or write results with keys, so a repeat overwrites with the same value. Or commit the results and the offset together, atomically, which Kafka supports with transactions within its own topics.

## The dual-write problem

Suppose a product catalogue lives in a database, and a search index and a cache must reflect it. The tempting approach is to have the application write to all three. That causes two problems:

- **Partial failure.** The database write succeeds and the index write fails, or the process crashes in between. The two now disagree, and nothing will ever fix it.
- **Race conditions.** Two clients update the same product at about the same time. Their writes can reach the database in one order and the search index in the other, leaving each system holding a different "final" value.

The root cause is that there is no single order of writes that every system follows. The fix is to choose one system of record, and derive everything else from its log of changes, applied in the same order everywhere.

## Change data capture

Databases already keep such a log: the replication log that followers apply, described in the replication lesson. **Change data capture (CDC)** reads that log and publishes every insert, update and delete as an event, usually to a log-based broker. Tools such as Debezium do this for PostgreSQL, MySQL and others. Every derived system, whether a search index, a cache, a data warehouse or a feature store, consumes the stream of changes and applies them in order, so they all converge on the same state as the database. They lag slightly behind, but they never permanently disagree.

A new consumer needs the whole current state, not just recent changes. One option is to start from a consistent snapshot of the database and then apply the changes after the snapshot's log position, as a new follower does. Kafka also offers **log compaction**: for each key, it eventually discards all but the most recent message, and a message with an empty value, a tombstone, eventually removes the key altogether. A compacted topic then holds roughly one message per live key, so it is a complete copy of the current state, and any new consumer can rebuild it by reading from the start.

## Streams and tables

CDC reveals a useful duality. A **table** is the current state, the result of applying every change so far. A **stream** is the history of changes. Each can be built from the other: replay the stream to rebuild the table, or record every change to the table to produce the stream. Some say the log is the real database, and a table is just a cached view of it, kept up to date for fast reads.

This connects to event sourcing, from the data-models lesson. The difference is the level: event sourcing records application events, such as "item added to basket", designed to carry their meaning; CDC records low-level row changes, extracted from a database that was never designed for it. Both give you a replayable history from which other views can be derived.

## Streams in ML systems

Event logs are the backbone of many real-time ML systems:

- **Real-time features.** A fraud model needs "transactions on this card in the last ten minutes". A stream processor computes it continuously from the stream of payments, and writes it to the online feature store. The next lesson covers how.
- **One log for training and serving.** If the online store and the offline training data are both derived from the same log, by the same logic, they can't drift apart, which removes a whole class of training–serving skew.
- **Logging features at serving time.** Many teams log the exact feature values used for every prediction as an event, then join the labels to them later, when they arrive. Training data then reflects exactly what the model saw in production.
- **Predictions as events.** Publishing every prediction feeds monitoring dashboards, drift detection and later evaluation, without adding load to the serving path.
- **Backfills by replay.** A new feature or a bug fix can be applied to history by replaying the log through the new code, as long as the log is retained long enough, or archived to cheap storage.

:::exercise
id: log-compaction
title: Compaction, replay and idempotent consumers
--- prompt
A log is a list of `(offset, key, value)` triples in offset order. A value of `None` is a tombstone that deletes its key.

- `materialise(log)`: replay the log into a dict holding the current value of every live key.
- `compact(log)`: return a shorter log that keeps only the latest entry for each key, in offset order, and drops keys whose latest entry is a tombstone. Replaying the compacted log must give exactly the same state.
- `IdempotentCounter`: complete `handle(event)`, which receives events (dicts with a unique `"id"` and an `"amount"`) under at-least-once delivery, so the same event may arrive more than once. Add each event's amount to `self.total` exactly once.
- `assign(partitions, consumers)`: give each partition to exactly one consumer in a group. Return a dict from consumer to its sorted list of partitions, with every consumer present, and the numbers of partitions per consumer differing by at most one.
--- starter
def materialise(log):
    state = {}
    for offset, key, value in log:
        state[key] = value
    return state


def compact(log):
    return list(log)


class IdempotentCounter:
    def __init__(self):
        self.total = 0

    def handle(self, event):
        self.total += event["amount"]


def assign(partitions, consumers):
    return {consumers[0]: list(partitions)}
--- solution
def materialise(log):
    state = {}
    for offset, key, value in log:
        if value is None:
            state.pop(key, None)
        else:
            state[key] = value
    return state


def compact(log):
    latest = {}
    for offset, key, value in log:
        latest[key] = (offset, key, value)
    return sorted(entry for entry in latest.values() if entry[2] is not None)


class IdempotentCounter:
    def __init__(self):
        self.total = 0
        self.seen = set()

    def handle(self, event):
        if event["id"] in self.seen:
            return
        self.seen.add(event["id"])
        self.total += event["amount"]


def assign(partitions, consumers):
    result = {c: [] for c in consumers}
    for i, p in enumerate(sorted(partitions)):
        result[consumers[i % len(consumers)]].append(p)
    return result
--- tests
import random

log = [(0, "a", 1), (1, "b", 2), (2, "a", 3), (3, "c", 4), (4, "b", None), (5, "d", 5), (6, "c", 6)]
assert materialise(log) == {"a": 3, "c": 6, "d": 5}, f"Expected {{'a': 3, 'c': 6, 'd': 5}}: b was deleted by a tombstone. Got {materialise(log)}"
compacted = compact(log)
assert compacted == [(2, "a", 3), (5, "d", 5), (6, "c", 6)], f"Expected the latest entry per live key, in offset order: [(2, 'a', 3), (5, 'd', 5), (6, 'c', 6)]. Got {compacted}"

rng = random.Random(7)
for trial in range(20):
    long_log = [(i, f"k{rng.randrange(30)}", None if rng.random() < 0.15 else rng.randrange(100)) for i in range(400)]
    small = compact(long_log)
    assert materialise(small) == materialise(long_log), "Replaying the compacted log must rebuild exactly the same state"
    assert len(small) <= 30, "A compacted log holds at most one entry per key"
    assert [e[0] for e in small] == sorted(e[0] for e in small), "Keep the compacted entries in offset order"

counter = IdempotentCounter()
events = [{"id": f"e{i}", "amount": i} for i in range(1, 11)]
deliveries = events + rng.sample(events, 6) + events[:3]
rng.shuffle(deliveries)
for e in deliveries:
    counter.handle(e)
assert counter.total == 55, f"Each event should count once, whatever the duplicates: expected 55, got {counter.total}"

parts = list(range(10))
groups = assign(parts, ["c1", "c2", "c3"])
assert set(groups) == {"c1", "c2", "c3"}, "Every consumer should appear in the assignment"
assert sorted(p for ps in groups.values() for p in ps) == parts, "Each partition must go to exactly one consumer"
sizes = sorted(len(ps) for ps in groups.values())
assert sizes[-1] - sizes[0] <= 1, f"Partitions should be spread evenly; got sizes {sizes}"
assert all(ps == sorted(ps) for ps in groups.values()), "List each consumer's partitions in order"
idle = assign([0, 1], ["c1", "c2", "c3"])
assert sorted(len(ps) for ps in idle.values()) == [0, 1, 1], "With more consumers than partitions, some consumers sit idle"
assert assign([3, 0, 2, 1], ["c1"]) == {"c1": [0, 1, 2, 3]}, "Sort each consumer's partitions, even if they arrive out of order"
--- hint
For compaction, keep a dict from key to its latest `(offset, key, value)`, then drop tombstones and sort by offset. For the counter, remember the ids you have already handled. For the assignment, deal the sorted partitions out to the consumers in turn, like cards.
:::

:::quiz
Q: What does a log-based broker such as Kafka do with a message after a consumer has read it?
+ Keeps it until the retention time or size runs out
- Deletes it once the consumer acknowledges it, to make room for the messages still to come
- Moves it to a dead-letter queue
- Sends it to the next consumer in the group
E: The consumer just advances its offset. Messages stay on disk, so other consumers can read them too, and any consumer can replay.

Q: A topic has 12 partitions, and a consumer group has 20 consumers. How many consumers sit idle?
= 8 ~ 0
E: Each partition goes to one consumer in the group, so at most 12 can be busy.

Q: A consumer processes each message and then commits its offset. It crashes after processing a message but before committing. What happens?
+ The message is processed again after the restart, so the guarantee is at least once
- The message is lost
- The broker detects the crash and undoes the processing
- Nothing, because the offset is committed automatically
E: Making the processing idempotent turns at-least-once delivery into an exactly-once effect.

Q: Why is writing to a database and then to a search index from the application risky?
+ A crash in between can leave them inconsistent
- Search indexes can't be written to directly by an application
- It doubles the storage needed
- Databases forbid applications from writing elsewhere
E: So can concurrent updates that arrive in different orders. Deriving the index from the database's change stream gives every system the same order of writes.

Q: What does log compaction keep?
+ The most recent message for each key
- Every message from the last seven days
- One message per partition, chosen at random
- A summary of every key's complete history
E: Keys whose latest message is a tombstone eventually disappear. A compacted topic holds a complete copy of the current state, so a new consumer can rebuild it from the start.

Q: Why does deriving both the online feature store and the offline training data from one event log help?
+ Both are computed by the same logic, so they can't drift apart
- It makes the online store faster, because the log keeps every value in the memory
- Event logs don't need a schema
- The model can then train on streaming data only
E: Training–serving skew often comes from computing the same feature twice, in different ways, from different copies of the data.
:::
