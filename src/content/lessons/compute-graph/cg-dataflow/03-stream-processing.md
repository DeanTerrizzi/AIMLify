---
id: stream-processing
title: "Stream Processing: Windows, Watermarks and State"
summary: Computing over data that never ends. Event time and processing time, tumbling, hopping and session windows, watermarks and late data, triggers and corrections, fault-tolerant state with checkpoints, joins on streams, and how real-time features, delayed labels and point-in-time training data work.
minutes: 30
xp: 120
tags: stream-processing, windows, watermarks, flink, real-time-features, state
added: 0.5.0
---

The previous lesson was about moving events around. This one is about computing with them: counting, summing, joining and detecting patterns, continuously, as the events arrive. Systems built for this include Apache Flink, Spark Structured Streaming, Kafka Streams, and Apache Beam running on Google Cloud Dataflow, as well as streaming databases that keep the results of SQL queries up to date as their inputs change.

## What a stream processor does

Some work needs only the event in hand. **Stateless** operators filter events, reshape them, or enrich them with a lookup, and because they remember nothing, they are easy to spread across machines and restart after a crash.

The interesting work is **stateful**, because it needs memory of earlier events:

- **Aggregations over time:** payments per card per minute, errors per service per hour, the average basket size today.
- **Joins:** matching a click to the ad impression it came from, or a payment to the customer's account.
- **Deduplication:** remembering recent event ids, as the idempotent consumer in the previous lesson did.
- **Pattern detection:** for example, three failed logins followed by a password change within five minutes. This is sometimes called complex event processing.
- **Materialised views:** keeping the result of a query up to date as its input tables change, without recomputing it from scratch.

A batch job reads complete input and produces final output. A stream job never sees the end of its input, so its results come out continuously, and sometimes have to be revised.

## Two clocks

Every event carries two times:

- **Event time** is when the thing happened, stamped by the device or service that saw it.
- **Processing time** is when the stream processor gets around to handling it.

The two can be far apart. Networks delay messages. A phone on a flight queues its events for hours, then sends them all when it lands. A consumer that crashed and restarts works through an hour of backlog in a couple of minutes, and a backfill replays last month's events today.

The simplest approach groups events by processing time: count whatever arrives in each minute. That never waits, but the results describe the delivery, not the world. After that restart, a processing-time count shows an hour of silence followed by an enormous spike, and an alert built on it would fire on the spike and miss the real event. Most questions people ask, such as "how many payments were made between 12:00 and 12:01?", are about event time.

Event time has its own trap: the device clocks that stamp events can be wrong. A common fix is to record three times: when the event happened and when it was sent, both by the device's clock, and when it was received, by the server's clock. The gap between the last two estimates how far the device's clock is out, so the first can be corrected.

## Windows

An aggregation over an endless stream needs bounds, so events are grouped into **windows** of event time.

- **Tumbling windows** have a fixed size and don't overlap: 12:00–12:01, 12:01–12:02, and so on. Each event belongs to exactly one.
- **Hopping windows** have a fixed size but start more often than that: one-hour windows starting every five minutes, for example. They overlap, so each event belongs to several, as below.
- **Sliding windows** in the strictest sense cover "the last ten minutes" relative to each event or each moment, rather than starting on a fixed grid. Computing them exactly means keeping every event in the window, so systems often approximate them with hopping windows that advance in small steps. Different systems use these names differently, so check what yours means.
- **Session windows** are separate for each key, such as each user. A session lasts as long as events keep coming, and closes after a gap of inactivity longer than a set timeout. Sessions vary in length, and a late event can fill a gap and merge two sessions into one.

For hopping windows of size $w$ that start every $s$ time units, where $s$ divides $w$, each event belongs to this many windows:

$$\text{windows per event} = w / s$$

So one-hour windows starting every five minutes put each event into 12 windows, and keep 12 partial results open for every key at once. Smaller steps give fresher answers, but cost state and work in proportion.

## Watermarks

An event-time window for 12:00–12:01 can't produce its result at 12:01, because events from that minute are still on their way. It also can't wait forever. A stream processor needs some way of judging that a window's events have probably all arrived.

That judgement is a **watermark**: a time $W$ that comes with the claim "no more events with event time before $W$ are expected". When the watermark passes the end of a window, the window produces its result.

A source can sometimes give an exact watermark. For example, a log partition written strictly in time order guarantees that nothing older will follow. Usually the watermark is a heuristic, and a common one trails the newest event time seen by a fixed allowance for disorder:

$$W = \max(\text{event times seen}) - \text{lag}$$

A larger lag means fewer events miss their window, but every result waits about that much longer. No setting is right for everyone: a fraud check might accept a few late events to answer within seconds, while a billing report would rather wait an hour and be exact. Events from devices that were offline for hours will miss any lag you'd be willing to wait.

When a job reads several partitions, each has its own watermark, and the job's watermark is the minimum of them, because it can only vouch for times that every input has passed. One slow or silent partition therefore holds back every result, so systems let a partition that has gone quiet be marked idle and left out.

:::widget stream-windows
:::

## Late data and corrections

Whatever the watermark, some events arrive after their window has produced its result. There are three main ways to handle them:

- **Drop them.** This is the simplest, but count how many you drop. A rising number of dropped events is often the first sign that a source has slowed down.
- **Divert them** to a separate output, such as a separate topic, and fix the results later with a batch job.
- **Keep the window open** for an extra period, often called the allowed lateness, and send an updated result for each late event. The window's state has to be kept until the period ends.

More generally, a window can produce several results over its life: early, speculative results before the watermark arrives, so a dashboard shows something straight away; an on-time result when the watermark passes; and corrections afterwards. Whoever receives an updated result needs to know how to use it. If each result is a complete new total, keyed by window, the receiver simply overwrites the old value. If each result carries only the change since the last one, the receiver adds it. If the receiver has itself aggregated the old value, for example to count how many windows had more than 100 events, it needs a **retraction**: "remove the old value 98, then add the new value 103". Otherwise the old value is counted twice.

## State and fault tolerance

A stateful operator keeps its state per key: one count for each card and window, or the recent events for each user. Keyed state is partitioned across machines just as a database is, and each key's state lives on exactly one task. Large state lives in a local embedded store, often an LSM-tree like those in the storage-engines lesson, rather than in memory.

State has to survive crashes, and the standard technique is the **checkpoint**. Every so often, the sources insert a marker, called a barrier, into their streams. When an operator has received the barrier on every input, it saves a snapshot of its state to durable storage and passes the barrier on. Together, the snapshots and the source offsets at which the barriers were inserted form a consistent picture of the whole job at one moment.

After a crash, the job reloads every operator's state from the last completed checkpoint and rewinds each source to its recorded offset. The events after that offset are processed again, but the restored state contains none of their effects, so each event affects the state exactly once.

The outputs the job has already sent to the outside world are another matter, because a restore can't recall them. Exactly-once output needs a sink that can absorb repeats, such as an upsert by key that rewrites the same value, or a sink that writes inside a transaction and commits only when the checkpoint completes.

Spark Structured Streaming takes a different route by default, called **micro-batching**: it runs a small batch job every second or so. Recovering is then the same as re-running a batch, which is simple, but no result can arrive sooner than the batch interval.

Two practical issues come with running streams for real:

- **Backpressure.** When one operator falls behind, its input buffers fill, and the operators upstream are made to slow down rather than run out of memory. Reading from a log-based broker, the job's lag simply grows until it catches up.
- **Changing the code.** Restarting a job with new logic must keep its state, so state has a schema that has to evolve compatibly, as the encoding lesson described for data on disk.

## Joins on streams

**Stream–stream joins** match events from two streams that are close in time. Matching each ad click to its impression within 30 minutes means keeping the last 30 minutes of impressions as state, keyed by impression id. When a click arrives, the job emits a match. When an impression's window expires without a click, it can emit a "no click" result instead, which is exactly the negative label a click-through model needs. That label can only be final once the wait is over.

**Stream–table joins** enrich each event with the current state of a table, such as attaching the customer's country to each payment. Querying the database once per event is slow and fragile. Instead, the job keeps its own local copy of the table, kept up to date by the table's change stream from the previous lesson.

With any join against a table that changes, time matters. If a payment is joined with the account as it is when the job happens to process it, then re-running the job next week gives different answers. A **temporal**, or **as-of**, join uses the version of the table as it was at the event's time instead. That makes the result reproducible, and it is the same idea as point-in-time correctness in a feature store.

## Streams in ML systems

- **Real-time features.** "Payments on this card in the last ten minutes" is a sliding-window count per key. In practice it is often a hopping window that advances every few seconds, so the step sets how fresh the feature is. The job writes the result to the online feature store, and the model reads it at prediction time.
- **Point-in-time training data.** Each training example must use the feature values as they were at that example's time, computed by the same logic as at serving time. Taking the latest values instead leaks the future into training, and gives the model information it will never have in production. As-of joins on event time solve both problems.
- **One code path.** One older design, the **Lambda architecture**, computed every feature twice: accurately by a nightly batch job, and approximately by a streaming job for recent data. The two implementations drift apart. The **Kappa architecture** keeps only the streaming job, and rebuilds history by replaying the retained log through it.
- **Delayed labels.** A click label is final only when its attribution window closes, and a fraud label may arrive weeks later as a chargeback. Joining predictions to their eventual labels is itself a stream join with a very long window, and evaluation must wait for it.
- **Monitoring.** Streaming aggregates of inputs and predictions detect drift within minutes. Count in event time, or a delivery hiccup will look like a sudden shift in your users' behaviour, as the outage in the lab shows.
- **Online learning.** Some models, such as bandits and simple linear models, update from the stream as labels arrive. It adapts quickly, but bad data or a feedback loop can damage the model before anyone notices, so most teams retrain often on fresh batches instead.

:::exercise
id: event-time-windows
title: Windows, watermarks and as-of joins
--- prompt
Build the core pieces of an event-time stream processor.

- `hopping_windows(t, size, slide)`: return the sorted start times of every window `[start, start + size)` that contains time `t`. Windows start at every multiple of `slide`, including negative multiples.
- `sessions(times, gap)`: group event times, which may be unsorted, into sessions. A new session starts whenever the time since the previous event is more than `gap`. Return a list of `(first, last)` pairs, one per session, in time order.
- `WindowedCounter(size, lag)`: counts events per key in tumbling windows `[start, start + size)` with starts at multiples of `size`, using the watermark *largest event time seen − lag*. Complete `process(t, key)`. If the event's window has already closed, because its end is at or before the current watermark, append `(t, key)` to `self.late` and return `[]`. Otherwise count it, update the watermark, and close every window whose end is now at or before the watermark: remove it and return its results as a list of `(start, key, count)`, sorted.
- `as_of_join(events, updates)`: `events` is a list of `(time, key)`; `updates` is the history of a table, a list of `(time, key, value)` in any order. For each event, return the value its key had at the event's time: the value of the latest update with a time at or before the event's time, or `None` if there was none.
--- starter
import math
from bisect import bisect_right


def hopping_windows(t, size, slide):
    return [math.floor(t / slide) * slide]


def sessions(times, gap):
    return [(t, t) for t in sorted(times)]


class WindowedCounter:
    def __init__(self, size, lag):
        self.size = size
        self.lag = lag
        self.max_seen = float("-inf")
        self.open = {}
        self.late = []

    def watermark(self):
        return self.max_seen - self.lag

    def process(self, t, key):
        start = t // self.size * self.size
        self.open[(start, key)] = self.open.get((start, key), 0) + 1
        return []


def as_of_join(events, updates):
    latest = {}
    for t, key, value in updates:
        latest[key] = value
    return [latest.get(key) for t, key in events]
--- solution
import math
from bisect import bisect_right


def hopping_windows(t, size, slide):
    starts = []
    start = math.floor(t / slide) * slide
    while start > t - size:
        starts.append(start)
        start -= slide
    return sorted(starts)


def sessions(times, gap):
    result = []
    for t in sorted(times):
        if result and t - result[-1][1] <= gap:
            result[-1] = (result[-1][0], t)
        else:
            result.append((t, t))
    return result


class WindowedCounter:
    def __init__(self, size, lag):
        self.size = size
        self.lag = lag
        self.max_seen = float("-inf")
        self.open = {}
        self.late = []

    def watermark(self):
        return self.max_seen - self.lag

    def process(self, t, key):
        start = t // self.size * self.size
        if start + self.size <= self.watermark():
            self.late.append((t, key))
            return []
        self.open[(start, key)] = self.open.get((start, key), 0) + 1
        self.max_seen = max(self.max_seen, t)
        ready = sorted(k for k in self.open if k[0] + self.size <= self.watermark())
        return [(s, k, self.open.pop((s, k))) for s, k in ready]


def as_of_join(events, updates):
    history = {}
    for t, key, value in sorted(updates, key=lambda u: u[0]):
        times, values = history.setdefault(key, ([], []))
        times.append(t)
        values.append(value)
    result = []
    for t, key in events:
        times, values = history.get(key, ([], []))
        i = bisect_right(times, t)
        result.append(values[i - 1] if i else None)
    return result
--- tests
import random

assert hopping_windows(12.5, 15, 5) == [0, 5, 10], f"12.5 lies in [0, 15), [5, 20) and [10, 25). Got {hopping_windows(12.5, 15, 5)}"
assert hopping_windows(7, 10, 10) == [0], "With slide equal to size, hopping windows are tumbling windows"
assert hopping_windows(3, 15, 5) == [-10, -5, 0], f"Windows may start before 0: expected [-10, -5, 0], got {hopping_windows(3, 15, 5)}"
rng = random.Random(3)
for _ in range(200):
    t = rng.uniform(0, 1000)
    starts = hopping_windows(t, 60, 15)
    assert len(starts) == 4 and all(s <= t < s + 60 for s in starts), "Each time should lie in exactly size / slide windows, and in each one returned"

assert sessions([1, 2, 3, 10, 11, 30], 5) == [(1, 3), (10, 11), (30, 30)], f"Got {sessions([1, 2, 3, 10, 11, 30], 5)}"
assert sessions([30, 10, 2, 11, 1, 3], 5) == [(1, 3), (10, 11), (30, 30)], "Sort the times first"
assert sessions([0, 5, 10], 5) == [(0, 10)], "A gap of exactly `gap` keeps the session going"
assert sessions([], 5) == [], "No events, no sessions"

c = WindowedCounter(10, 2)
assert c.process(1, "a") == [] and c.process(4, "b") == [] and c.process(9, "a") == []
assert c.process(11, "a") == [], "The watermark is 11 - 2 = 9, short of the first window's end at 10"
assert c.process(8, "b") == [], "8 is out of order but not late: the window ending at 10 is still open"
out = c.process(13, "b")
assert out == [(0, "a", 2), (0, "b", 2)], f"The watermark reaches 11, closing the window [0, 10). Expected [(0, 'a', 2), (0, 'b', 2)], got {out}"
assert c.process(7, "a") == [] and c.late == [(7, "a")], f"An event for a closed window is late. late = {c.late}"
out = c.process(25, "a")
assert out == [(10, "a", 1), (10, "b", 1)], f"The watermark reaches 23, closing [10, 20). Got {out}"

for trial in range(10):
    c = WindowedCounter(10, 4)
    events = [(max(0.0, i * 0.5 - rng.expovariate(0.5)), rng.choice("xyz")) for i in range(400)]
    emitted = []
    for t, key in events:
        emitted += c.process(t, key)
    emitted += c.process(10 ** 6, "x")
    assert sum(n for _, _, n in emitted) + len(c.late) == len(events), "Every event must end up either in a result or in the late list"
    on_time = [e for e in events if e not in c.late]
    counts = {}
    for t, key in on_time:
        start = t // 10 * 10
        counts[(start, key)] = counts.get((start, key), 0) + 1
    assert {(s, k): n for s, k, n in emitted} == counts, "Each window's result should count exactly its on-time events"

tiers = [(5, "u1", "gold"), (0, "u1", "basic"), (3, "u2", "basic"), (9, "u1", "platinum")]
events = [(1, "u1"), (5, "u1"), (8, "u1"), (2, "u2"), (4, "u2"), (12, "u1"), (4, "u3")]
got = as_of_join(events, tiers)
assert got == ["basic", "gold", "gold", None, "basic", "platinum", None], f"Expected ['basic', 'gold', 'gold', None, 'basic', 'platinum', None], got {got}"
assert hopping_windows(15, 15, 5) == [5, 10, 15], "A window ends just before start + size, so [0, 15) doesn't contain 15"
c = WindowedCounter(10, 2)
assert c.process(5, "a") == [] and c.process(12, "a") == [(0, "a", 1)], "A window closes as soon as the watermark reaches its end: here 12 - 2 = 10"
assert c.process(9, "a") == [] and c.late == [(9, "a")], "The window [0, 10) has closed, so 9 is late"
--- hint
For hopping windows, start from the last multiple of `slide` at or before `t` and step back while the window still reaches past `t`. For the counter, check lateness against the watermark *before* this event, then update the largest time seen and pop every open window whose end is at or before the new watermark. For the join, sort each key's updates by time and use `bisect_right` to find the last one at or before the event.
:::

:::quiz
Q: Hopping windows are 10 minutes long and start every 2 minutes. How many windows does each event belong to?
= 5 ~ 0
E: 10 / 2 = 5. Each event updates five open windows per key.

Q: A consumer was down for an hour, then processed the backlog in two minutes. What do one-minute processing-time windows show for that period?
+ An hour of nothing, then two windows with a huge spike
- The correct count for every minute
- The correct counts, but delayed by an hour
- An error, because processing-time windows reject old events
E: Processing-time windows count when events were handled, so they show the outage and the catch-up, not what users did.

Q: Windows are 30 s long, starting at 0. The newest event time seen is 100 s and the watermark lag is 15 s. What is the end time, in seconds, of the latest window that has produced its result?
= 60 ~ 0
E: The watermark is 100 − 15 = 85. The window [30, 60) has ended before it; the window [60, 90) hasn't.

Q: What does raising the watermark lag do?
+ Fewer events arrive after their window's result, but every result is produced later
- Results come sooner and more completely
- Late events are counted twice
- It only affects processing-time windows
E: The lag is the trade between completeness and latency, and no finite lag catches devices that were offline for hours.

Q: A user's events arrive at 9:00, 9:10, 9:50 and 10:15. With session windows and a 30-minute timeout, how many sessions are there?
= 2 ~ 0
E: The 40-minute gap between 9:10 and 9:50 starts a new session; the 25-minute gap after it doesn't.

Q: After a crash, a job restores its state from the last checkpoint and replays events from the offsets saved with it. Why doesn't that double-count events?
+ The restored state includes exactly the events before those offsets, so the replayed events had no effect on it yet
- The broker deletes events once they are counted
- Each operator remembers every event id forever
- Checkpoints are taken after every event
E: State and source offsets are saved together, as one consistent snapshot. Outputs already sent still need idempotent or transactional sinks.

Q: A training set joins each transaction with the customer's account features. Why join on the values as of the transaction's time, rather than the latest values?
+ The latest values contain information from after the transaction, which the model won't have when it makes real predictions
- The latest values take more storage
- As-of joins are faster
- Account features never change
E: Leaking the future makes offline results look better than anything the model can achieve in production.
:::
