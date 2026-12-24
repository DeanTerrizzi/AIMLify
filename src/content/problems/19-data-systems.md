---
topic: data-systems
---

:::problem
id: ds-hedged-requests
title: Taming the Tail with Hedged Requests
difficulty: 3
tags: tail latency, hedging, distributed systems
source: AIMLify
added: 0.5.0
--- prompt
A feature lookup has a median latency of 2 ms but a 99th percentile of 80 ms, caused by occasional slow replicas. Which technique cuts the tail most cheaply?
--- choices
+ If there's no answer soon, ask a second replica too
- Send every request to three replicas at once, and use the first answer
- Raise the timeout to 200 ms, so that slow replicas have time to answer
- Retry the request on the same replica after it fails
--- hint
How much extra load does hedging add if only the slowest 5% of requests get a second copy?
--- solution
These are called hedged requests: wait until about the 95th-percentile latency, then use whichever answer comes first. Slow responses are usually caused by the replica (a pause, a busy disk), not the request, so a second copy to another replica is very likely to be fast. Hedging after the 95th percentile adds only about 5% more load, yet turns the rare slow response into a fast one. Sending every request several times multiplies the load and can make the tail worse.
:::

:::problem
id: ds-average-percentiles
title: Averaging p99s
difficulty: 2
tags: percentiles, monitoring, latency
source: AIMLify
added: 0.5.0
--- prompt
Your dashboard shows the fleet's p99 latency as the average of each server's p99. Why is that wrong, and what should it do?
--- choices
+ Percentiles don't average: merge the servers' histograms, then take the percentile
- It's right, because every server handles the same traffic, so each one should count equally
- It should take the median of the servers' p99s instead
- It should take the maximum of the servers' p99s
--- hint
Imagine one slow server and nine fast ones.
--- solution
If nine servers have p99 of 10 ms and one has 500 ms, the average is 59 ms, but the fleet's true p99 depends on how much traffic the slow server handles and on the full shape of each distribution. Mergeable summaries such as histograms with fixed buckets, or sketches like t-digest and DDSketch, can be combined across servers and time windows correctly.
:::

:::problem
id: ds-queue-80-vs-95
title: From 80% to 95% Busy
difficulty: 2
tags: queueing, utilisation, capacity planning
answer: (1/(1-0.95))/(1/(1-0.8))
tolerance: 0.01
source: AIMLify
added: 0.5.0
--- prompt
A service behaves like an M/M/1 queue, where the mean time in the system is the service time divided by $1 - \rho$. Load grows from 80% to 95% utilisation. By what factor does the mean time in the system grow?
--- hint
Compare $1/(1 - 0.95)$ with $1/(1 - 0.8)$.
--- solution
$20 / 5 = 4$: about 19% more traffic makes requests take four times as long. Latency rises steeply near full utilisation, which is why capacity is planned with headroom and why small traffic spikes on a busy system cause outsized slowdowns.
:::

:::problem
id: ds-bloom-fpr
title: Sizing a Bloom Filter
difficulty: 3
tags: bloom filters, lsm-trees, probability
answer: (1-exp(-0.7))^7
tolerance: 3%
source: Classic
added: 0.5.0
--- prompt
A Bloom filter uses $m/n = 10$ bits per key and $k = 7$ hash functions. Its false positive rate is about $(1 - e^{-kn/m})^k$. What is it?
--- hint
$kn/m = 0.7$.
--- solution
$(1 - e^{-0.7})^7 \approx 0.5034^7 \approx 0.0082$, a little under 1%. Each extra bit per key cuts the rate by roughly a factor of 1.6, so 10 bits per key is a common sweet spot: an LSM-tree with filters on every file can skip almost all files that don't contain a key, for about 1.25 bytes of memory per key.
:::

:::problem
id: ds-sorted-columns
title: When Run-Length Encoding Shines
difficulty: 2
tags: column stores, compression, parquet
source: AIMLify
added: 0.5.0
--- prompt
A table of events has columns country, date, user ID and amount. You write it to a column store. Which choice most improves compression of the country and date columns?
--- choices
+ Sorting the rows by country and then date
- Sorting by user ID, so that each user's events sit next to each other
- Writing the rows in random order
- Storing every column as text, which suits general-purpose compression
--- hint
Run-length encoding stores a value once with a count.
--- solution
After sorting by country, each country is one long run, and within it dates form runs too. Run-length and dictionary encoding then shrink these columns enormously, and queries that filter by country or date can skip most of the file using each block's minimum and maximum. The sort order is one of the most effective tuning choices in a column store.
:::

:::problem
id: ds-row-group-skipping
title: How Parquet Skips Data
difficulty: 2
tags: parquet, predicate pushdown, analytics
source: AIMLify
added: 0.5.0
--- prompt
A query asks for rows with `date = '2026-06-01'` from a large Parquet dataset, and reads far less data than the dataset's size. How?
--- choices
+ Each row group stores the column's minimum and maximum
- Parquet keeps a full index of every value, like a database table
- Parquet files are always sorted by date when they are written
- The query engine caches every file in memory the first time
--- hint
What metadata does each chunk of a Parquet file carry?
--- solution
The reader skips the row groups whose date range can't contain the value. Predicate pushdown uses the per-row-group statistics to skip data, and the columnar layout means only the referenced columns are read. It works best when the data is sorted or partitioned by the columns you filter on: if dates are scattered randomly, every row group's range covers the date and nothing can be skipped.
:::

:::problem
id: ds-avro-defaults
title: Evolving an Avro Schema
difficulty: 3
tags: schema evolution, avro, compatibility
source: AIMLify
added: 0.5.0
--- prompt
Events are written in Avro. You want to add a field `device_type` to the schema. Old and new producers and consumers will run side by side for weeks. What makes the change safe in both directions?
--- choices
+ Give the new field a default value, so new readers can fill it in when reading old records and old readers simply ignore it
- Make the new field required
- Rename an existing field to `device_type`
- Change the schema without telling consumers, since Avro is self-describing
--- hint
Avro resolves the writer's schema against the reader's schema.
--- solution
When a new reader meets a record written with the old schema, the field is missing, and the default fills the gap. When an old reader meets a new record, it skips fields it doesn't know. Without a default, new readers can't read old data. A schema registry can enforce these compatibility rules before any producer ships a change.
:::

:::problem
id: ds-json-big-ints
title: IDs That Change in Transit
difficulty: 2
tags: encoding, json, precision
source: AIMLify
added: 0.5.0
--- prompt
A service sends 64-bit user IDs such as 9007199254740993 as JSON numbers. A JavaScript dashboard shows the ID as 9007199254740992 and joins it to the wrong user. Why?
--- choices
+ JavaScript's numbers are floats, which are exact for integers only up to $2^{53}$
- JSON can't represent numbers larger than $2^{31}$, so the rest of the ID was cut off before sending
- The dashboard has a bug in its join logic
- The ID was corrupted on disk
--- hint
$2^{53} = 9{,}007{,}199{,}254{,}740{,}992$.
--- solution
Above $2^{53}$, a double can't represent every integer, so consecutive IDs collapse onto the same value. Many APIs therefore send 64-bit IDs as strings. The same trap appears when pandas reads an integer column containing missing values and converts it to floats.
:::

:::problem
id: ds-monotonic-reads
title: The Comment That Disappeared
difficulty: 2
tags: replication, replication lag, consistency
source: AIMLify
added: 0.5.0
--- prompt
A user refreshes a page and sees a new comment; on the next refresh it's gone; on the third it's back. Reads are spread at random over replicas with different lag. Which guarantee is broken, and what's a simple fix?
--- choices
+ Monotonic reads; send each user's reads to the same replica
- Read-your-writes; make every write wait until all the replicas have it
- Atomicity; wrap every read and every write in one large transaction
- Durability; add more replicas
--- hint
The user isn't the author of the comment.
--- solution
Monotonic reads promise that once you've seen some data, later reads won't show an older state. Random replicas break it when the second read hits a replica further behind. Sticking each user to one replica fixes it, at the cost of rerouting if that replica fails.
:::

:::problem
id: ds-sloppy-quorum
title: When Quorums Don't Overlap
difficulty: 3
tags: quorums, leaderless replication, availability
source: AIMLify
added: 0.5.0
--- prompt
A leaderless store with $n = 3$, $w = 2$, $r = 2$ uses sloppy quorums: during a network partition, writes that can't reach their usual replicas are accepted by other nodes and handed back later. Does $w + r > n$ still guarantee that reads see the latest write?
--- choices
+ No: the write may sit on nodes that the read doesn't ask
- Yes, because $2 + 2 > 3$, so every read overlaps with every write
- Yes, as long as the clocks of all three replicas are synchronised
- No, because sloppy quorums lose all writes during partitions
--- hint
Which nodes does a read for the key ask?
--- solution
The overlap argument assumes reads and writes go to the same set of $n$ nodes. Sloppy quorums trade that for availability: writes succeed during a partition, but reads can be stale until the temporarily stored copies are handed back. It's a reasonable choice for data like shopping carts and a dangerous one for data that needs consistent reads.
:::

:::problem
id: ds-virtual-nodes
title: Why Consistent Hashing Uses Virtual Nodes
difficulty: 2
tags: consistent hashing, sharding, load balancing
source: AIMLify
added: 0.5.0
--- prompt
With consistent hashing and one position per server on the ring, some servers get far more keys than others. What's the standard fix?
--- choices
+ Give each server many positions on the ring, known as virtual nodes
- Use a better hash function, which places one position per server at exactly equal distances
- Sort the keys before hashing them
- Add a server whenever one gets overloaded
--- hint
With few random points on a circle, the gaps between them vary a lot.
--- solution
With one random point per server, arc lengths vary widely. With 100 or more points per server, each server's total share averages out. Virtual nodes also make rebalancing smoother: when a server joins, it takes small slices from many servers rather than half of one server's range, and more powerful machines can be given more points.
:::

:::problem
id: ds-hot-key
title: The Celebrity Key
difficulty: 3
tags: sharding, hot spots, salting
source: AIMLify
added: 0.5.0
--- prompt
A counter of likes per post is sharded by post ID. A celebrity's post receives 50,000 likes per second, all to one shard. What helps?
--- choices
+ Split the key into 100 sub-keys, and add them up when reading
- Move the post to a bigger machine, which can absorb the load on its own
- Shard by the post's date instead, so that new posts share one machine
- Cache the counter in the client
--- hint
Writes for one key always go to the same shard, unless the key changes.
--- solution
Adding a suffix spreads one logical key over many physical keys on different shards, so writes are shared out; reads must gather and sum all the sub-keys, which is acceptable for a few hot keys. Applications usually apply this only to keys detected as hot, because it makes every read more expensive.
:::

:::problem
id: ds-embedding-table
title: How Big Is the Embedding Table?
difficulty: 2
tags: embeddings, sharding, napkin math
answer: 100e6*128*4/1e9
tolerance: 1%
source: AIMLify
added: 0.5.0
--- prompt
A recommender has an embedding table with 100 million item rows of 128 dimensions in float32. How many gigabytes does the table take?
--- hint
Rows × dimensions × bytes per number.
--- solution
$10^8 \times 128 \times 4 = 5.12 \times 10^{10}$ bytes, 51.2 GB, before the optimizer states, which can triple it during training. Tables like this are sharded across GPUs or servers by row, which turns each lookup into an all-to-all exchange between devices.
:::

:::problem
id: ds-lost-update
title: The Counter That Lost Increments
difficulty: 2
tags: transactions, lost update, concurrency
source: AIMLify
added: 0.5.0
--- prompt
Two workers each read a counter (value 10), add 1 in application code, and write the result. The counter ends at 11 instead of 12. Which fix does **not** prevent this?
--- choices
+ Wrapping each read and write in a transaction at the read committed isolation level
- An atomic increment such as `UPDATE counters SET n = n + 1`
- Compare-and-set: write only if the value is still 10, otherwise retry
- Locking the row with `SELECT ... FOR UPDATE` before reading it
--- hint
Does read committed stop two transactions from reading the same value before either writes?
--- solution
This is a lost update. Read committed only prevents reading uncommitted data; both workers can still read 10 and both commit 11. Atomic operations, compare-and-set and explicit locks all make the read-modify-write cycle safe, and some databases detect lost updates automatically under snapshot isolation.
:::

:::problem
id: ds-2pc-blocking
title: When the Coordinator Dies
difficulty: 3
tags: two-phase commit, distributed transactions
source: AIMLify
added: 0.5.0
--- prompt
In two-phase commit, a participant has voted "yes" and is waiting for the coordinator's decision when the coordinator crashes. What can the participant do?
--- choices
+ Nothing safely: it must wait for the coordinator
- Abort on its own after a timeout, and release its locks
- Commit on its own, because it has already voted yes
- Ask another participant how it voted, and do the same
--- hint
After voting yes, the participant promised to commit if told to.
--- solution
Once it has voted yes, the participant can't abort on its own (the coordinator may have decided to commit and told others) and can't commit on its own (the decision may have been abort). It's stuck "in doubt", holding locks that block other transactions. That blocking is why many systems avoid distributed transactions and use sagas or the outbox pattern, or make the coordinator itself replicated by consensus.
:::

:::problem
id: ds-lww-clocks
title: Last Write Wins, Wrongly
difficulty: 3
tags: clocks, conflict resolution, last write wins
source: AIMLify
added: 0.5.0
--- prompt
A multi-leader database resolves conflicts by keeping the write with the latest timestamp from each node's clock. Node A's clock runs 2 seconds fast. What can happen?
--- choices
+ A later write on node B can be silently lost, as A's timestamp looks newer
- Nothing, because clocks are synchronised by NTP, and 2 seconds is too little to matter
- Writes on node A are always lost
- The database refuses all writes until clocks agree
--- hint
Which write wins if B writes one second after A, by real time?
--- solution
Last-write-wins trusts timestamps from clocks that drift, so it can drop the causally later write without any error. For data where losing writes matters, use version vectors to detect concurrent writes and merge them, use CRDTs, or route each key's writes through a single leader.
:::

:::problem
id: ds-raft-failures
title: How Many Failures Can Raft Survive?
difficulty: 1
tags: consensus, raft, fault tolerance
answer: 3
tolerance: 0
source: Classic
added: 0.5.0
--- prompt
A Raft cluster has 7 servers. How many can fail at once while the cluster still makes progress?
--- hint
Progress needs a majority.
--- solution
A majority of 7 is 4, so up to 3 can fail. Clusters use odd sizes because adding an eighth server raises the majority to 5 without tolerating any more failures. Five servers, tolerating two failures, is the most common choice.
:::

:::problem
id: ds-linearisable-vs-serialisable
title: Linearisable or Serialisable?
difficulty: 3
tags: consistency, isolation, definitions
source: AIMLify
added: 0.5.0
--- prompt
Which statement correctly distinguishes linearisability from serialisability?
--- choices
+ Serialisability orders whole transactions; linearisability concerns single objects in real time
- They are two names for the same guarantee
- Linearisability is about transactions over many objects, and serialisability about single reads and writes
- Serialisability guarantees that reads see the latest write in real time, which linearisability doesn't promise
--- hint
One promises some serial order; the other promises the order agrees with real time.
--- solution
Serialisable transactions behave as if run one at a time, in some order. A linearisable operation appears to take effect instantly, at one point in real time. A serialisable database can legally run transactions in an order different from the order they happened in real time, so a read might not see a write that finished earlier. Linearisability is a recency guarantee for single objects. "Strict serialisability" combines both, and it's what systems like Spanner provide.
:::

:::problem
id: ds-design-feature-store
title: Storage for a Feature Store
difficulty: 4
tags: feature store, storage, system design
source: Design case
added: 0.5.0
--- prompt
Design the storage behind a feature store for a fraud model. Online, it must serve about 50,000 feature lookups per second with a p99 under 10 ms. Offline, it must produce point-in-time correct training sets over two years of history. Cover the data model, the online and offline stores, how features get into each, consistency between them, and how you'd handle a feature definition changing.
--- hint
The online and offline needs are different enough that one store rarely serves both well.
--- hint
Point-in-time correctness needs the history of each feature value, not just its latest value.
--- solution
**Data model.** Entities (card, merchant, device) with feature values keyed by entity ID, each value carrying the event time it became valid.

**Offline store.** An append-only history in a columnar format (Parquet tables, partitioned by date), holding every feature value with its timestamp. Training sets come from an as-of join: for each labelled transaction, take the latest value of each feature with a timestamp before the transaction's.

**Online store.** A low-latency key-value store (in memory, or an SSD-backed store) holding only the latest value per entity and feature, replicated, sharded by entity ID, sized with headroom for 50,000 reads per second. Batch lookups per request; use hedged reads for the tail.

**Ingestion.** One feature definition, computed once: streaming features (counts over the last hour) from a stream processor reading the event log, written to both the online store and the offline log; batch features computed daily and loaded into both. Writing both from the same computation avoids training–serving skew.

**Consistency and monitoring.** Log the online values actually served alongside each prediction, and compare them with the offline values for the same moment; alert on mismatches and freshness lag.

**Changing a definition.** Treat it as a new feature version: backfill its history offline, dual-write during the transition, retrain the model on the new version, then retire the old one. Never change a feature's meaning in place.
:::

:::problem
id: ds-design-event-pipeline
title: From App Events to Training Data
difficulty: 4
tags: streaming, exactly-once, data pipelines
source: Design case
added: 0.5.0
--- prompt
A mobile app sends click and purchase events. Design the pipeline that turns them into daily training tables for a ranking model. Phones retry uploads, events arrive up to three days late, and the schema changes a few times a year. Cover transport, deduplication, late data, schema changes, and how you'd know the tables are right.
--- hint
At-least-once delivery means duplicates are normal, not exceptional.
--- hint
Decide which time each event belongs to: when it happened, or when it arrived.
--- solution
**Transport.** The client gives every event a unique ID and its event time, and the backend appends events to a durable, partitioned log, keyed by user so each user's events stay in order.

**Deduplication.** Retries mean duplicates: deduplicate by event ID, keeping state for longer than the retry window, or make downstream writes idempotent by keying them on the event ID.

**Late data.** Partition the tables by event time, not arrival time. Either wait (publish day $D$ once the watermark passes $D$ plus three days) or publish early and republish corrected partitions as late events arrive, with a version number so training jobs know which they used.

**Schema changes.** Use a schema registry with compatibility checks; new fields get defaults; never reuse or repurpose a field.

**Correctness.** Data quality checks on every partition: row counts against the same weekday last week, null rates, ranges, duplicate rates, and the join rate between clicks and purchases. Hold back a training job if checks fail. Keep raw events so any table can be rebuilt.
:::

:::problem
id: ds-code-lsm-get
title: Reading from an LSM-Tree
difficulty: 3
tags: lsm-trees, storage engines, binary search
source: AIMLify
added: 0.5.0
--- prompt
Write `lsm_get(key, memtable, runs)`. The memtable is a dictionary holding the newest writes. `runs` is a list of sorted runs, **newest first**; each run is a list of `(key, value)` pairs sorted by key, with each key at most once per run. A value of `None` is a tombstone: the key was deleted at that point.

Return the current value of `key`, or `None` if it doesn't exist or was deleted. Look in the memtable first, then the runs from newest to oldest, and stop at the first place the key appears. Use binary search within each run.
--- starter
def lsm_get(key, memtable, runs):
    # TODO
    for run in reversed(runs):
        for k, v in run:
            if k == key:
                return v
    return memtable.get(key)
--- reference
from bisect import bisect_left

def lsm_get(key, memtable, runs):
    if key in memtable:
        return memtable[key]
    for run in runs:
        keys = [k for k, _ in run]
        i = bisect_left(keys, key)
        if i < len(run) and run[i][0] == key:
            return run[i][1]
    return None
--- tests
runs = [
    [("apple", 3), ("kiwi", None), ("pear", 9)],
    [("apple", 1), ("fig", 4), ("kiwi", 7)],
]
memtable = {"pear": 10, "plum": None}
assert lsm_get("pear", memtable, runs) == 10, "The memtable holds the newest value"
assert lsm_get("apple", memtable, runs) == 3, "The newest run wins over older runs"
assert lsm_get("kiwi", memtable, runs) is None, "A tombstone hides the older value"
assert lsm_get("fig", memtable, runs) == 4
assert lsm_get("plum", {"plum": None}, [[("plum", 5)]]) is None, "A tombstone in the memtable deletes the key"
assert lsm_get("grape", memtable, runs) is None
assert lsm_get("zucchini", memtable, runs) is None, "A key past the end of every run doesn't exist"
--- hint
Check `key in memtable` rather than `memtable.get(key)`, so a tombstone in the memtable counts as an answer.
--- hint
The first place the key appears, searching from newest to oldest, decides the answer, even if the value there is a tombstone.
--- solution
Reads in an LSM-tree go from newest to oldest because newer writes shadow older ones, and a deletion is just a newer write of a tombstone. That's why a lookup for a missing key is expensive (it checks every run) and why each run carries a Bloom filter to skip runs that can't contain the key. Compaction later merges runs, keeping only the newest version of each key and eventually dropping tombstones.
:::

:::problem
id: ds-code-vector-clocks
title: Comparing Version Vectors
difficulty: 2
tags: version vectors, causality, replication
source: AIMLify
added: 0.5.0
--- prompt
Write `compare(a, b)` for two version vectors, given as dictionaries from node name to counter (a missing node counts as 0). Return:

- `"equal"` if every counter is the same;
- `"before"` if `a` happened before `b`: every counter in `a` is at most the one in `b`, and at least one is smaller;
- `"after"` if `b` happened before `a`;
- `"concurrent"` otherwise.
--- starter
def compare(a, b):
    # TODO
    if a == b:
        return "equal"
    return "before" if sum(a.values()) < sum(b.values()) else "after"
--- reference
def compare(a, b):
    nodes = set(a) | set(b)
    le = all(a.get(n, 0) <= b.get(n, 0) for n in nodes)
    ge = all(a.get(n, 0) >= b.get(n, 0) for n in nodes)
    if le and ge:
        return "equal"
    if le:
        return "before"
    if ge:
        return "after"
    return "concurrent"
--- tests
assert compare({"x": 1, "y": 2}, {"x": 1, "y": 2}) == "equal"
assert compare({"x": 1}, {"x": 1, "y": 0}) == "equal", "Missing counters count as zero"
assert compare({"x": 1}, {"x": 2, "y": 1}) == "before"
assert compare({"x": 3, "y": 1}, {"x": 2, "y": 1}) == "after"
assert compare({"x": 2, "y": 0}, {"x": 1, "y": 5}) == "concurrent", "Each has seen something the other hasn't"
assert compare({"x": 1}, {}) == "after" and compare({}, {"x": 1}) == "before", "A missing counter is 0, so a single write already puts a version ahead"
--- hint
Comparing sums can't detect concurrency: check every node's counter.
--- solution
Version vectors order events by what each replica has seen. If neither vector dominates the other, the writes happened without knowledge of each other, so they're concurrent and must be merged rather than one overwriting the other. Last-write-wins skips this check and silently drops one of them.
:::

:::problem
id: ds-assist-dedupe
title: The Assistant's Event Deduplicator
difficulty: 2
tags: deduplication, at-least-once delivery, code review
source: AIMLify
added: 0.5.0
--- prompt
Phones upload events in batches and retry failed uploads, so the same event can arrive more than once, in the same batch or a later one. A retried event keeps its `id` but gets a new upload timestamp `ts`. You asked an AI assistant for `dedupe(batches)`: given a list of batches (each a list of event dictionaries), return all events in order, keeping only the first copy of each `id`.

The draft looks reasonable but lets duplicates through. Find the two bugs and fix them.
--- assistant
def dedupe(batches):
    out = []
    for batch in batches:
        seen = set()
        for e in batch:
            key = (e["id"], e["ts"])
            if key not in seen:
                seen.add(key)
                out.append(e)
    return out
--- reference
def dedupe(batches):
    out = []
    seen = set()
    for batch in batches:
        for e in batch:
            if e["id"] not in seen:
                seen.add(e["id"])
                out.append(e)
    return out
--- tests
b1 = [{"id": "a", "ts": 1}, {"id": "b", "ts": 1}, {"id": "a", "ts": 1}]
b2 = [{"id": "b", "ts": 5}, {"id": "c", "ts": 5}]
out = dedupe([b1, b2])
assert [e["id"] for e in out] == ["a", "b", "c"], "Each event once, in first-seen order, across batches and retries"
assert out[1]["ts"] == 1, "Keep the first copy"
assert dedupe([]) == []
--- hint
Where should the set of seen IDs live so that it remembers earlier batches?
--- hint
What changes between the original upload of an event and its retry?
--- solution
Two bugs:

1. **The seen set is reset for every batch**, so a retry in a later batch is treated as new. Keep one set across all batches; in a real pipeline, that state must outlive the retry window.
2. **The key includes the upload timestamp**, which changes on every retry, so retries never match. Deduplicate on the event's own unique ID.

At-least-once delivery is the normal case for mobile and distributed pipelines, so deduplication (or idempotent writes keyed by event ID) belongs in the design from the start.
:::
