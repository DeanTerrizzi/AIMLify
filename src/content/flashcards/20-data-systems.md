---
id: data-systems
title: Data Systems
description: Latency, storage engines, file formats, replication, partitioning, transactions and streams.
icon: HardDrive
---

Q: Tail latency and fan-out
A: If a request waits on 100 servers that are each slow 1% of the time, about 63% of requests hit at least one slow server. Hedged requests and timeouts cut the tail.

Q: Why not average percentiles?
A: Percentiles from different servers or time windows can't be averaged into a correct overall percentile. Merge histograms or sketches instead.

Q: Utilisation and queueing delay
A: In a simple queue, time in the system scales with $1/(1 - \rho)$, so latency explodes as utilisation $\rho$ approaches 1. Plan capacity with headroom.

Q: Little's law
A: Items in the system = arrival rate × time in the system, $L = \lambda W$. It holds for any stable system, and sizes concurrency limits, queues and batch slots.

Q: B-tree versus LSM tree
A: B-trees update pages in place: fast reads, good for read-heavy loads. LSM trees buffer writes in memory, flush sorted files and merge them in the background: fast writes, but a read may check several files.

Q: Bloom filter
A: A bit array with $k$ hash functions that answers "definitely not present" or "maybe present", never with a false negative. LSM trees keep one per file to skip files during reads.

Q: Row versus column storage
A: Rows suit transactions that read and write whole records. Columns (Parquet, ORC) suit analytics that scan a few columns across many rows: better compression and less I/O.

Q: Parquet row groups and statistics
A: Files are split into row groups that store each column's min and max, so a query can skip groups that can't match its filter. Sorting by the filter column makes skipping effective.

Q: Schema evolution
A: Formats such as Avro and Protobuf let readers and writers use different schema versions. Add optional fields with defaults, never reuse field numbers, and never change a type incompatibly.

Q: Replication lag
A: Followers apply the leader's writes after a delay, so reading from a follower can return stale data. Read-your-writes and monotonic reads need routing rules or version tracking.

Q: Quorums
A: With $n$ replicas, writing to $w$ and reading from $r$ with $w + r > n$ makes every read overlap the latest write, apart from edge cases such as sloppy quorums and concurrent writes.

Q: Consistent hashing
A: Place nodes and keys on a hash ring; each key belongs to the next node clockwise. Adding a node moves only about $1/n$ of the keys, and virtual nodes even out the load.

Q: Hot keys
A: One key (a celebrity, a viral item) gets far more traffic than its shard can serve. Split it with random suffixes, cache it, or replicate it for reads.

Q: Lost updates
A: Two transactions read the same value, both change it, and both write it back, so one change vanishes. Atomic operations, row locks or compare-and-set prevent it.

Q: Linearisability versus serialisability
A: Linearisability: each operation on an object appears to take effect at a single instant in real time. Serialisability: transactions behave as if run one at a time in some order. Strict serialisability gives both.

Q: Two-phase commit's weakness
A: If the coordinator fails after the participants vote yes, they're stuck holding locks until it recovers. Commit protocols built on consensus avoid that blocking.

Q: Raft in one line
A: An elected leader appends commands to a replicated log and commits each once a majority has stored it; with $2f + 1$ nodes it survives $f$ failures.

Q: Exactly-once processing in streams
A: Retrying after a failure can deliver a message twice, so "exactly once" really means that each message *affects the result* once: deduplicate by ID or make effects idempotent, with checkpoints and transactional output.

Q: Event time versus processing time
A: Event time is when something happened; processing time is when the system saw it. Windows by event time need watermarks to decide when late data can be ignored.

Q: Batch versus streaming features
A: Batch features are cheap and simple but stale; streaming features are fresh but harder to build and backfill. Share one definition between them to avoid training–serving skew.
