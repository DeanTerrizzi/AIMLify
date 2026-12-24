---
id: storage-engines
title: "Storage Engines: Logs, LSM-Trees and B-Trees"
summary: How a database actually stores and finds your data. Append-only logs and hash indexes, sorted runs, memtables and compaction in LSM-trees, Bloom filters, B-trees and their write-ahead logs, write, read and space amplification, secondary and full-text indexes, and the column stores that make analytics and Parquet fast.
minutes: 30
xp: 120
tags: databases, lsm-tree, b-tree, bloom-filter, indexes, column-storage
added: 0.5.0
---

Every database answers two requests: store this, and find it again. How it does so decides how fast your feature store answers, how much your event pipeline can ingest, and why a training job reading Parquet is faster than one reading CSV. This lesson opens up the storage engine, the part of a database that puts bytes on disk.

## The simplest database

The simplest possible key–value store is a text file. To set a key, append a line `key,value` to the end. To get a key, scan the whole file and return the value on the last line with that key.

Appending is about as fast as writing can be: one sequential write, no searching, nothing overwritten. Reading is terrible, since every lookup scans the entire file. To read faster you need an **index**: an extra structure, derived from the data, that says where to look. Every index speeds up some reads and slows down every write, because each write must update the index too. That is why databases don't index everything automatically, and leave the choice to you.

The simplest index is a **hash map in memory**, from each key to the byte offset of its latest line in the file. A write appends to the file and updates the map, and a read looks up the offset and does a single disk read. This is a real design: it suits workloads with a modest number of keys whose values change often, such as counters.

The file grows forever, so it is split into **segments**. When a segment reaches a certain size it is closed, and a background process **compacts** old segments: it rewrites them keeping only the latest value of each key, and merges several small segments into one. Reads carry on against the old segments until the new one is ready, and then the old ones are deleted. A few more details make it work:

- **Deletes** append a special record, a **tombstone**, that tells compaction to drop the key.
- **Crash recovery** rebuilds the hash map by reading the segments, which is slow, so the map is also saved to disk now and then.
- **Torn writes**, where a crash leaves half a record, are caught with a checksum on every record.
- **Concurrency** is simple: one thread appends, and since segments never change once written, any number of threads can read them.

Two limits remain: every key must fit in memory, and a range query, such as all keys between `user100` and `user199`, has to look up every key separately.

## Sorted runs and LSM-trees

Change one thing: keep each segment **sorted by key**, with each key at most once per segment. Such a segment is called a **sorted string table**, or **SSTable**, and sorting brings three gifts:

- **Merging is cheap.** Combining segments is the merge step of mergesort: read them side by side and write the smallest key next. When a key appears in several segments, keep the value from the newest one.
- **The index can be sparse.** You don't need every key in memory, only one key for every few kilobytes. To find `user150`, look up the nearest indexed keys on either side and read the block between them. Blocks can also be compressed.
- **Range queries are natural.** Keys that sort together are stored together.

Writes arrive in random order, so how do sorted segments get written? In memory first. New writes go into a sorted in-memory structure, the **memtable** (usually a balanced tree or a skip list). When it reaches a few megabytes, it is written out as a new SSTable, which becomes the newest segment, and a fresh memtable takes over. A read checks the memtable first, then the segments from newest to oldest, and background compaction keeps merging segments together. A **write-ahead log** on disk records every write as it arrives, so that the memtable can be rebuilt after a crash; the log is discarded once its memtable has been flushed.

This design is the **log-structured merge-tree (LSM-tree)**, described by Patrick O'Neil and colleagues in 1996. It is the storage engine of LevelDB, RocksDB (which many other systems embed), Cassandra, ScyllaDB and HBase, and the same pattern of immutable segments merged in the background drives Lucene's full-text indexes and many time-series and vector databases.

### Bloom filters

An LSM-tree has a weakness: a lookup of a key that doesn't exist must check every segment before giving up, and a key that exists only in an old segment must first check every newer one. A **Bloom filter** per segment avoids most of those reads.

A Bloom filter is an array of $m$ bits, all zero at first, and $k$ hash functions that each map a key to one of the bits. Adding a key sets its $k$ bits to one. To ask whether a key is present, check its $k$ bits: if any is zero, the key was **definitely never added**; if all are one, it **probably** was. With $n$ keys added, the chance of a false "probably" is

$$p \approx \left(1 - e^{-kn/m}\right)^k$$

With about 10 bits per key and the best choice of $k$ (about 7), that is under 1%. So a lookup of a missing key across 20 segments costs about $20 \times 0.01 = 0.2$ disk reads instead of 20, for a filter that costs just over a byte per key. Bloom filters can't help range queries, and they don't help when the key really is in the segment, but point lookups are the common case.

### Compaction strategies

When and what to merge is the main design choice in an LSM-tree, and it trades writes against reads and space:

- **Size-tiered compaction** waits until several segments of similar size exist, then merges them into one bigger segment. Each record is rewritten only once per tier, so writes are cheap, but many segments exist at once (slower reads), old versions linger until their tier is merged (more space), and a big merge temporarily needs room for both input and output.
- **Leveled compaction** organises the segments into levels, where each level holds one sorted run, split across many small files, and each level is about $T$ times bigger than the one above (RocksDB's default is $T = 10$). Files move down one at a time, merging into the overlapping files of the next level. Reads touch at most one run per level and space overhead is small, but each record is rewritten several times per level on its way down.

The lab below simulates both. Every application write passes through the write-ahead log, a flush and then compaction, and the lab counts how many times each record ends up written to disk.

:::widget storage-engines
:::

## B-trees

The other great family of storage engines is older, and still the most widely used. **B-trees**, introduced by Rudolf Bayer and Edward McCreight around 1970, are the standard index in almost every relational database: PostgreSQL, MySQL's InnoDB, SQLite, Oracle and SQL Server.

A B-tree divides the data into fixed-size **pages**, typically 4–16 KB, matching the way disks read and write blocks. Each page holds a sorted list of keys with references to child pages, and each child covers the range of keys between its neighbours. Leaf pages hold the values, or references to where the rows live.

A lookup starts at the root and follows the reference for the range containing the key, page by page, down to a leaf. Because each page holds hundreds of references (its **branching factor**), the tree is very shallow. With a branching factor of 500, a root and two more levels of internal pages point to $500^3$, or 125 million, leaf pages: about a terabyte in 8 KB pages. The internal pages are few enough to stay cached in memory, so a lookup typically costs a single disk read.

An update finds the leaf and **overwrites the page in place**. If the page is full, it **splits** into two half-full pages, and a new key is added to the parent, which may split in turn. The tree grows only at the root, so it stays balanced, and its depth grows with the logarithm of the number of keys.

Overwriting pages is risky. A crash in the middle of a split, after one page was written but before its parent, leaves a corrupted tree. So B-trees also keep a **write-ahead log**: every change is appended to the log before any page is touched, and after a crash the log is replayed to restore a consistent tree. Some B-trees avoid overwriting altogether. A **copy-on-write** B-tree, such as LMDB's, writes each modified page to a new location and updates the parents to point at it, all the way to the root, which also gives cheap snapshots.

## Comparing the two

Storage engines are compared by three kinds of amplification:

- **Write amplification:** bytes written to disk for each byte the application writes.
- **Read amplification:** disk reads for each lookup.
- **Space amplification:** bytes on disk for each byte of live data.

| | B-tree | LSM-tree |
|---|---|---|
| Writes | Rewrites a whole page (plus a log record) to change one small record | Rewrites records during compaction, but in large sequential writes |
| Point reads | One place per key: about one disk read | Several runs to check; Bloom filters bring it close to one read |
| Range reads | Excellent | Must merge results from every run |
| Space | Pages are about two-thirds full on average | Little waste once compacted, and compresses well; old versions linger until merged |
| Predictability | Steady | Compaction competes with live traffic for the disk |

The last row deserves a warning. Compaction runs in the background, but it shares the disk with the reads and writes your users are waiting for, so its bursts show up as **spikes in tail latency**. Worse, if writes arrive faster than compaction can merge them, unmerged runs pile up, reads slow down and the disk fills. Engines respond by throttling incoming writes, which appears to the application as sudden **write stalls**, so compaction backlog is something to monitor.

A useful framing is the **RUM conjecture**: no engine can minimise read, update and memory (space) overhead all at once. Improving one costs at least one of the others. In practice, LSM-trees suit write-heavy workloads such as event ingestion, logs, metrics and the online stores behind many feature stores, while B-trees suit read-heavy and transactional workloads. Benchmarks on your own workload beat any rule of thumb.

## Secondary indexes and where rows live

The index on a table's primary key finds a row by its key. **Secondary indexes** find rows by other columns, such as all orders for a given customer. They are built the same way, but their keys aren't unique, so each entry holds a list of matching row identifiers, or the row identifier is appended to the key to make it unique.

Where the row itself lives varies:

- In a **heap file**, rows sit in no particular order, and every index points to a row's location.
- In a **clustered index**, the rows are stored inside the primary-key index itself, as in InnoDB. Secondary indexes then point to the primary key.
- A **covering index** stores a few extra columns alongside its keys, so that some queries are answered from the index alone.

An index on several columns, such as `(last_name, first_name)`, is sorted by the first column and then the second. It can answer queries on `last_name` alone, but not on `first_name` alone. Two-dimensional queries, such as all restaurants inside a map rectangle, need multidimensional indexes such as **R-trees**.

**Full-text search** uses an **inverted index**: for each term, a sorted list of the documents containing it (a **posting list**). Lucene, the library behind Elasticsearch and OpenSearch, stores these in immutable segments that are merged in the background, an LSM-tree for text. **Vector indexes** for embeddings, such as the graph-based HNSW, were covered in the vector-search lesson; many vector databases also write immutable segments, build an index per segment, and merge segments in the background.

Finally, **in-memory databases** such as Redis keep everything in RAM and use the disk only for a log or snapshots. They are fast mainly because they don't have to encode data into a form suited to disk, rather than because they avoid disk reads: an ordinary database whose data fits in memory is served from the operating system's cache anyway.

## Column storage for analytics

The engines so far store each row's values together, which is right for fetching a whole row by key. Analytical queries are different. A query such as "the average order value by month over five years" reads three columns of a table that may have a hundred, across billions of rows.

**Column-oriented storage** stores each column separately: all the dates together, all the amounts together, and so on, in the same row order. A query reads only the columns it needs, which can cut the data read by a factor of 20 or more. Columns also **compress** extremely well, because their values are similar:

- **Dictionary encoding** replaces repeated strings with small integers.
- **Run-length encoding** stores a value and how many times it repeats.
- **Bitmap encoding** stores one bitmap per distinct value, for columns with few distinct values.

The **sort order** of the rows matters too. Sorting by a column that queries often filter on, such as the date, makes that column compress into a handful of runs, and lets the engine keep the minimum and maximum of each block of values (**zone maps**). A query for last week's data then skips every block whose range can't match, without reading it. This is called **predicate pushdown**.

Columnar files are hard to update in place, so column stores borrow the LSM idea: new writes go into an in-memory, row-oriented buffer and are merged into the column files in bulk. And to process the data quickly, modern engines such as DuckDB and ClickHouse use **vectorised execution**: they work on batches of column values small enough to stay in the CPU cache, in tight loops that use the processor's vector instructions.

This is why Parquet suits training data so well. A data loader reads only the feature columns it needs, compressed, in row groups that can be read in parallel. Files partitioned and sorted by date make "train on the last 90 days" skip everything older without opening it.

:::exercise
id: lsm-store
title: The core of an LSM-tree
--- prompt
A sorted run is a list of `(key, value)` pairs sorted by key, with each key at most once. A value of `None` is a **tombstone**: the key was deleted. Lists of runs are ordered **newest first**.

- `merge_runs(runs)`: merge the runs into a single sorted run that keeps the newest value of each key, and drop keys whose newest value is a tombstone (as when merging into the bottom level).
- `BloomFilter(n_bits, n_hashes)`: complete `add(key)`, which sets the bits at the key's positions in `self.bits`, and `might_contain(key)`, which returns `False` only if some bit at the key's positions is still 0. `_positions(key)` already yields the key's `n_hashes` positions.
- `get(key, memtable, runs, blooms=None)`: return `(value, disk_reads)`. The memtable is a dict, and reading it costs nothing. Then check the runs, newest first, with a binary search: each run you search costs one disk read, unless `blooms` (one filter per run) says the key isn't in that run, in which case skip it for free. Stop at the first run that holds the key, **even if its value is a tombstone**. Return `None` as the value for keys that are missing or deleted.
--- starter
import bisect
import hashlib


def merge_runs(runs):
    newest = {}
    for run in runs:
        for key, value in run:
            newest[key] = value
    return sorted(newest.items())


class BloomFilter:
    def __init__(self, n_bits, n_hashes):
        self.n_bits = n_bits
        self.n_hashes = n_hashes
        self.bits = bytearray(n_bits)

    def _positions(self, key):
        for i in range(self.n_hashes):
            digest = hashlib.sha256(f"{i}:{key}".encode()).digest()
            yield int.from_bytes(digest[:8], "big") % self.n_bits

    def add(self, key):
        pass

    def might_contain(self, key):
        return True


def get(key, memtable, runs, blooms=None):
    if memtable.get(key) is not None:
        return memtable[key], 0
    reads = 0
    for run in runs:
        reads += 1
        j = bisect.bisect_left(run, key, key=lambda kv: kv[0])
        if j < len(run) and run[j][0] == key and run[j][1] is not None:
            return run[j][1], reads
    return None, reads
--- solution
import bisect
import hashlib


def merge_runs(runs):
    newest = {}
    # Oldest first, so that newer runs overwrite older values.
    for run in reversed(runs):
        for key, value in run:
            newest[key] = value
    return [(key, value) for key, value in sorted(newest.items()) if value is not None]


class BloomFilter:
    def __init__(self, n_bits, n_hashes):
        self.n_bits = n_bits
        self.n_hashes = n_hashes
        self.bits = bytearray(n_bits)

    def _positions(self, key):
        for i in range(self.n_hashes):
            digest = hashlib.sha256(f"{i}:{key}".encode()).digest()
            yield int.from_bytes(digest[:8], "big") % self.n_bits

    def add(self, key):
        for pos in self._positions(key):
            self.bits[pos] = 1

    def might_contain(self, key):
        return all(self.bits[pos] for pos in self._positions(key))


def get(key, memtable, runs, blooms=None):
    if key in memtable:
        return memtable[key], 0
    reads = 0
    for i, run in enumerate(runs):
        if blooms is not None and not blooms[i].might_contain(key):
            continue
        reads += 1
        j = bisect.bisect_left(run, key, key=lambda kv: kv[0])
        if j < len(run) and run[j][0] == key:
            return run[j][1], reads
    return None, reads
--- tests
import random

runs = [
    [("apple", 5), ("cherry", None), ("kiwi", 9)],
    [("apple", 3), ("banana", 7), ("cherry", 2)],
    [("apple", 1), ("date", 4), ("kiwi", 8)],
]
merged = merge_runs(runs)
assert merged == [("apple", 5), ("banana", 7), ("date", 4), ("kiwi", 9)], f"Expected the newest value of each key, without the deleted cherry: [('apple', 5), ('banana', 7), ('date', 4), ('kiwi', 9)]. Got {merged}"

rng = random.Random(4)
many = [sorted({rng.randrange(300): rng.choice([None, *range(50)]) for _ in range(80)}.items()) for _ in range(6)]
reference = {}
for run in reversed(many):
    reference.update(run)
assert merge_runs(many) == sorted((k, v) for k, v in reference.items() if v is not None), "Merging six random runs should keep exactly the newest live value of every key"

bf = BloomFilter(10000, 7)
members = [f"user{i}" for i in range(1000)]
for m in members:
    bf.add(m)
assert all(bf.might_contain(m) for m in members), "A Bloom filter must never rule out a key that was added"
share_set = sum(bf.bits) / bf.n_bits
assert 0.4 < share_set < 0.6, f"After adding 1,000 keys with 7 hashes each to 10,000 bits, about half the bits should be set; {share_set:.0%} are"
fp = sum(bf.might_contain(f"other{i}") for i in range(20000)) / 20000
assert 0.001 < fp < 0.02, f"About 0.8% of absent keys should get a false 'maybe' from this filter; got {fp:.2%}"

memtable = {"fig": 6, "kiwi": None}
assert get("fig", memtable, runs) == (6, 0), "A key in the memtable costs no disk reads"
assert get("kiwi", memtable, runs) == (None, 0), "kiwi was deleted in the memtable: its tombstone hides the older values on disk"
assert get("apple", memtable, runs) == (5, 1), f"apple is in the newest run: expected (5, 1), got {get('apple', memtable, runs)}"
assert get("banana", memtable, runs) == (7, 2), f"banana is in the second run: expected (7, 2), got {get('banana', memtable, runs)}"
assert get("cherry", memtable, runs) == (None, 1), "cherry's newest version is a tombstone, so it is deleted, even though an older run still holds the value 2. Stop at the first run that has the key"
assert get("date", memtable, runs) == (4, 3)
assert get("zebra", memtable, runs) == (None, 3), "Without Bloom filters, a missing key costs one read for every run"

disk = [sorted({rng.randrange(10**6): rng.randrange(100) for _ in range(200)}.items()) for _ in range(30)]
blooms = []
for run in disk:
    b = BloomFilter(2000, 7)
    for k, _ in run:
        b.add(k)
    blooms.append(b)
absent = [k for k in (rng.randrange(10**6, 2 * 10**6) for _ in range(300))]
plain_reads = sum(get(k, {}, disk)[1] for k in absent) / len(absent)
bloom_reads = sum(get(k, {}, disk, blooms)[1] for k in absent) / len(absent)
assert plain_reads == 30, f"Without filters, each missing key should cost 30 reads; got {plain_reads}"
assert bloom_reads < 1, f"With Bloom filters, a missing key should cost well under one read on average; got {bloom_reads:.2f}"
present = [run[0][0] for run in disk]
for k in present:
    assert get(k, {}, disk, blooms)[0] == get(k, {}, disk)[0], "Bloom filters must never change the answer, only the cost"
--- hint
For the merge, visit the runs oldest first (`reversed(runs)`) so that newer values overwrite older ones in a dict, then sort and drop the `None` values. In `get`, test `key in memtable` rather than the value, because a tombstone in the memtable is a real answer. The same goes for the runs: once the binary search finds the key, return its value, whatever it is.
:::

:::quiz
Q: An LSM-tree has 20 sorted runs, each with a Bloom filter that has a 1% false-positive rate. On average, how many disk reads does a lookup of a key that doesn't exist cost?
= 0.2 ~ 0.02
E: Each run's filter wrongly says "maybe" 1% of the time, so 20 × 0.01 = 0.2 reads, instead of 20 without filters.

Q: Why does an LSM-tree write each memtable out as a sorted run, rather than appending records in the order they arrived?
+ Sorted runs can be merged cheaply, searched with a sparse index and scanned by key range
- Sorted runs take less space than the same records in arrival order
- Sorting makes the write-ahead log unnecessary
- Disks can only write sorted data sequentially
E: Sorting is what makes the merge step of compaction, sparse indexes and range queries work.

Q: A B-tree uses 4 KB pages, and each random update changes one 100-byte record. Roughly what is the write amplification from page writes alone?
= 41 ~ 2
E: Writing a 4,096-byte page to change 100 bytes is about 41× the data, before counting the write-ahead log.

Q: Which workload favours an LSM-tree over a B-tree most?
+ Ingesting a high volume of small writes, such as events or metrics
- Many range scans over a table that rarely changes
- Transactions that need predictable latency on every read
- A small table that fits in memory
E: LSM-trees turn random writes into large sequential ones, at the cost of compaction work and more complex reads.

Q: A lookup finds a tombstone for a key in a newer run, and a value for the same key in an older run. What should it return?
+ Nothing: the key was deleted after the older value was written
- The older value, since a tombstone isn't a value
- Whichever of the two is larger
- An error, because the runs disagree
E: Newer runs always shadow older ones. Compaction will eventually drop both the tombstone and the old value.

Q: What happens if writes arrive faster than an LSM-tree can compact them?
+ Runs pile up, and reads slow down
- Nothing, because compaction happens in the background
- The memtable grows until it takes all the memory
- The engine switches to a B-tree for new writes
E: Disk use grows too, until the engine throttles writes. Compaction backlog causes write stalls and latency spikes, so it is worth monitoring.

Q: Which query gains most from column-oriented storage?
+ The average of one column over a billion rows
- Fetching one customer's full record by id
- Inserting a new order
- Updating one field of one row
E: A column store reads only the columns a query needs, heavily compressed.
:::
