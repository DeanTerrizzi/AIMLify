---
id: transactions
title: "Transactions: Isolation and the Anomalies It Prevents"
summary: What ACID really promises. Atomic commits and safe retries, the race conditions that weak isolation allows (dirty reads, read skew, lost updates, write skew and phantoms), snapshot isolation and multi-version concurrency control, three ways to make transactions serialisable, and atomic commit across machines with two-phase commit, sagas and the outbox pattern.
minutes: 30
xp: 120
tags: transactions, acid, isolation, mvcc, serializability, two-phase-commit
added: 0.5.0
---

A **transaction** groups several reads and writes into one unit: either all of its writes take effect (it **commits**), or none of them do (it **aborts**, and is rolled back). Transactions exist to make concurrency and failure manageable. Without them, every piece of code that touches shared data must reason about every way other code might interleave with it, and about crashes halfway through. With them, most of those cases simply can't happen.

## What ACID means

The guarantees of transactions are summed up as **ACID**, though the four letters are less precise than they sound:

- **Atomicity** is about faults, not concurrency. If a transaction can't finish, because of a crash, a network failure or a broken constraint, everything it wrote is undone. "Abortability" would be a better name.
- **Consistency** means that the application's invariants hold, such as "the accounts balance". It is really a property of the application. The database can enforce some constraints, but it's the transactions you write that keep the data correct.
- **Isolation** means that concurrent transactions don't interfere with each other. Ideally, the result is as if they ran one at a time. In practice, databases offer weaker levels, and most of this lesson is about the difference.
- **Durability** means that once a transaction has committed, its data won't be lost, which in practice means it has been written to a write-ahead log on disk and flushed, or copied to other replicas, or both.

Atomicity makes errors safe to handle: if a transaction aborts, you can retry it. Retrying isn't always harmless, though. If the transaction actually committed but the acknowledgement was lost in the network, a retry runs it twice, unless it is **idempotent**. Retrying when the database is overloaded makes things worse, so retries need backoff. And retrying a constraint violation is pointless, since it will fail again.

## Weak isolation and its anomalies

Running every transaction as if it were alone is expensive, so most databases default to weaker isolation, which prevents some race conditions and allows others. Each anomaly below comes with the isolation level that prevents it.

### Dirty reads and dirty writes

A **dirty read** sees data that another transaction has written but not yet committed, which may yet be rolled back. A **dirty write** overwrites another transaction's uncommitted write. The **read committed** level prevents both: it holds a lock on each row being written until the transaction ends, and gives readers the last committed version in the meantime. It is the default in PostgreSQL, Oracle and SQL Server.

### Read skew

Read committed still allows a transaction to see the database at different moments. Suppose a nightly job computes the features for a model from two tables, `orders` and `refunds`. It reads `orders`, a customer's refund is then processed in a single transaction that updates both tables, and the job reads `refunds`. The job has seen the refund but not the order it cancels, a state that never existed. This is **read skew**, also called a non-repeatable read. For a quick query it's a nuisance. For backups, analytics, integrity checks and training data, it produces silently inconsistent results.

**Snapshot isolation** prevents it by freezing the view. When a transaction starts, it gets a **snapshot**: everything committed up to that moment, and nothing after. Other transactions can carry on writing and committing, but this one never sees their changes.

Databases implement this with **multi-version concurrency control (MVCC)**. Instead of overwriting a row, a write creates a new version tagged with the id of the transaction that wrote it, and keeps the old one. A reader uses the newest version that was committed before its snapshot. Reading and writing no longer wait for each other, so a long analytical query can run alongside heavy writes. Versions no longer visible to any transaction are cleaned up in the background, by what PostgreSQL calls vacuuming. Lakehouse table formats such as Delta Lake and Iceberg provide the same isolation for tables of files: each query reads one committed version of the table.

The names are a mess. PostgreSQL calls snapshot isolation "repeatable read", Oracle calls it "serializable", and the SQL standard's definitions of the levels predate the idea. Read your database's documentation, not the level's name.

### Lost updates

Two transactions each read a value, change it, and write it back. Two clients increment a counter from 41: both read 41, both write 42, and one increment is lost. The same happens with any **read–modify–write** cycle: updating a JSON document, adjusting a balance, appending to a list.

Several remedies exist:

- **Atomic operations:** `UPDATE models SET downloads = downloads + 1 WHERE id = 7` does the read and the write as one step inside the database. Use them whenever the logic fits.
- **Explicit locks:** `SELECT … FOR UPDATE` locks the rows that a transaction is about to modify, so a second transaction must wait.
- **Automatic detection:** under snapshot isolation, many databases notice when two concurrent transactions write the same row, and abort the one that commits second. This rule is called **first committer wins**.
- **Compare-and-set:** write only if the value is still what you read, as in `UPDATE models SET downloads = 42 WHERE id = 7 AND downloads = 41`, and retry otherwise.

### Write skew and phantoms

The subtlest anomaly involves two transactions that write *different* rows. A model registry has a rule: at most one model may be in production. Two engineers promote different models at the same moment. Each transaction checks that no model is in production, finds none, and marks its own model as production. They write different rows, so there is no write–write conflict for snapshot isolation to detect. Both commit, and two models are now in production.

This is **write skew**. The pattern is always the same:

1. A transaction reads some rows to check a condition: no model in production, a room not yet booked, a username not yet taken, a budget not yet spent.
2. It decides to proceed.
3. It writes, and the write changes the condition that step 1 checked.

When two transactions do this concurrently, each check is made against a snapshot that doesn't yet include the other's write. When the check is about rows that *don't exist yet*, such as "no booking overlaps this time slot", there isn't even a row to lock. A write in one transaction that changes the result of a search in another is called a **phantom**.

Snapshot isolation does not prevent write skew. You can sometimes defend against it by hand, for example by locking the rows the check depends on with `SELECT … FOR UPDATE`, or by enforcing the rule as a unique constraint (a unique index on "the production model" makes the second promotion fail). In general, though, only serialisable isolation prevents it.

## Serialisable isolation

**Serialisability** guarantees that the result is the same as if the transactions had run one at a time, in some order. Every anomaly above disappears. There are three main ways to implement it.

**Actually run them one at a time.** If all the data fits in memory and each transaction is short, a single thread can execute transactions one after another, fast enough for many workloads. Systems such as VoltDB, and Redis with its scripts, do this. It requires transactions to be submitted whole, as stored procedures, rather than as a conversation with the application, and throughput is limited to one CPU core per shard.

**Two-phase locking (2PL).** For decades, the standard. Reading a row takes a shared lock and writing takes an exclusive lock, and every lock is held until the transaction ends. Writers block readers and readers block writers. Phantoms are handled by locking ranges of an index rather than single rows. Transactions that wait on each other in a cycle are in a **deadlock**, which the database detects and breaks by aborting one of them. 2PL is correct but slow under contention, and a single long transaction can make everyone else wait, so latencies are unpredictable.

**Serialisable snapshot isolation (SSI).** Published in 2008 and used by PostgreSQL's serialisable level, SSI is **optimistic**. Transactions run on snapshots without blocking each other, while the database tracks what each one read. At commit time, if something a transaction read has since been changed by a transaction that committed in the meantime, the premise of its decision may be out of date, so it is aborted and can be retried. In the registry example, the second promotion read "no model in production", which the first promotion changed before it committed, so the second one aborts. When contention is low, SSI costs little. When many transactions fight over the same rows, aborts and retries pile up.

## Transactions across machines

When a transaction writes to several shards, or several systems, all of them must commit or all must abort. A machine that commits on its own can't take it back if another then fails.

**Two-phase commit (2PC)** is the classic protocol. A coordinator sends each participant a **prepare** request. A participant that replies "yes" promises it can commit whatever happens, even after a crash, by writing everything durably first. If every participant says yes, the coordinator records its decision to commit, then tells everyone. If any says no, it tells everyone to abort.

The weakness is in the middle. A participant that has voted yes can't decide on its own any more. If the coordinator crashes before announcing its decision, the participant is **in doubt**, holding its locks, until the coordinator recovers. 2PC works well inside a single distributed database, such as Google's Spanner or CockroachDB, where the coordinator is itself replicated by consensus (the next lesson). Across unrelated systems, such as a database and a message broker, it tends to be slow and fragile.

Two patterns avoid distributed transactions altogether:

- **The outbox pattern.** A classic bug is the **dual write**: an application updates the database and then publishes an event to Kafka, and crashes between the two, so they disagree forever. Instead, write the event into an `outbox` table *in the same local transaction* as the data change. A separate process reads the outbox and publishes its events, retrying until it succeeds. Consumers must then cope with duplicates, which is easy if events carry unique ids.
- **Sagas.** A long business process is split into a sequence of local transactions, each with a **compensating action** that undoes it: reserve the GPUs, then start the job, then charge the budget, and if charging fails, cancel the job and release the GPUs. Sagas give up isolation, since others can see the intermediate states, in exchange for never holding locks across systems.

## Transactions in ML systems

- **Registries and schedulers** are full of check-then-act logic: promote a model if none is in production, start a job if the team's GPU quota allows it. These are write-skew traps. Use serialisable transactions, unique constraints or explicit locks.
- **Training data** should be read from one consistent snapshot, or with time travel in a lakehouse, so that features from different tables describe the same moment.
- **Pipelines** crash and get re-run. Make each step idempotent, for example by overwriting a whole date partition rather than appending to it, so that a re-run can't double-count. This is usually simpler and more robust than any distributed transaction.
- **Dual writes** to a database and a cache, or a feature store's offline and online stores, will drift apart. Write to one source of truth, and derive the rest from its change log.

:::exercise
id: mvcc-snapshot
title: Snapshot isolation, lost updates and write skew
--- prompt
Complete a tiny multi-version key–value store. Committed versions are kept in `self.versions[key]`, a list of `(commit_ts, value)` pairs in commit order, and `self.clock` is the timestamp of the latest commit. A transaction is a dict with its snapshot timestamp `"start"`, its buffered `"writes"` and the set of keys it has `"reads"`.

- `read(tx, key)`: return the transaction's own write if it has one. Otherwise record the key in `tx["reads"]` and return the newest value committed at or before `tx["start"]` (`None` if there is none).
- `commit(tx)`: abort (return `False`, writing nothing) if any key the transaction wrote has a version committed after `tx["start"]`, the first-committer-wins rule. If the store is `serializable`, also abort if any key it *read* has such a version. Otherwise advance the clock, store every write with the new timestamp, and return `True`.
--- starter
class Store:
    def __init__(self, serializable=False):
        self.versions = {}
        self.clock = 0
        self.serializable = serializable

    def begin(self):
        return {"start": self.clock, "writes": {}, "reads": set()}

    def write(self, tx, key, value):
        tx["writes"][key] = value

    def read(self, tx, key):
        # Reads the latest committed value, ignoring the snapshot.
        history = self.versions.get(key, [])
        return history[-1][1] if history else None

    def commit(self, tx):
        # Last writer wins: never aborts.
        self.clock += 1
        for key, value in tx["writes"].items():
            self.versions.setdefault(key, []).append((self.clock, value))
        return True
--- solution
class Store:
    def __init__(self, serializable=False):
        self.versions = {}
        self.clock = 0
        self.serializable = serializable

    def begin(self):
        return {"start": self.clock, "writes": {}, "reads": set()}

    def write(self, tx, key, value):
        tx["writes"][key] = value

    def read(self, tx, key):
        if key in tx["writes"]:
            return tx["writes"][key]
        tx["reads"].add(key)
        value = None
        for ts, v in self.versions.get(key, []):
            if ts <= tx["start"]:
                value = v
        return value

    def _changed_since(self, key, start):
        return any(ts > start for ts, _ in self.versions.get(key, []))

    def commit(self, tx):
        check = set(tx["writes"])
        if self.serializable:
            check |= tx["reads"]
        if any(self._changed_since(key, tx["start"]) for key in check):
            return False
        self.clock += 1
        for key, value in tx["writes"].items():
            self.versions.setdefault(key, []).append((self.clock, value))
        return True
--- tests
def setup(store, data):
    tx = store.begin()
    for k, v in data.items():
        store.write(tx, k, v)
    assert store.commit(tx)


s = Store()
setup(s, {"orders": 100, "refunds": 0})
job = s.begin()
assert s.read(job, "orders") == 100
refund = s.begin()
s.write(refund, "orders", 70)
s.write(refund, "refunds", 30)
assert s.commit(refund)
assert s.read(job, "refunds") == 0, "The job's snapshot predates the refund, so it must see refunds = 0 alongside orders = 100, a consistent state"
assert s.read(job, "orders") == 100, "Repeated reads within a transaction must return the same value"
later = s.begin()
assert (s.read(later, "orders"), s.read(later, "refunds")) == (70, 30), "A transaction that starts after the refund sees both of its writes"
mine = s.begin()
s.write(mine, "orders", 1)
assert s.read(mine, "orders") == 1, "A transaction reads its own writes"
assert s.read(s.begin(), "nothing") is None

s = Store()
setup(s, {"counter": 41})
t1, t2 = s.begin(), s.begin()
s.write(t1, "counter", s.read(t1, "counter") + 1)
s.write(t2, "counter", s.read(t2, "counter") + 1)
assert s.commit(t1) is True
assert s.commit(t2) is False, "Both increments read 41. The second to commit must abort, or one increment is lost"
retry = s.begin()
s.write(retry, "counter", s.read(retry, "counter") + 1)
assert s.commit(retry) and s.read(s.begin(), "counter") == 43, "Retrying the aborted increment should give 43"


def promote(store, tx, model, models=("a", "b", "c")):
    if all(store.read(tx, m) != "production" for m in models):
        store.write(tx, model, "production")


for serializable in (False, True):
    s = Store(serializable=serializable)
    setup(s, {"a": "staging", "b": "staging", "c": "archived"})
    t1, t2 = s.begin(), s.begin()
    promote(s, t1, "a")
    promote(s, t2, "b")
    ok1, ok2 = s.commit(t1), s.commit(t2)
    final = s.begin()
    in_production = [m for m in "abc" if s.read(final, m) == "production"]
    if serializable:
        assert (ok1, ok2) == (True, False), "Serialisable: the second promotion read 'a is not in production', which changed before it committed, so it must abort"
        assert in_production == ["a"], f"Exactly one model should be in production; got {in_production}"
    else:
        assert (ok1, ok2) == (True, True), "Snapshot isolation alone lets both promotions commit, because they wrote different keys. That's write skew"
        assert in_production == ["a", "b"], f"Under snapshot isolation, write skew leaves two models in production; got {in_production}"
--- hint
In `read`, keep the last version whose timestamp is at most `tx["start"]`. In `commit`, collect the keys to check (the writes, plus the reads if `serializable`), and abort if any of them has a version with a timestamp greater than `tx["start"]`. Only advance the clock once you know the transaction will commit.
:::

:::quiz
Q: What does the A in ACID guarantee?
+ If a transaction fails partway, all of its writes are undone
- Transactions appear to run one at a time
- Committed data survives crashes
- The application's invariants always hold
E: Atomicity is about faults. Isolation is about concurrency, and durability about surviving crashes.

Q: A nightly job reads the orders table, a refund then updates orders and refunds together, and the job reads the refunds table. It sees the refund but not the change to the order. What is this anomaly called, and which level prevents it?
+ Read skew, prevented by snapshot isolation
- A dirty read, prevented by read committed
- A lost update, prevented by atomic operations
- Write skew, prevented by serialisability
E: Each read saw committed data, but from different moments. A snapshot fixes the moment for the whole transaction.

Q: Two clients each read a counter of 41, add 1 and write 42. Which fix keeps both increments?
+ An atomic UPDATE … SET value = value + 1
- Read committed isolation, which stops one client from seeing the other's unfinished write
- Reading the counter twice
- A longer timeout
E: The read and the write must happen as one step, or the database must detect the conflict and abort one transaction.

Q: Two transactions each check that no model is in production, then each marks a different model as production. Both commit under snapshot isolation. Why didn't snapshot isolation catch it?
+ The two transactions wrote different rows
- Snapshot isolation doesn't detect any conflicts
- The two transactions started at different times
- The models table had no primary key
E: So there was no write–write conflict, though each one's write invalidated the other's check. This is write skew. Serialisable isolation, a unique constraint or locking the checked rows prevents it.

Q: In two-phase commit, a participant has voted yes, and the coordinator crashes before announcing its decision. What must the participant do?
+ Wait, holding its locks, until it learns the decision
- Commit, because it voted yes
- Abort, because the coordinator failed
- Ask another participant and follow the majority
E: Having promised to commit if told to, it can't decide alone, so it stays in doubt. This blocking is 2PC's main weakness.

Q: A service updates its database and then publishes an event to Kafka. It sometimes crashes in between. What is the standard fix?
+ Write the event to a table in the same transaction
- Publish to Kafka first, and then update the database
- Retry the database write until Kafka confirms the event
- Wrap both in a longer timeout, and log any that fail
E: That's called an outbox table. It makes the data change and the event atomic, and a separate relay publishes from it, retrying until it succeeds.
:::
